"""Load existing RGB patches and six-class U-DIADS-Bib masks."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

CLASS_NAMES = [
    "background",
    "main_text",
    "decoration",
    "title",
    "chapter_heading",
    "paratext",
]


PALETTE = np.array(
    [
        [0, 0, 0],
        [255, 0, 255],
        [0, 255, 255],
        [255, 0, 0],
        [0, 255, 0],
        [255, 255, 0],
    ],
    dtype=np.uint8,
)

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def decode_mask(mask_path):
    """Read a mask and return a height x width array of class IDs, 0 to 5."""
    with Image.open(mask_path) as mask_image:
        if mask_image.mode in ("P", "RGB", "RGBA"):
            # Palette indices need not match class IDs.
            rgb_mask = np.asarray(mask_image.convert("RGB"))
            height, width = rgb_mask.shape[:2]

            class_mask = np.full((height, width), 255, dtype=np.uint8)

            for class_id, class_colour in enumerate(PALETTE):
                matching_pixels = np.all(rgb_mask == class_colour, axis=-1)
                class_mask[matching_pixels] = class_id

            unknown_pixels = class_mask == 255
            if np.any(unknown_pixels):
                unknown_colours = np.unique(rgb_mask[unknown_pixels], axis=0)
                examples = unknown_colours[:10].tolist()
                raise ValueError(f"{mask_path}: unknown mask colours {examples}")

            return class_mask

        class_mask = np.asarray(mask_image)
        valid_ids = np.isin(class_mask, np.arange(6))
        if class_mask.ndim != 2 or not valid_ids.all():
            raise ValueError(
                f"{mask_path}: expected integer IDs 0..5 or the documented RGB palette."
            )

        return class_mask.astype(np.uint8)


def save_mask(class_mask, output_path):
    """Convert predicted class IDs back to the RGB colours used by DIADS."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    class_mask = np.asarray(class_mask, dtype=np.uint8)
    colour_mask = PALETTE[class_mask]
    Image.fromarray(colour_mask).save(output_path)


def page_and_index(patch_name):
    """For example, page_001_12 becomes page name page_001 and index 12."""
    match = re.fullmatch(r"(.+)_(\d+)", patch_name)
    if match is None:
        raise ValueError(f"{patch_name}: expected a patch filename ending in _INTEGER.")
    page_name = match.group(1)
    patch_index = int(match.group(2))
    return page_name, patch_index


class PatchDataset(Dataset):
    """A PyTorch dataset that returns one image, mask and filename at a time."""

    def __init__(self, images, masks=None, mask_suffix="auto", augment=False):
        self.augment = augment
        if augment and not masks:
            raise ValueError("Training augmentation requires paired masks.")
        self.images = Path(images)
        self.masks = None
        if masks:
            self.masks = Path(masks)

        self.files = []
        for image_path in self.images.iterdir():
            if image_path.suffix.lower() in EXTENSIONS:
                self.files.append(image_path)
        self.files.sort()

        if not self.files:
            raise ValueError(f"No images found: {self.images}")

        image_stems = []
        for image_path in self.files:
            image_stems.append(image_path.stem)
        if len(set(image_stems)) != len(self.files):
            raise ValueError(f"Duplicate image stems in {self.images}")

        self.mask_files = []
        if self.masks is not None:
            self.find_matching_masks(mask_suffix)

    def find_matching_masks(self, mask_suffix):
        """Pair each target image with exactly one existing target mask."""
        masks_by_stem = {}
        for mask_path in self.masks.iterdir():
            if mask_path.suffix.lower() in EXTENSIONS:
                if mask_path.stem not in masks_by_stem:
                    masks_by_stem[mask_path.stem] = []
                masks_by_stem[mask_path.stem].append(mask_path)

        for image_path in self.files:
            if mask_suffix == "auto":
                possible_stems = [image_path.stem, image_path.stem + "_zones_NA"]
            else:
                possible_stems = [image_path.stem + mask_suffix]

            matching_masks = []
            for stem in possible_stems:
                matching_masks.extend(masks_by_stem.get(stem, []))

            if len(matching_masks) != 1:
                raise ValueError(
                    f"{image_path.name}: expected one mask, found {matching_masks}; set --mask-suffix explicitly."
                )

            self.mask_files.append(matching_masks[0])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        image_path = self.files[index]
        with Image.open(image_path) as image:
            rgb_image = np.array(image.convert("RGB"), copy=True)

        if rgb_image.shape != (224, 224, 3):
            raise ValueError(
                f"{image_path}: expected existing 224x224 RGB crop; got {rgb_image.shape}. No resizing is applied."
            )

        image_tensor = torch.from_numpy(rgb_image)
        # Convert HWC images to PyTorch CHW tensors.
        image_tensor = image_tensor.permute(2, 0, 1)
        image_tensor = image_tensor.float().div_(255)

        mask_tensor = torch.empty(0, dtype=torch.long)
        if self.masks is not None:
            class_mask = decode_mask(self.mask_files[index])
            if class_mask.shape != (224, 224):
                raise ValueError(
                    f"{self.mask_files[index]}: mask/image dimensions differ."
                )
            mask_tensor = torch.from_numpy(class_mask.astype(np.int64))

        # Image and mask share three independent 50% geometric decisions.
        if self.augment:
            if np.random.random() >= 0.5:
                image_tensor = image_tensor.flip(-1)
                mask_tensor = mask_tensor.flip(-1)
            if np.random.random() >= 0.5:
                image_tensor = image_tensor.flip(-2)
                mask_tensor = mask_tensor.flip(-2)
            if np.random.random() >= 0.5:
                turns = int(np.random.randint(0, 3)) + 1
                image_tensor = torch.rot90(image_tensor, turns, (-2, -1))
                mask_tensor = torch.rot90(mask_tensor, turns, (-2, -1))
        return image_tensor, mask_tensor, image_path.stem

    def manifest(self):
        """Fingerprint absolute filenames and file sizes, rather than contents."""
        entries = []
        for file_path in self.files + self.mask_files:
            entries.append([str(file_path.resolve()), file_path.stat().st_size])

        file_list_json = json.dumps(entries).encode()
        digest = hashlib.sha256(file_list_json).hexdigest()
        return {
            "samples": len(self),
            "file_list_size_sha256": digest,
            "entries": entries,
        }
