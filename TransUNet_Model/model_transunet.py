"""Configure six-class R50-ViT-B/16 TransUNet and optionally load encoder weights."""

import argparse
import copy
import hashlib
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn
from networks.vit_seg_modeling import VisionTransformer, CONFIGS


def sha256(path):
    """Hash the checkpoint in chunks."""
    checksum = hashlib.sha256()
    with open(path, "rb") as checkpoint_file:
        block = checkpoint_file.read(8 * 1024 * 1024)
        while block:
            checksum.update(block)
            block = checkpoint_file.read(8 * 1024 * 1024)
    return checksum.hexdigest()


class TransUNet(nn.Module):
    def __init__(
        self, n_channels=3, n_classes=6, pretrained=False, pretrained_path=None
    ):
        super().__init__()
        if n_channels != 3:
            raise ValueError("This experiment uses RGB input (n_channels=3).")
        self.n_channels = n_channels
        self.n_classes = n_classes
        configuration = copy.deepcopy(CONFIGS["R50-ViT-B_16"])

        configuration.n_classes = n_classes
        configuration.n_skip = 3
        configuration.patches.grid = (14, 14)

        # The net prefix matches saved checkpoint keys.
        self.net = VisionTransformer(configuration, img_size=224, num_classes=n_classes)
        self.initialization = {"mode": "scratch", "encoder_checkpoint_sha256": None}
        if pretrained:
            if pretrained_path is None or not Path(pretrained_path).is_file():
                raise FileNotFoundError(
                    "Supply R50+ViT-B_16.npz with --pretrained-path; download it with python model_transunet.py --download."
                )

            with np.load(pretrained_path, allow_pickle=False) as weights:
                self.net.load_from(weights)
            self.initialization = {
                "mode": "pretrained",
                "encoder_checkpoint": str(Path(pretrained_path).resolve()),
                "encoder_checkpoint_sha256": sha256(pretrained_path),
                "pretraining": "ImageNet-21k, Google R50+ViT-B_16",
            }

        self.architecture = {
            "name": "official TransUNet R50-ViT-B_16 (without FreqFusion)",
            "freqfusion": False,
        }

    def forward(self, images):
        if images.ndim != 4 or images.shape[1:] != (3, 224, 224):
            raise ValueError(f"Expected [B,3,224,224], received {tuple(images.shape)}")

        # Both initialization modes use RGB normalization from [0, 1] to [-1, 1].
        normalized_images = images * 2.0 - 1.0
        logits = self.net(normalized_images)
        return logits


URL = "https://storage.googleapis.com/vit_models/imagenet21k/R50+ViT-B_16.npz"
EXPECTED_SHA256 = "ff009bf39bb4f9198b834cfe46aba2bfdaf730e933ab3e3c4b1edf4226eaafbe"


def download_pretrained_weights():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download",
        action="store_true",
        required=True,
        help="Download the original encoder weights once",
    )
    parser.add_argument("--output", default="weights/R50+ViT-B_16.npz")
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; refusing to overwrite.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = destination.with_suffix(".npz.partial")
    try:
        print(f"Downloading approximately 461 MB from {URL}", flush=True)
        with urllib.request.urlopen(URL, timeout=60) as response, temporary_file.open(
            "wb"
        ) as output_file:
            shutil.copyfileobj(response, output_file)
        with np.load(temporary_file, allow_pickle=False) as weights:
            for key in [
                "conv_root/kernel",
                "embedding/kernel",
                "Transformer/encoderblock_11/MlpBlock_3/Dense_1/kernel",
            ]:
                if key not in weights:
                    raise ValueError(f"Wrong checkpoint: missing {key}")

        if sha256(temporary_file) != EXPECTED_SHA256:
            raise ValueError(
                "Checkpoint checksum differs from the original Google weights verified for this package."
            )
        temporary_file.rename(destination)
        print(f"Saved {destination}\nSHA256: {sha256(destination)}")
    except Exception:
        temporary_file.unlink(missing_ok=True)
        print(
            "If the original URL is unavailable, use the official TransUNet README project-folder mirror:\nhttps://github.com/Beckschen/TransUNet#usage\nDownload R50+ViT-B_16.npz and pass --pretrained-path. Do not substitute a plain ViT or torchvision ResNet checkpoint."
        )
        raise


if __name__ == "__main__":
    download_pretrained_weights()
