"""Evaluate patch predictions and reconstruct full-page masks."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch
from tqdm import tqdm
from dataset_freqfusion import CLASS_NAMES, decode_mask, page_and_index, save_mask


def build_confusion_matrix(prediction, target):
    # Rows are ground-truth classes; columns are predicted classes.
    return np.bincount(
        target.astype(np.int64).ravel() * 6 + prediction.ravel(), minlength=36
    ).reshape(6, 6)


def calculate_scores(confusion_matrix):
    correct_pixels = np.diag(confusion_matrix).astype(float)
    ground_truth_counts = confusion_matrix.sum(1)
    prediction_counts = confusion_matrix.sum(0)

    def divide(numerator, denominator):
        return np.divide(
            numerator,
            denominator,
            out=np.zeros_like(numerator, dtype=float),
            where=denominator != 0,
        )

    iou_per_class = divide(
        correct_pixels, ground_truth_counts + prediction_counts - correct_pixels
    )
    f1_per_class = divide(2 * correct_pixels, ground_truth_counts + prediction_counts)
    return {
        "mean_iou": float(iou_per_class.mean()),
        "foreground_mean_iou": float(iou_per_class[1:].mean()),
        "per_class_iou": dict(zip(CLASS_NAMES, iou_per_class.tolist())),
        "per_class_f1": dict(zip(CLASS_NAMES, f1_per_class.tolist())),
        "confusion": confusion_matrix.tolist(),
        "absent_class_policy": "zero when union is zero; macro includes all six classes",
    }


class PageReconstructor:
    """Place central patch predictions using 448px windows and a 224px stride."""

    def __init__(self, ground_truth_folder):
        self.ground_truth_folder = Path(ground_truth_folder)
        if not self.ground_truth_folder.is_dir():
            raise FileNotFoundError(self.ground_truth_folder)
        self.pages = {}

    def add(self, stem, prediction):
        page, patch_index = page_and_index(stem)
        if page not in self.pages:
            path = self.ground_truth_folder / (page + ".png")
            ground_truth = decode_mask(path)
            height, width = ground_truth.shape
            window_x_positions = list(range(0, width - 448 + 1, 224))
            window_y_positions = list(range(0, height - 448 + 1, 224))
            if not window_x_positions or not window_y_positions:
                raise ValueError(
                    f"{path}: incompatible with 448px-window reconstruction."
                )
            self.pages[page] = {
                "gt": ground_truth,
                "xs": window_x_positions,
                "ys": window_y_positions,
                "patches": {},
            }
        patches = self.pages[page]["patches"]
        if patch_index in patches:
            raise ValueError(f"Duplicate patch index: {stem}")
        if prediction.shape != (224, 224):
            raise ValueError(f"{stem}: wrong prediction shape {prediction.shape}")
        patches[patch_index] = prediction.astype(np.uint8)

    def finish(self, output=None):
        if not self.pages:
            raise ValueError("No pages evaluated.")
        expected_pages = {
            page_data.stem for page_data in self.ground_truth_folder.glob("*.png")
        }
        if expected_pages != set(self.pages):
            raise ValueError(
                f"Page set differs from GT folder: no predictions for {sorted(expected_pages - set(self.pages))}; extra predictions {sorted(set(self.pages) - expected_pages)}. Use the GT folder for exactly this split."
            )
        total_confusion = np.zeros((6, 6), dtype=np.int64)
        covered_confusion = np.zeros((6, 6), dtype=np.int64)
        page_scores = {}
        for name, page_data in sorted(self.pages.items()):
            ground_truth = page_data["gt"]
            window_x_positions = page_data["xs"]
            window_y_positions = page_data["ys"]
            patches = page_data["patches"]
            patch_indices = sorted(patches)
            expected_patch_count = len(window_x_positions) * len(window_y_positions)
            if (
                len(patch_indices) != expected_patch_count
                or patch_indices
                != list(
                    range(patch_indices[0], patch_indices[0] + expected_patch_count)
                )
                or patch_indices[0] not in (0, 1)
            ):
                raise ValueError(
                    f"{name}: expected {expected_patch_count} consecutive indices starting 0 or 1; got {len(patch_indices)}. Check crop geometry before using page metrics."
                )

            # Uncovered margins retain the background label.
            page_prediction = np.zeros_like(ground_truth)
            covered_pixels = np.zeros_like(ground_truth, dtype=bool)

            # Row-major patches: central offset 112 plus a discarded 1px border.
            for patch_number, patch_index in enumerate(patch_indices):
                column_number = patch_number % len(window_x_positions)
                row_number = patch_number // len(window_x_positions)
                paste_x = window_x_positions[column_number] + 113
                paste_y = window_y_positions[row_number] + 113
                page_prediction[paste_y : paste_y + 222, paste_x : paste_x + 222] = (
                    patches[patch_index][1:-1, 1:-1]
                )
                covered_pixels[paste_y : paste_y + 222, paste_x : paste_x + 222] = True
            confusion_matrix = build_confusion_matrix(page_prediction, ground_truth)
            total_confusion += confusion_matrix
            covered_confusion += build_confusion_matrix(
                page_prediction[covered_pixels], ground_truth[covered_pixels]
            )
            page_scores[name] = {
                **calculate_scores(confusion_matrix),
                "coverage": float(covered_pixels.mean()),
            }
            if output:
                save_mask(page_prediction, Path(output) / (name + ".png"))

                coverage_dir = Path(output).parent / "coverage"
                coverage_dir.mkdir(parents=True, exist_ok=True)
                Image.fromarray(covered_pixels.astype(np.uint8) * 255).save(
                    coverage_dir / (name + "_coverage.png")
                )
        return {
            "pages": page_scores,
            "page_mean_iou": float(
                np.mean(
                    [page_result["mean_iou"] for page_result in page_scores.values()]
                )
            ),
            "pooled_pages": calculate_scores(total_confusion),
            "covered_pixels_only": calculate_scores(covered_confusion),
            "geometry": "448 window / 224 stride / central 224 / discard 1px border / row-major indices; uncovered pixels predicted background",
        }


@torch.inference_mode()
def evaluate_model(
    model, loader, device, loss_function=None, page_gt=None, save_dir=None
):
    model.eval()
    confusion_matrix = np.zeros((6, 6), dtype=np.int64)
    total_loss = 0.0
    sample_count = 0
    page_reconstructor = None
    if page_gt:
        page_reconstructor = PageReconstructor(page_gt)
    for images, masks, filenames in tqdm(loader, desc="Evaluation", leave=False):
        images = images.to(device)

        logits = model(images)
        if masks.numel():
            masks = masks.to(device)
            if loss_function is not None:
                total_loss += loss_function(logits, masks).item() * len(images)

            predicted_labels = logits.argmax(1).cpu().numpy().astype(np.uint8)
            confusion_matrix += build_confusion_matrix(
                predicted_labels, masks.cpu().numpy()
            )
        else:
            predicted_labels = logits.argmax(1).cpu().numpy().astype(np.uint8)
        sample_count += len(images)
        for filename, patch_prediction in zip(filenames, predicted_labels):
            if page_reconstructor:
                page_reconstructor.add(filename, patch_prediction)
            if save_dir:
                save_mask(
                    patch_prediction, Path(save_dir) / "patches" / (filename + ".png")
                )
    results = {
        "samples": sample_count,
        "patch_metrics": (
            calculate_scores(confusion_matrix) if confusion_matrix.sum() else None
        ),
        "loss": (
            total_loss / sample_count
            if loss_function is not None and confusion_matrix.sum()
            else None
        ),
    }
    if page_reconstructor:
        results["page_metrics"] = page_reconstructor.finish(
            Path(save_dir) / "pages" if save_dir else None
        )
    return results
