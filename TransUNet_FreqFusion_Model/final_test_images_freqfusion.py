"""Restore a trained checkpoint and reconstruct pages from existing test patches."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from model_freqfusion import TransUNet
from dataset_freqfusion import PatchDataset
from eval_freqfusion import evaluate_model


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def reset_prediction_outputs(output):
    """Replace only generated results for the selected experiment."""
    for folder_name in ["patches", "pages", "coverage"]:
        folder = output / folder_name
        if folder.is_symlink():
            folder.unlink()
        elif folder.exists():
            shutil.rmtree(folder)
    for filename in ["metrics.json", "diads_metrics.json"]:
        (output / filename).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument(
        "--masks", help="Optional patch masks; page GT alone also works"
    )
    parser.add_argument(
        "--page-gt",
        help="Optional ms_center_crop GT folder; requires the documented crop geometry",
    )
    parser.add_argument("--mask-suffix", default="auto")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    output = Path(args.output)
    print(f"Replacing generated test results in {output}", flush=True)
    reset_prediction_outputs(output)
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(0)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = TransUNet(pretrained=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(args.device)

    test_dataset = PatchDataset(args.images, args.masks, args.mask_suffix)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        shuffle=False,
    )

    results = evaluate_model(
        model,
        test_loader,
        torch.device(args.device),
        page_gt=args.page_gt,
        save_dir=output,
    )
    results.update(
        {
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "epoch": checkpoint["epoch"],
            "evaluation_args": vars(args),
            "training_metadata": checkpoint["metadata"],
            "evaluation_manifest": test_dataset.manifest(),
        }
    )
    (output / "metrics.json").write_text(json.dumps(results, indent=2))
    summary = {}
    for key, value in results.items():
        if key not in ("evaluation_manifest", "training_metadata"):
            summary[key] = value
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
