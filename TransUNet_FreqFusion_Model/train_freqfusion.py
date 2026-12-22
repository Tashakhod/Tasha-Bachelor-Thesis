import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from model_freqfusion import TransUNet
from dataset_freqfusion import PatchDataset, CLASS_NAMES, PALETTE, page_and_index
from eval_freqfusion import evaluate_model


class SegmentationLoss(torch.nn.Module):
    """Weighted cross-entropy plus per-image Dice summed over the batch."""

    def __init__(self):
        super().__init__()
        self.register_buffer("weights", torch.tensor([0.1, 1.0, 2.0, 2.0, 2.0, 1.0]))

    def forward(self, logits, target):
        cross_entropy = F.cross_entropy(logits, target, weight=self.weights)

        probabilities = logits.float().softmax(1)

        # Convert class IDs to [batch, class, height, width].
        one_hot_masks = F.one_hot(target, 6).permute(0, 3, 1, 2).float()
        intersection = (probabilities * one_hot_masks).sum((2, 3))
        denominator = probabilities.sum((2, 3)) + one_hot_masks.sum((2, 3))
        per_image_class_loss = 1 - (2 * intersection + 1e-5) / (denominator + 1e-5)
        # Sum over images, then average the six class losses.
        dice_loss = per_image_class_loss.sum(0).mean()
        return cross_entropy + dice_loss


def seed_everything(seed):
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.use_deterministic_algorithms(True, warn_only=True)


def worker_seed(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def rng_state(generator):
    """Save random-generator states so an interrupted run can continue."""
    state = {}
    state["python"] = random.getstate()
    state["numpy"] = np.random.get_state()
    state["torch"] = torch.get_rng_state()
    state["cuda"] = []
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    state["loader"] = generator.get_state()
    return state


def restore_rng(state, generator):
    """Restore the states saved at the end of the last completed epoch."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    generator.set_state(state["loader"])


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        required=True,
        help="Parent of manuscript directories, e.g. .../Output",
    )
    parser.add_argument("--manuscript", required=True)
    parser.add_argument("--init", choices=["scratch", "pretrained"], required=True)
    parser.add_argument("--pretrained-path", default="weights/R50+ViT-B_16.npz")
    parser.add_argument("--output-root", default="runs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--mask-suffix",
        default="auto",
        help="auto tries exact stem and stem_zones_NA; ambiguity raises an error",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue this run from last.pt with optimizer/scheduler/RNG restored",
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Read every train/validation patch and mask, then stop",
    )
    # Fixed recipe fields are stored for checkpoint resume validation.
    parser.set_defaults(augment=True, dice_mode="legacy_sum", selection="page_mean_iou")
    return parser.parse_args()


def atomic_save(value, path):
    """Finish writing a temporary file before replacing a complete checkpoint."""
    temporary_path = path.with_suffix(".tmp")
    torch.save(value, temporary_path)
    temporary_path.replace(path)


def reset_saved_run(dir_checkpoint):
    """Remove generated training files for the selected run before a fresh start."""
    generated_files = [
        "best.pt",
        "last.pt",
        "best.tmp",
        "last.tmp",
        "history.jsonl",
        "config.json",
        "data_manifest.json",
    ]
    for filename in generated_files:
        file_path = dir_checkpoint / filename
        file_path.unlink(missing_ok=True)


def train_net(
    model,
    device,
    optimizer,
    scheduler,
    train_loader,
    valid_loader,
    criterion,
    args,
    start_epoch,
    best_val_iou,
    validation_page_gt,
    dir_checkpoint,
    shuffle_generator,
    initialization,
    manifests,
    metadata,
):
    for epoch in range(start_epoch, args.epochs):
        model.train()

        epoch_loss = 0.0
        images_seen = 0
        current_lr = optimizer.param_groups[0]["lr"]
        dataset_size = len(train_loader.dataset)

        with tqdm(
            total=dataset_size,
            desc=f"Epoch {epoch + 1}/{args.epochs}",
            unit="img",
        ) as progress_bar:
            for batch in train_loader:
                images, masks, _filenames = batch
                images = images.to(device)
                masks = masks.to(device)

                optimizer.zero_grad(set_to_none=True)

                logits = model(images)

                loss = criterion(logits, masks)

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        "Non-finite loss; stopping without overwriting "
                        "the last completed epoch."
                    )

                loss.backward()
                optimizer.step()

                batch_size = images.shape[0]
                epoch_loss += loss.item() * batch_size
                images_seen += batch_size

                progress_bar.set_postfix({"loss": f"{loss.item():.5f}"})
                progress_bar.update(batch_size)

        train_avg_loss = epoch_loss / images_seen

        print(f"\nRunning validation for epoch {epoch + 1}...", flush=True)
        validation_results = evaluate_model(
            model=model,
            loader=valid_loader,
            device=device,
            loss_function=criterion,
            page_gt=validation_page_gt,
        )

        current_val_iou = validation_results["page_metrics"]["page_mean_iou"]

        is_best_epoch = current_val_iou > best_val_iou
        if is_best_epoch:
            best_val_iou = current_val_iou

        scheduler.step()

        epoch_record = {
            "epoch": epoch + 1,
            "lr": current_lr,
            "train_loss": train_avg_loss,
            "selection_score": current_val_iou,
            "validation": validation_results,
        }

        history_path = dir_checkpoint / "history.jsonl"
        with history_path.open("a") as history_file:
            history_file.write(json.dumps(epoch_record) + "\n")

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": rng_state(shuffle_generator),
            "epoch": epoch + 1,
            "best_score": best_val_iou,
            "args": vars(args),
            "initialization": initialization,
            "manifests": manifests,
            "metadata": metadata,
        }

        last_model_path = dir_checkpoint / "last.pt"
        atomic_save(checkpoint, last_model_path)

        best_model_path = dir_checkpoint / "best.pt"
        if is_best_epoch:
            best_checkpoint = {
                "model": model.state_dict(),
                "epoch": epoch + 1,
                "best_score": best_val_iou,
                "metadata": metadata,
            }
            atomic_save(best_checkpoint, best_model_path)

        print("\n" + "=" * 65)
        print(f"EPOCH [{epoch + 1}/{args.epochs}] SUMMARY")
        print("=" * 65)
        print(f"Train loss     : {train_avg_loss:.5f}")
        print(f"Validation loss: {validation_results['loss']:.5f}")
        print(f"Learning rate  : {current_lr:.8f}")

        print("\nValidation per-class IoU (mean across pages):")
        page_results = validation_results["page_metrics"]["pages"]
        for class_name in CLASS_NAMES:
            class_iou_total = 0.0
            for page_name in page_results:
                page_result = page_results[page_name]
                class_iou_total += page_result["per_class_iou"][class_name]
            class_iou = class_iou_total / len(page_results)
            print(f"  {class_name:<22}: {class_iou:.4f}")

        print(f"\nValidation mean IoU: {current_val_iou:.4f}")
        print(f"Best validation IoU: {best_val_iou:.4f}")
        if is_best_epoch:
            print(f">>> NEW BEST MODEL saved: {best_model_path}")
        print("=" * 65 + "\n", flush=True)

    print(f"Finished. Best validation score: {best_val_iou:.6f}")
    print(f"Best checkpoint: {dir_checkpoint / 'best.pt'}")


def main():
    args = arguments()

    manuscript = args.manuscript
    model_initialization = args.init
    initial_lr = args.lr
    total_epochs = args.epochs
    batch_size = args.batch_size

    if total_epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    if initial_lr <= 0:
        raise ValueError("--lr must be greater than zero.")
    if args.workers < 0:
        raise ValueError("--workers cannot be negative.")

    manuscript_folder = Path(args.data_root) / manuscript

    train_images = manuscript_folder / "train_path/target_images"
    train_masks = manuscript_folder / "train_path/target_masks"

    validation_images = manuscript_folder / "validation_path/target_images"
    validation_masks = manuscript_folder / "validation_path/target_masks"

    validation_page_gt = manuscript_folder / "validation_path/ms_center_crop"

    train_dataset = PatchDataset(
        images=train_images,
        masks=train_masks,
        mask_suffix=args.mask_suffix,
        augment=True,
    )
    validation_dataset = PatchDataset(
        images=validation_images,
        masks=validation_masks,
        mask_suffix=args.mask_suffix,
    )

    train_pages = set()
    for image_path in train_dataset.files:
        page_name, _patch_index = page_and_index(image_path.stem)
        train_pages.add(page_name)

    valid_pages = set()
    for image_path in validation_dataset.files:
        page_name, _patch_index = page_and_index(image_path.stem)
        valid_pages.add(page_name)

    shared_pages = train_pages.intersection(valid_pages)
    if shared_pages:
        raise ValueError(
            f"Train/validation share page prefixes: {sorted(shared_pages)}"
        )

    if not validation_page_gt.is_dir():
        raise FileNotFoundError(
            f"Validation page ground truth not found: {validation_page_gt}"
        )

    manifests = {
        "train": train_dataset.manifest(),
        "validation": validation_dataset.manifest(),
    }

    if args.preflight_only:
        for index in tqdm(range(len(train_dataset)), desc="Checking train"):
            train_dataset[index]
        for index in tqdm(range(len(validation_dataset)), desc="Checking validation"):
            validation_dataset[index]

        data_summary = {}
        for split_name in manifests:
            split_information = manifests[split_name]
            data_summary[split_name] = {
                "samples": split_information["samples"],
                "file_list_size_sha256": split_information["file_list_size_sha256"],
            }

        print(json.dumps(data_summary, indent=2))
        print(
            "All patch dimensions, pairings and class mappings passed. "
            "Page geometry is checked during evaluation."
        )
        return

    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA unavailable. Request a GPU, or explicitly use "
                "--device cpu for a small test."
            )

    model_tag = f"{model_initialization}_seed{args.seed}"
    dir_checkpoint = Path(args.output_root) / manuscript / model_tag
    resume_path = dir_checkpoint / "last.pt"

    if args.resume:
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
    else:
        print(f"Starting fresh; replacing generated training files in {dir_checkpoint}")
        reset_saved_run(dir_checkpoint)

    dir_checkpoint.mkdir(parents=True, exist_ok=True)

    use_pretrained = model_initialization == "pretrained" and not args.resume

    seed_everything(args.seed)
    model = TransUNet(
        n_channels=3,
        n_classes=6,
        pretrained=use_pretrained,
        pretrained_path=args.pretrained_path,
    )
    initialization = model.initialization
    model.to(device)

    criterion = SegmentationLoss().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=initial_lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer,
        gamma=args.gamma,
    )

    shuffle_generator = torch.Generator()
    shuffle_generator.manual_seed(args.seed)

    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=pin_memory,
        drop_last=False,
        worker_init_fn=worker_seed,
        generator=shuffle_generator,
    )
    valid_loader = DataLoader(
        validation_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=pin_memory,
        worker_init_fn=worker_seed,
    )

    seed_everything(args.seed)

    start_epoch = 0
    best_val_iou = -float("inf")

    if args.resume:
        checkpoint = torch.load(
            resume_path,
            map_location="cpu",
            weights_only=False,
        )

        allowed_changes = {
            "resume",
            "epochs",
            "pretrained_path",
            "preflight_only",
            "workers",
            "device",
        }
        setting_differences = {}
        current_settings = vars(args)
        saved_settings = checkpoint["args"]

        for setting_name in current_settings:
            if setting_name not in allowed_changes:
                current_value = current_settings[setting_name]
                saved_value = saved_settings.get(setting_name)
                if saved_value != current_value:
                    setting_differences[setting_name] = (
                        saved_settings[setting_name],
                        current_value,
                    )

        if setting_differences or checkpoint["manifests"] != manifests:
            raise ValueError(f"Resume settings/data differ: {setting_differences}")

        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        restore_rng(checkpoint["rng"], shuffle_generator)

        start_epoch = checkpoint["epoch"]
        best_val_iou = checkpoint["best_score"]
        initialization = checkpoint["initialization"]
        print(f"Resuming after completed epoch {start_epoch}")

    data_identity = {}
    for split_name in manifests:
        split_information = manifests[split_name]
        data_identity[split_name] = {
            "samples": split_information["samples"],
            "file_list_size_sha256": split_information["file_list_size_sha256"],
        }

    parameter_count = 0
    for parameter in model.parameters():
        parameter_count += parameter.numel()

    source_information_path = Path(__file__).parent / "UPSTREAM.json"
    source_information = json.loads(source_information_path.read_text())

    metadata = {
        "args": vars(args),
        "initialization": initialization,
        "architecture": model.architecture,
        "classes": CLASS_NAMES,
        "palette": PALETTE.tolist(),
        "normalization": "RGB [0,1] -> [-1,1] inside model; no resizing",
        "training_augmentation": args.augment,
        "dice_mode": args.dice_mode,
        "loss": f"weighted CE [0.1,1,2,2,2,1] + Dice mode={args.dice_mode}; all classes; smooth 1e-5",
        "versions": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "cuda": torch.version.cuda,
        },
        "upstream": source_information,
        "data_identity": data_identity,
        "parameter_count": parameter_count,
    }

    config_path = dir_checkpoint / "config.json"
    manifest_path = dir_checkpoint / "data_manifest.json"
    config_path.write_text(json.dumps(metadata, indent=2))
    manifest_path.write_text(json.dumps(manifests, indent=2))

    print("\nStarting training:")
    print(f"  Augmentation     : {args.augment}")
    print(f"  Dice mode        : {args.dice_mode}")
    print("  Model            : TransUNet + FreqFusion (3 skip stages)")
    print("  FreqFusion       : low-pass ON, high-pass ON, offset resampling ON")
    print(f"  Manuscript       : {manuscript}")
    print(f"  Initialization   : {model_initialization}")
    print(f"  Device           : {device}")
    print(f"  Training patches : {len(train_dataset)}")
    print(f"  Validation patches: {len(validation_dataset)}")
    print(f"  Total epochs     : {total_epochs}")
    print(f"  Batch size       : {batch_size}")
    print(f"  Initial LR       : {initial_lr}")
    print(f"  Checkpoints      : {dir_checkpoint}\n", flush=True)

    train_net(
        model=model,
        device=device,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        valid_loader=valid_loader,
        criterion=criterion,
        args=args,
        start_epoch=start_epoch,
        best_val_iou=best_val_iou,
        validation_page_gt=validation_page_gt,
        dir_checkpoint=dir_checkpoint,
        shuffle_generator=shuffle_generator,
        initialization=initialization,
        manifests=manifests,
        metadata=metadata,
    )


if __name__ == "__main__":
    main()
