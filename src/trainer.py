import csv
import os
import time
# Disable OpenCV's internal thread pool to prevent thread contention with
# PyTorch and PyArrow on Colab's 2-vCPU Linux VM.
import cv2
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
from tqdm.auto import tqdm

from src.dataset import BDAPPVDataset, get_transforms
from src.metrics import SegmentationMeter
from src.models import build_model

cv2.setNumThreads(0)


def run_experiment(
    run_name,
    arch_name,
    train_hf,
    val_hf,
    project_dir,
    optimizer_name="adamw",
    lr=1e-3,
    weight_decay=1e-4,
    batch_size=16,
    grad_accum_steps=1,
    epochs=25,
    use_cosine=False,
    patience=8,
    train_subset_frac=1.0,
    resume=True,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(42)

    if train_subset_frac < 1.0:
        n_sub = int(len(train_hf) * train_subset_frac)
        tr_split = train_hf.shuffle(seed=42).select(range(n_sub))
    else:
        tr_split = train_hf

    # num_workers=0 avoids Linux fork crashes (SIGABRT) when combining
    # Hugging Face PyArrow datasets and Albumentations/OpenCV in DataLoader.
    train_loader = DataLoader(
        BDAPPVDataset(tr_split, get_transforms(384, is_train=True)),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        BDAPPVDataset(val_hf, get_transforms(384, is_train=False)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    model = build_model(arch_name).to(device)
    bce_loss = nn.BCEWithLogitsLoss()
    dice_loss = smp.losses.DiceLoss(mode="binary", from_logits=True)

    if optimizer_name.lower() == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name.lower() == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        if use_cosine else None
    )
    scaler = torch.amp.GradScaler("cuda")

    ckpt_last = f"{project_dir}/checkpoints/{run_name}_last.pth"
    ckpt_best = f"{project_dir}/checkpoints/{run_name}_best.pth"
    log_csv = f"{project_dir}/logs/{run_name}_history.csv"

    start_epoch = 1
    best_val_iou = -1.0
    no_improve = 0
    total_elapsed = 0.0

    if resume and os.path.exists(ckpt_last):
        # weights_only=False is needed in newer PyTorch to restore optimizer/scheduler states.
        state = torch.load(ckpt_last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler and state.get("scheduler"):
            scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        best_val_iou = state["best_val_iou"]
        no_improve = state["no_improve"]
        total_elapsed = state["total_elapsed"]
        print(f"[{run_name}] Resuming from epoch {start_epoch} (best val IoU: {best_val_iou:.4f})")
    else:
        with open(log_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch", "train_loss", "val_loss", "train_iou", "val_iou",
                "val_dice", "val_precision", "val_recall", "lr", "epoch_sec", "total_sec",
            ])

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss_sum = 0.0
        train_meter = SegmentationMeter()
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(
            enumerate(train_loader, 1),
            total=len(train_loader),
            desc=f"{run_name} Ep {epoch}/{epochs}",
            leave=False,
        )
        for step, (imgs, masks) in pbar:
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with torch.amp.autocast("cuda"):
                logits = model(imgs)
                loss = bce_loss(logits, masks) + dice_loss(logits, masks)
                scaled_loss = loss / grad_accum_steps

            scaler.scale(scaled_loss).backward()
            if step % grad_accum_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            train_loss_sum += loss.item()
            train_meter.update(logits.detach(), masks)

        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler:
            scheduler.step()

        train_loss = train_loss_sum / len(train_loader)
        train_metrics = train_meter.compute()

        model.eval()
        val_loss_sum = 0.0
        val_meter = SegmentationMeter()
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                with torch.amp.autocast("cuda"):
                    logits = model(imgs)
                    loss = bce_loss(logits, masks) + dice_loss(logits, masks)
                val_loss_sum += loss.item()
                val_meter.update(logits, masks)

        val_loss = val_loss_sum / len(val_loader)
        val_metrics = val_meter.compute()
        ep_sec = time.time() - t0
        total_elapsed += ep_sec

        print(
            f"[{run_name}] Ep {epoch:02d}/{epochs} | LR {current_lr:.2e} | "
            f"TrLoss {train_loss:.4f} TrIoU {train_metrics['iou']:.4f} | "
            f"ValLoss {val_loss:.4f} ValIoU {val_metrics['iou']:.4f} "
            f"ValDice {val_metrics['dice']:.4f} | {ep_sec:.1f}s"
        )

        with open(log_csv, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                round(train_loss, 5),
                round(val_loss, 5),
                round(train_metrics["iou"], 5),
                round(val_metrics["iou"], 5),
                round(val_metrics["dice"], 5),
                round(val_metrics["precision"], 5),
                round(val_metrics["recall"], 5),
                f"{current_lr:.2e}",
                round(ep_sec, 2),
                round(total_elapsed, 2),
            ])

        if val_metrics["iou"] > best_val_iou:
            best_val_iou = val_metrics["iou"]
            no_improve = 0
            torch.save(model.state_dict(), ckpt_best)
        else:
            no_improve += 1

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler else None,
            "scaler": scaler.state_dict(),
            "best_val_iou": best_val_iou,
            "no_improve": no_improve,
            "total_elapsed": total_elapsed,
        }, ckpt_last)

        if no_improve >= patience:
            print(f"[{run_name}] Early stopping at epoch {epoch}. Best Val IoU: {best_val_iou:.4f}")
            break

    print(f"[{run_name}] Done. Best Val IoU: {best_val_iou:.4f} | Total Time: {total_elapsed/60:.1f} min")
    return best_val_iou
