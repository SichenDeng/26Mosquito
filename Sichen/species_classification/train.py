"""Train a ResNet-50 baseline for aegypti vs albopictus with transfer learning.

Two stages:
  1. Freeze the pretrained backbone, train only the new 2-class layer (fast, safe start).
  2. Unfreeze everything and fine-tune with a small learning rate (adapts features to mosquitoes).
After every epoch we evaluate on the val set and keep the checkpoint with the lowest val loss.

Usage:
  python train.py                                        # full run
  python train.py --epochs-head 1 --epochs-finetune 1 --limit-batches 5   # quick smoke test
"""
import argparse
import csv
import random
import time
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from dataset import CLASSES, IMAGENET_MEAN, IMAGENET_STD, INPUT_SIZE, MosquitoDataset, build_transforms

ROOT = Path(__file__).resolve().parent


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")   # NVIDIA GPU (Windows laptop)
    if torch.backends.mps.is_available():
        return torch.device("mps")    # Apple GPU (Mac)
    return torch.device("cpu")


# Pretrained backbones to compare. The third entry is the attribute holding the classifier
# head, which is what gets replaced and what stays trainable while the backbone is frozen.
# ResNet-50 is the 2015 baseline; EfficientNet-V2 and ConvNeXt are the newer families our
# collaborators suggested, and both still run on a Raspberry Pi (a ViT would not).
ARCHITECTURES = {
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2, "fc"),
    "efficientnet_v2_s": (models.efficientnet_v2_s,
                          models.EfficientNet_V2_S_Weights.IMAGENET1K_V1, "classifier"),
    "convnext_tiny": (models.convnext_tiny,
                      models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1, "classifier"),
}


def replace_head(model, head_name, n_classes):
    """Swap the final Linear (1000 ImageNet classes) for one with our number of classes."""
    head = getattr(model, head_name)
    if isinstance(head, nn.Linear):
        setattr(model, head_name, nn.Linear(head.in_features, n_classes))
    else:  # a Sequential ending in the Linear (efficientnet, convnext)
        head[-1] = nn.Linear(head[-1].in_features, n_classes)


def build_model(arch="resnet50", pretrained=True):
    """Backbone pretrained on ImageNet (1.2M photos): its early layers already detect edges,
    textures and patterns, which transfers to mosquitoes."""
    builder, weights, head_name = ARCHITECTURES[arch]
    model = builder(weights=weights if pretrained else None)
    replace_head(model, head_name, len(CLASSES))
    return model, head_name


def load_checkpoint(path, device):
    """Rebuild the model from a best.pt saved by this script. Returns (model, checkpoint dict)."""
    checkpoint = torch.load(path, map_location=device)
    # Checkpoints written before several architectures were supported have no "arch" key.
    arch = checkpoint.get("arch", "resnet50")
    builder, _, head_name = ARCHITECTURES[arch]
    model = builder(weights=None)  # no need to download ImageNet weights: we load our own
    replace_head(model, head_name, len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device).eval(), checkpoint


def set_backbone_trainable(model, trainable, head_name="fc"):
    for name, param in model.named_parameters():
        if not name.startswith(head_name + "."):
            param.requires_grad = trainable


def run_epoch(model, loader, criterion, device, optimizer=None, limit_batches=None):
    """One pass over the data. Trains if an optimizer is given, otherwise only evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, seen = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for i, (images, labels) in enumerate(loader):
            if limit_batches and i >= limit_batches:
                break
            images, labels = images.to(device), labels.to(device)
            logits = model(images)                 # raw scores, shape (batch, 2)
            loss = criterion(logits, labels)       # how wrong the scores are
            if training:
                optimizer.zero_grad()
                loss.backward()                    # compute gradients
                optimizer.step()                   # update weights a little
            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += len(labels)
    return total_loss / seen, correct / seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs-head", type=int, default=5)
    parser.add_argument("--epochs-finetune", type=int, default=15)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--lr-finetune", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--limit-batches", type=int, default=None, help="only for quick tests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-dir", default="data/processed/ong2021_800",
                        help="image folder relative to this script; data/processed/ong2021_800_masked = mosquito only")
    parser.add_argument("--arch", default="resnet50", choices=sorted(ARCHITECTURES),
                        help="backbone to compare; everything else stays the same")
    parser.add_argument("--input-size", type=int, nargs=2, default=list(INPUT_SIZE),
                        metavar=("H", "W"), help="use 384 384 for the square crops")
    parser.add_argument("--tag", default="", help="suffix on the run folder, e.g. convnext_crops")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = get_device()
    input_size = tuple(args.input_size)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else "")
    run_dir = ROOT / "runs" / stamp
    run_dir.mkdir(parents=True)
    print(f"device: {device} | arch: {args.arch} | input: {input_size} | "
          f"images: {args.image_dir} | saving to {run_dir}")

    image_dir = ROOT / args.image_dir
    train_loader = DataLoader(
        MosquitoDataset("train", build_transforms(train=True, input_size=input_size), image_dir),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(
        MosquitoDataset("val", build_transforms(train=False, input_size=input_size), image_dir),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model, head_name = build_model(args.arch)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()

    stages = [("head", args.epochs_head, args.lr_head, False),
              ("finetune", args.epochs_finetune, args.lr_finetune, True)]
    best_val_loss, history, epoch = float("inf"), [], 0
    for stage, n_epochs, lr, backbone_trainable in stages:
        set_backbone_trainable(model, backbone_trainable, head_name)
        # Only parameters with requires_grad=True are given to the optimizer
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        for _ in range(n_epochs):
            epoch += 1
            start = time.time()
            train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer, args.limit_batches)
            val_loss, val_acc = run_epoch(model, val_loader, criterion, device, None, args.limit_batches)
            history.append({"epoch": epoch, "stage": stage, "train_loss": train_loss, "train_acc": train_acc,
                            "val_loss": val_loss, "val_acc": val_acc})
            mark = ""
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                # Save everything needed to use the model later, not just the weights
                torch.save({"model_state": model.state_dict(), "arch": args.arch, "classes": CLASSES,
                            "input_size": input_size, "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
                            "image_dir": args.image_dir,
                            "epoch": epoch, "val_loss": val_loss, "val_acc": val_acc},
                           run_dir / "best.pt")
                mark = "  <- best, saved"
            print(f"[{stage:8}] epoch {epoch:2d} | train loss {train_loss:.3f} acc {train_acc:.3f} | "
                  f"val loss {val_loss:.3f} acc {val_acc:.3f} | {time.time() - start:.0f}s{mark}", flush=True)

    with open(run_dir / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(f"done. best val loss {best_val_loss:.3f}, checkpoint: {run_dir / 'best.pt'}")


if __name__ == "__main__":  # required on Mac/Windows when DataLoader uses num_workers > 0
    main()
