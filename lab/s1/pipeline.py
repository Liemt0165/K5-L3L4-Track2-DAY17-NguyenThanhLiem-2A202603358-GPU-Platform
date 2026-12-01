"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 64
INFER_BATCH = 64
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"]).permute(0, 3, 1, 2).contiguous()  # uint8 NCHW 32x32
        self.y = torch.from_numpy(d[f"y_{split}"]).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def _preprocess_batch(x: torch.Tensor) -> torch.Tensor:
    """Convert uint8 NCHW 32x32 batch on device to normalized float32 64x64."""
    x = x.float().div_(255.0)
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    return x.sub_(mean).div_(std)


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=NUM_WORKERS)


def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH,
                                       shuffle=False, num_workers=NUM_WORKERS)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    losses = []
    for step, (x, y) in enumerate(loader):
        x = _preprocess_batch(x.to(device))
        if device.type == "cuda":
            x = x.to(memory_format=torch.channels_last)
        y = y.to(device)
        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            loss = F.cross_entropy(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
        if step % 100 == 0:
            print(f"  step {step:4d}  loss {np.mean(losses[-100:]):.3f}")
    return losses


def prepare_for_inference(model, device):
    if device.type == "cuda":
        return model.to(device=device, memory_format=torch.channels_last).eval()
    return model.to(device).eval()


@torch.no_grad()
def infer_step(model, x):
    xp = _preprocess_batch(x)
    if x.device.type == "cuda":
        xp = xp.to(memory_format=torch.channels_last)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(x.device.type == "cuda")):
        return model(xp)
