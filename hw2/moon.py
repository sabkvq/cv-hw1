import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms import functional as TF

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def params(model):
    return sum(p.numel() for p in model.parameters())


class TinyImageNetDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        with Image.open(path) as im:
            x = self.transform(im.convert("RGB"))
        return x, label


def tiny_loaders(root, size=64, batch_size=32, seed=42, classes=None):
    """Stratify official train 80/20; reserve labelled official val as test.

    Official Tiny ImageNet test has no public labels: never report its metrics.
    Class indices are shared across all three partitions.
    """
    root = Path(root)
    if not (root / "wnids.txt").exists():
        raise FileNotFoundError(f"Tiny ImageNet not found: {root}.")
    classes = classes or sorted((root / "wnids.txt").read_text().split())[:10]
    if len(classes) != 10 or len(set(classes)) != 10:
        raise ValueError("Choose exactly 10 distinct wnids")
    mapping = {c: i for i, c in enumerate(classes)}
    samples = [
        (str(p), mapping[c])
        for c in classes
        for p in sorted((root / "train" / c / "images").glob("*.JPEG"))
    ]
    train, val = train_test_split(
        samples, test_size=0.2, random_state=seed, stratify=[y for _, y in samples]
    )
    ann = root / "val/val_annotations.txt"
    test = [
        (str(root / "val/images" / row[0]), mapping[row[1]])
        for line in ann.read_text().splitlines()
        if (row := line.split())[1] in mapping
    ]
    assert len(samples) == 5000 and len(test) == 500, "Incomplete Tiny ImageNet data"
    assert not ({p for p, _ in train} & {p for p, _ in val})
    train_tf = T.Compose(
        [
            T.Resize((size, size)),
            T.RandomCrop(size, padding=4),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.1, 0.1, 0.1),
            T.ToTensor(),
            T.Normalize(MEAN, STD),
        ]
    )
    eval_tf = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])
    generator = torch.Generator().manual_seed(seed)
    loaders = [
        DataLoader(
            TinyImageNetDataset(s, tf),
            batch_size=batch_size,
            shuffle=(i == 0),
            num_workers=2,
            persistent_workers=True,
            pin_memory=DEVICE.type == "cuda",
            generator=generator if i == 0 else None,
        )
        for i, (s, tf) in enumerate([(train, train_tf), (val, eval_tf), (test, eval_tf)])
    ]
    split = {
        "seed": seed,
        "classes": classes,
        "train": [p for p, _ in train],
        "val": [p for p, _ in val],
        "test": [p for p, _ in test],
    }
    return (*loaders, split)


def conv(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class Encoder(nn.Module):
    channels = (32, 64, 96, 128, 192)

    def __init__(self):
        super().__init__()
        cin = 3
        stages = []
        for i, c in enumerate(self.channels):
            stages.append(nn.Sequential(nn.MaxPool2d(2) if i else nn.Identity(), conv(cin, c)))
            cin = c
        self.stages = nn.ModuleList(stages)

    def forward(self, x):
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class Classifier128(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.encoder = Encoder()
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(192, num_classes)
        )

    def forward(self, x):
        return self.head(self.encoder(x)[-1])


class UNet(nn.Module):
    """Four down/up stages, base 32, capped channels to stay below 2.5M."""

    def __init__(self, encoder=None):
        super().__init__()
        self.encoder = encoder if encoder is not None else Encoder()
        cs = self.encoder.channels
        self.decoder = nn.ModuleList([conv(cs[i] + cs[i - 1], cs[i - 1]) for i in range(4, 0, -1)])
        self.out = nn.Conv2d(cs[0], 1, 1)

    def forward(self, x):
        fs = self.encoder(x)
        x = fs[-1]
        for block, skip in zip(self.decoder, reversed(fs[:-1])):
            x = nn.functional.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            x = block(torch.cat([x, skip], dim=1))
        return self.out(x)  # logits; apply sigmoid only for predictions/Dice


class MoonDataset(Dataset):
    def __init__(self, pairs, train=False):
        self.pairs, self.train = pairs, train

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        image, mask = self.pairs[i]
        with Image.open(image) as im:
            x = im.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
        with Image.open(mask) as im:
            y = im.convert("L").resize((128, 128), Image.Resampling.NEAREST)
        if self.train:
            if random.random() < 0.5:
                x, y = TF.hflip(x), TF.hflip(y)
            if random.random() < 0.5:
                x, y = TF.vflip(x), TF.vflip(y)
        return TF.normalize(TF.to_tensor(x), MEAN, STD), torch.from_numpy(
            (np.array(y) > 0).astype("float32")
        ).unsqueeze(0)


def moon_loaders(root, batch_size=8, seed=42):
    root = Path(root)
    images = sorted((root / "images/render").glob("render*.png"))
    if not images:
        raise FileNotFoundError(f"No Moon images at {root}")
    pairs = [
        (str(p), str(root / "images/ground" / ("ground" + p.name.removeprefix("render"))))
        for p in images
    ]
    missing = [m for _, m in pairs if not Path(m).exists()]
    if missing:
        raise FileNotFoundError(f"Missing masks: {missing[:3]}")
    train, val = train_test_split(pairs, test_size=0.2, random_state=seed)
    loaders = [
        DataLoader(
            MoonDataset(s, train=i == 0),
            batch_size=batch_size,
            shuffle=i == 0,
            num_workers=2,
            persistent_workers=True,
            generator=torch.Generator().manual_seed(seed) if i == 0 else None,
            pin_memory=DEVICE.type == "cuda",
        )
        for i, s in enumerate([train, val])
    ]
    return (*loaders, {"seed": seed, "train": train, "val": val})


def seg_loss(logits, y):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, y)
    p = logits.sigmoid()
    dims = (1, 2, 3)
    dice = (2 * (p * y).sum(dims) + 1e-6) / (p.sum(dims) + y.sum(dims) + 1e-6)
    return 0.5 * bce + 0.5 * (1 - dice.mean())


def epoch(model, loader, optimizer=None, task="classification", frozen_encoder=False):
    training = optimizer is not None
    model.train(training)
    # Frozen BN running statistics must not change.
    if frozen_encoder:
        model.encoder.eval()
    total = loss_sum = correct = tp = fp = fn = pixels = 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x)
            out = out.float()
            loss = (
                seg_loss(out, y) if task == "segmentation" else nn.functional.cross_entropy(out, y)
            )
            if training:
                loss.backward()
                optimizer.step()
            n = len(x)
            total += n
            loss_sum += loss.item() * n
            if task == "classification":
                correct += (out.argmax(1) == y).sum().item()
            else:
                p = out.detach() > 0
                t = y.bool()
                tp += (p & t).sum().item()
                fp += (p & ~t).sum().item()
                fn += (~p & t).sum().item()
                correct += (p == t).sum().item()
                pixels += t.numel()
    if not total:
        raise ValueError("Empty loader")
    if task == "classification":
        return {"loss": loss_sum / total, "accuracy": correct / total}
    return {
        "loss": loss_sum / total,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 1.0,
        "dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
        "pixel_accuracy": correct / pixels,
    }


def fit(
    model,
    train,
    val,
    outdir,
    epochs,
    lr=0.001,
    task="classification",
    frozen_encoder=False,
    config=None,
):
    outdir = Path(outdir)
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(f"Use a new run name: {outdir}")
    outdir.mkdir(parents=True, exist_ok=True)
    model = model.to(DEVICE)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    key = "accuracy" if task == "classification" else "iou"
    best = -1.0
    rows = []
    cfg = {
        "epochs": epochs,
        "lr": lr,
        "task": task,
        "frozen_encoder": frozen_encoder,
        "parameters": params(model),
        "device": str(DEVICE),
        **(config or {}),
    }
    (outdir / "config.json").write_text(json.dumps(cfg, indent=2))
    for e in range(epochs):
        tr = epoch(model, train, opt, task, frozen_encoder)
        va = epoch(model, val, None, task, frozen_encoder)
        row = {
            "epoch": e + 1,
            **{"train_" + k: v for k, v in tr.items()},
            **{"val_" + k: v for k, v in va.items()},
        }
        rows.append(row)
        pd.DataFrame(rows).to_csv(outdir / "history.csv", index=False)
        print(row)
        if va[key] > best:
            best = va[key]
            torch.save(
                {"model": model.state_dict(), "config": cfg, "epoch": e + 1, "val": va},
                outdir / "best.pt",
            )
    model.load_state_dict(
        torch.load(outdir / "best.pt", map_location=DEVICE, weights_only=True)["model"]
    )
    return pd.DataFrame(rows)


def plot_history(history):
    metrics = [c[6:] for c in history if c.startswith("train_")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 4), squeeze=False)
    for ax, m in zip(axes[0], metrics):
        for split in ["train", "val"]:
            ax.plot(history.epoch, history[split + "_" + m], label=split)
        ax.set(xlabel="epoch", title=m)
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def show_masks(model, loader, n=4):
    model.eval()
    x, y = next(iter(loader))
    n = min(n, len(x))
    with torch.no_grad():
        p = model(x[:n].to(DEVICE)).sigmoid().cpu() > 0.5
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
    for i in range(n):
        image = (x[i] * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None]).clamp(
            0, 1
        )
        for ax, img, title in zip(
            axes[i], [image.permute(1, 2, 0), p[i, 0], y[i, 0]], ["Input", "Prediction", "GT"]
        ):
            ax.imshow(img, cmap="gray")
            ax.set_title(title)
            ax.axis("off")
    plt.tight_layout()
    plt.show()
