"""Vision-X — Diabetic Retinopathy Classification. Shared input and model definitions."""

import os
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = Path(os.environ.get("VISION_X_WORK", ROOT / "private"))
PRIVATE.mkdir(parents=True, exist_ok=True)
data_dir = Path(os.environ.get("APTOS_ROOT", PRIVATE / "aptos2019"))


def image_dir(split):
    folder = data_dir / f"{split}_images"
    nested = folder / folder.name
    return nested if nested.is_dir() else folder


def resize_with_padding(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    processed_img = ImageOps.pad(
        img,
        (224, 224),
        color="black",
    )

    return processed_img


base_transform = transforms.Compose(
    [
        transforms.Lambda(resize_with_padding),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


class RetinalDataset(Dataset):
    def __init__(self, dataframe, image_dir, transform):
        self.dataframe = dataframe
        self.image_dir = image_dir
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        image_path = self.image_dir / (row["id_code"] + ".png")
        with Image.open(image_path) as img:
            image_tensor = self.transform(img)
            label_tensor = torch.tensor(row["referable"]).float()

        return image_tensor, label_tensor


def loader(frame, split):
    rows = frame[frame["split"] == split].reset_index(drop=True)
    ds = RetinalDataset(rows, image_dir(split), base_transform)
    return DataLoader(
        ds,
        batch_size=8,
        shuffle=(split == "train"),
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def classifier(pretrained):
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    net = models.resnet18(weights=weights)
    net.requires_grad_(False)
    net.fc = nn.Linear(net.fc.in_features, 1)
    return net
