from pathlib import Path
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from src.transforms import get_train_transforms, get_eval_transforms, LABEL2IDX

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_image_path(raw_path: str) -> Path:
    path_obj = Path(raw_path)
    if path_obj.is_absolute() and path_obj.exists():
        return path_obj
    if path_obj.exists():
        return path_obj.resolve()

    # Якщо шлях у CSV був записаний як '..\data\...', прибираємо початкові '..' відносно кореня проєкту
    parts = list(path_obj.parts)
    while parts and parts[0] == "..":
        parts.pop(0)
    candidate = PROJECT_ROOT.joinpath(*parts)
    return candidate


class FlowersDataset(Dataset):
    def __init__(self, csv_path: str | Path, split: str = "train", transform=None):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.transform = transform

        if "label_id" in self.df.columns:
            self.labels = self.df["label_id"].astype(int).tolist()
        else:
            self.labels = self.df["class"].map(LABEL2IDX).astype(int).tolist()

        self.paths = [resolve_image_path(p) for p in self.df["path"].tolist()]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        img_path = self.paths[idx]
        label = self.labels[idx]

        with Image.open(img_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def create_dataloaders(
    splits_csv: str | Path = PROJECT_ROOT / "data" / "splits.csv",
    batch_size: int = 32,
    num_workers: int = 0,
):
    train_dataset = FlowersDataset(splits_csv, split="train", transform=get_train_transforms())
    val_dataset = FlowersDataset(splits_csv, split="val", transform=get_eval_transforms())
    test_dataset = FlowersDataset(splits_csv, split="test", transform=get_eval_transforms())

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader