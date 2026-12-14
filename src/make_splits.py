from pathlib import Path
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

from src.transforms import CLASSES, LABEL2IDX

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def build_splits(data_dir: Path = PROJECT_ROOT / "data", seed: int = 42) -> Path:
    data_dir = Path(data_dir)
    records = []

    for label in CLASSES:
        class_dir = data_dir / label
        if not class_dir.exists():
            continue

        for img_path in sorted(class_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue

            try:
                with Image.open(img_path) as img:
                    img.verify()
                with Image.open(img_path) as img:
                    rgb_img = img.convert("RGB")
                    w, h = rgb_img.size
                    mode = rgb_img.mode
            except (OSError, UnidentifiedImageError) as exc:
                raise RuntimeError(f"Broken or unreadable image: {img_path}") from exc

            rel_path = img_path.relative_to(PROJECT_ROOT).as_posix()
            records.append({
                "class": label,
                "path": rel_path,
                "width": w,
                "height": h,
                "mode": mode,
                "label_id": LABEL2IDX[label],
            })

    if not records:
        raise ValueError(f"No valid images found in {data_dir}. Check dataset folders.")

    df = pd.DataFrame(records)

    trainval_df, test_df = train_test_split(
        df,
        test_size=0.15,
        stratify=df["label_id"],
        random_state=seed,
    )
    val_ratio_from_trainval = 0.15 / 0.85
    train_df, val_df = train_test_split(
        trainval_df,
        test_size=val_ratio_from_trainval,
        stratify=trainval_df["label_id"],
        random_state=seed,
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    splits_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / "splits.csv"
    splits_df.to_csv(out_path, index=False)
    return out_path


if __name__ == "__main__":
    saved = build_splits()
    result_df = pd.read_csv(saved)
    print(f"Splits saved to: {saved}")
    print("Split counts:", result_df["split"].value_counts().to_dict())