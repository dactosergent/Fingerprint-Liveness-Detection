"""
prepare_dataset.py
------------------
Step 1: Data Collection and Split Setup.

Reads raw, unsplit images from:
    data/live/    (>= 30 genuine fingertip photos)
    data/spoof/   (>= 30 spoof artifact photos)

and copies them into a stratified 70 / 15 / 15 (train / val / test) split at:
    dataset_split/train/live,  dataset_split/train/spoof
    dataset_split/val/live,    dataset_split/val/spoof
    dataset_split/test/live,   dataset_split/test/spoof

Class balance (live vs spoof ratio) is preserved in every split because the
split is computed independently, per class.

Usage:
    python prepare_dataset.py
    python prepare_dataset.py --data_dir data --out_dir dataset_split --seed 42
"""

import argparse
import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def list_images(folder: Path):
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTENSIONS])


def split_class(files, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42):
    """Split one class's file list into train/val/test preserving the 70/15/15 ratio."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    train_files, temp_files = train_test_split(
        files, train_size=train_ratio, random_state=seed, shuffle=True
    )
    # val and test should each be val_ratio/(val_ratio+test_ratio) of the remainder
    relative_val = val_ratio / (val_ratio + test_ratio)
    val_files, test_files = train_test_split(
        temp_files, train_size=relative_val, random_state=seed, shuffle=True
    )
    return train_files, val_files, test_files


def copy_files(files, dest_dir: Path):
    dest_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, dest_dir / f.name)


def main():
    parser = argparse.ArgumentParser(description="Split live/spoof images into train/val/test.")
    parser.add_argument("--data_dir", type=str, default="data", help="Folder containing live/ and spoof/ subfolders")
    parser.add_argument("--out_dir", type=str, default="dataset_split", help="Output folder for the split dataset")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)

    for class_name in ["live", "spoof"]:
        class_dir = data_dir / class_name
        if not class_dir.exists():
            raise FileNotFoundError(
                f"Expected folder '{class_dir}' not found. "
                f"Place your images in {data_dir}/live/ and {data_dir}/spoof/ first."
            )

        files = list_images(class_dir)
        if len(files) < 30:
            print(f"WARNING: only {len(files)} images found in {class_dir} "
                  f"(assignment requires a minimum of 30).")

        train_files, val_files, test_files = split_class(
            files, args.train_ratio, args.val_ratio, args.test_ratio, args.seed
        )

        copy_files(train_files, out_dir / "train" / class_name)
        copy_files(val_files, out_dir / "val" / class_name)
        copy_files(test_files, out_dir / "test" / class_name)

        print(f"[{class_name.upper():5s}] total={len(files):3d}  "
              f"train={len(train_files):3d}  val={len(val_files):3d}  test={len(test_files):3d}")

    print(f"\nDone. Split dataset written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
