"""
Sinh train/val/test manifest CSV từ dataset ảnh tĩnh đặt tại data/raw/.

Cấu trúc thư mục RAW yêu cầu: mỗi lớp cảm xúc là 1 thư mục con, chứa các ảnh khuôn mặt
đã crop sẵn (không quan trọng định dạng tên file):

    data/raw/
    ├── happiness/*.jpg
    ├── disgust/*.jpg
    ├── repression/*.jpg
    ├── surprise/*.jpg
    ├── fear/*.jpg
    ├── sadness/*.jpg
    └── others/*.jpg

Tên thư mục con phải khớp với config.CLASS_LABELS.

Cách dùng: python build_manifest_template.py
    -> sinh ra data/processed/{train,val,test}_manifest.csv (~71/14/14) với đường dẫn tương đối
       so với thư mục gốc dự án (portable giữa các máy).

CHỐNG RÒ RỈ DỮ LIỆU: nhiều ảnh là biến thể của cùng một ảnh nguồn (reg_img10.jpg, reg_img10 (2).jpg,
reg_img10 (3).jpg ...). Chia ngẫu nhiên theo từng ảnh sẽ đưa các biến thể gần như giống hệt nhau vào
cả train và test, làm số liệu đánh giá cao giả tạo. Vì vậy các ảnh cùng "nhóm" (cùng nhãn + cùng tên
gốc sau khi bỏ hậu tố " (n)") luôn nằm trọn trong một tập, chia bằng StratifiedGroupKFold.
Manifest cũ (nếu có) được sao lưu sang data/processed/legacy/ trước khi ghi đè.
"""

import os
import re
import shutil

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config import CLASS_LABELS, PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, RANDOM_SEED, SPLIT_NUM_FOLDS

_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
_VARIANT_SUFFIX = re.compile(r"\s*\(\d+\)$")


def group_id(label, filename):
    """Nhóm ảnh nguồn: nhãn + tên file bỏ đuôi mở rộng và hậu tố ' (n)'."""
    stem = _VARIANT_SUFFIX.sub("", os.path.splitext(filename)[0])
    return f"{label}/{stem}"


def _iter_raw_images():
    """Quét data/raw/<label>/*.jpg, trả về DataFrame (image_path tương đối, label, group)."""
    rows = []
    for label in CLASS_LABELS:
        label_dir = os.path.join(RAW_DIR, label)
        if not os.path.isdir(label_dir):
            continue
        for filename in sorted(os.listdir(label_dir)):
            if filename.lower().endswith(_IMAGE_EXTENSIONS):
                relative = os.path.relpath(os.path.join(label_dir, filename), PROJECT_ROOT).replace(os.sep, "/")
                rows.append({"image_path": relative, "label": label, "group": group_id(label, filename)})

    if not rows:
        raise FileNotFoundError(
            f"Không tìm thấy ảnh nào trong {RAW_DIR}/<label>/. Hãy đặt ảnh theo cấu trúc "
            "mô tả ở đầu file này trước khi chạy build_manifest_template.py."
        )
    return pd.DataFrame(rows)


def split_by_group(data, num_folds=SPLIT_NUM_FOLDS, seed=RANDOM_SEED):
    """Chia (train, val, test): 1 fold test, 1 fold val, còn lại train; các nhóm không bị tách đôi."""
    if num_folds < 3:
        raise ValueError("num_folds phải >= 3 để có đủ train/val/test")
    splitter = StratifiedGroupKFold(n_splits=num_folds, shuffle=True, random_state=seed)
    folds = [test_idx for _, test_idx in splitter.split(data, data["label"], groups=data["group"])]
    test_df = data.iloc[folds[0]]
    val_df = data.iloc[folds[1]]
    train_df = data.iloc[[i for fold in folds[2:] for i in fold]]
    return train_df, val_df, test_df


def assert_no_group_leakage(train_df, val_df, test_df):
    splits = {"train": set(train_df["group"]), "val": set(val_df["group"]), "test": set(test_df["group"])}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = splits[a] & splits[b]
        if shared:
            raise AssertionError(f"Rò rỉ dữ liệu: {len(shared)} nhóm ảnh xuất hiện ở cả {a} và {b}")


def _backup_legacy_manifests():
    legacy_dir = os.path.join(PROCESSED_DIR, "legacy")
    for name in ("train", "val", "test"):
        source = os.path.join(PROCESSED_DIR, f"{name}_manifest.csv")
        target = os.path.join(legacy_dir, f"{name}_manifest.csv")
        if os.path.isfile(source) and not os.path.isfile(target):
            os.makedirs(legacy_dir, exist_ok=True)
            shutil.copy2(source, target)
            print(f"Đã sao lưu manifest cũ: {target}")


def build_manifests(num_folds=SPLIT_NUM_FOLDS, seed=RANDOM_SEED):
    data = _iter_raw_images()
    train_df, val_df, test_df = split_by_group(data, num_folds, seed)
    assert_no_group_leakage(train_df, val_df, test_df)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    _backup_legacy_manifests()
    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        output_path = os.path.join(PROCESSED_DIR, f"{name}_manifest.csv")
        df[["image_path", "label"]].to_csv(output_path, index=False)
        print(f"Đã ghi {len(df)} ảnh ({df['group'].nunique()} nhóm) vào {output_path}: {df['label'].value_counts().to_dict()}")


if __name__ == "__main__":
    build_manifests()

