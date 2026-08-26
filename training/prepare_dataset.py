# -*- coding: utf-8 -*-
"""
prepare_dataset.py
====================
این اسکریپت یک دیتاست خام به فرمت YOLO (پوشه‌ی images/ و labels/ با فایل
classes.txt) را می‌گیرد و آن را به ساختار استاندارد مورد نیاز Ultralytics
YOLO برای آموزش تبدیل می‌کند:

    dataset/
    ├── images/
    │   ├── train/
    │   └── val/
    ├── labels/
    │   ├── train/
    │   └── val/
    └── data.yaml

نحوه‌ی اجرا:
    python prepare_dataset.py --source /path/to/data --output /path/to/dataset --val-ratio 0.15

نکته: "source" باید همان پوشه‌ای باشد که شامل زیرپوشه‌های images/ و
labels/ و فایل classes.txt است (دقیقاً همان ساختاری که از Roboflow /
Label Studio صادر می‌شود).
"""

import argparse
import os
import random
import shutil


def load_classes(source_dir):
    classes_path = os.path.join(source_dir, "classes.txt")
    with open(classes_path, encoding="utf-8-sig") as f:
        classes = [line.strip() for line in f if line.strip()]
    return classes


def find_image_label_pairs(source_dir):
    """
    تطبیق هر تصویر با فایل لیبل هم‌نامش. اگر برای تصویری فایل لیبل وجود
    نداشته باشد (یعنی هیچ شیئی در آن لیبل نخورده)، هشدار داده می‌شود ولی
    باز هم می‌توان آن را به‌عنوان تصویر پس‌زمینه (بدون شیء) نگه داشت.
    """
    images_dir = os.path.join(source_dir, "images")
    labels_dir = os.path.join(source_dir, "labels")

    pairs = []
    missing_labels = 0

    for fname in sorted(os.listdir(images_dir)):
        name_no_ext = os.path.splitext(fname)[0]
        label_path = os.path.join(labels_dir, name_no_ext + ".txt")
        image_path = os.path.join(images_dir, fname)

        if not os.path.exists(label_path):
            missing_labels += 1
            label_path = None  # تصویر پس‌زمینه بدون لیبل

        pairs.append((image_path, label_path))

    if missing_labels:
        print(f"[هشدار] {missing_labels} تصویر بدون فایل لیبل متناظر پیدا شد (به عنوان پس‌زمینه در نظر گرفته می‌شوند).")

    return pairs


def split_and_copy(pairs, output_dir, val_ratio, seed=42):
    random.Random(seed).shuffle(pairs)
    val_count = max(1, int(len(pairs) * val_ratio))
    val_pairs = pairs[:val_count]
    train_pairs = pairs[val_count:]

    for split_name, split_pairs in (("train", train_pairs), ("val", val_pairs)):
        img_out = os.path.join(output_dir, "images", split_name)
        lbl_out = os.path.join(output_dir, "labels", split_name)
        os.makedirs(img_out, exist_ok=True)
        os.makedirs(lbl_out, exist_ok=True)

        for image_path, label_path in split_pairs:
            fname = os.path.basename(image_path)
            name_no_ext = os.path.splitext(fname)[0]

            shutil.copy2(image_path, os.path.join(img_out, fname))

            dst_label = os.path.join(lbl_out, name_no_ext + ".txt")
            if label_path is not None:
                shutil.copy2(label_path, dst_label)
            else:
                # تصویر پس‌زمینه: یک فایل لیبل خالی بساز (استاندارد YOLO)
                open(dst_label, "w").close()

    print(f"[INFO] تقسیم انجام شد: {len(train_pairs)} تصویر آموزشی، {len(val_pairs)} تصویر ارزیابی.")
    return len(train_pairs), len(val_pairs)


def write_data_yaml(output_dir, classes):
    yaml_path = os.path.join(output_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(output_dir)}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n\n")
        f.write(f"nc: {len(classes)}\n")
        f.write("names:\n")
        for idx, name in enumerate(classes):
            f.write(f"  {idx}: {name}\n")
    print(f"[INFO] فایل data.yaml ساخته شد: {yaml_path}")
    return yaml_path


def main():
    parser = argparse.ArgumentParser(description="آماده‌سازی دیتاست YOLO برای آموزش")
    parser.add_argument("--source", required=True, help="پوشه‌ی حاوی images/, labels/, classes.txt")
    parser.add_argument("--output", required=True, help="پوشه‌ی خروجی ساختار استاندارد train/val")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="نسبت داده‌ی ارزیابی (پیش‌فرض ۰.۱۵)")
    args = parser.parse_args()

    classes = load_classes(args.source)
    print(f"[INFO] {len(classes)} کلاس پیدا شد: {classes}")

    pairs = find_image_label_pairs(args.source)
    print(f"[INFO] مجموع {len(pairs)} تصویر پیدا شد.")

    split_and_copy(pairs, args.output, args.val_ratio)
    write_data_yaml(args.output, classes)


if __name__ == "__main__":
    main()
