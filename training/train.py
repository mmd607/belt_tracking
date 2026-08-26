# -*- coding: utf-8 -*-
"""
train.py
=========
اسکریپت آموزش (Fine-tuning) مدل YOLO روی دیتاست اختصاصی خط تولید.

پیش‌نیاز: قبل از اجرای این فایل، حتماً prepare_dataset.py را اجرا کرده
باشید تا data.yaml و پوشه‌های train/val ساخته شده باشند.

نحوه‌ی اجرا:
    python train.py --data /path/to/dataset/data.yaml --epochs 100 --imgsz 640

بعد از اتمام آموزش، بهترین وزن آموزش‌دیده در مسیر:
    runs/detect/train/weights/best.pt
ذخیره می‌شود. این مسیر را در MODEL_PATH فایل config.py پروژه‌ی اصلی
Belt Tracking قرار دهید.
"""

import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="آموزش مدل YOLO برای Belt Tracking")
    parser.add_argument("--data", required=True, help="مسیر فایل data.yaml")
    parser.add_argument("--base-model", default="yolov8n.pt", help="مدل پایه برای شروع آموزش (transfer learning)")
    parser.add_argument("--epochs", type=int, default=100, help="تعداد epoch های آموزش")
    parser.add_argument("--imgsz", type=int, default=640, help="اندازه‌ی تصویر ورودی")
    parser.add_argument("--batch", type=int, default=16, help="اندازه‌ی batch (اگر حافظه کم است کاهش دهید)")
    parser.add_argument("--device", default="cuda:0", help="'cuda:0' برای GPU یا 'cpu'")
    parser.add_argument("--patience", type=int, default=20, help="توقف زودهنگام اگر بهبودی در این تعداد epoch نبود")
    args = parser.parse_args()

    print(f"[INFO] بارگذاری مدل پایه: {args.base_model}")
    model = YOLO(args.base_model)

    print("[INFO] شروع آموزش...")
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        patience=args.patience,
        # افزایش داده‌ی خودکار (Data Augmentation) برای تعمیم بهتر روی
        # شرایط مختلف نوری و زاویه‌ی دوربین در محیط صنعتی
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.4,
        fliplr=0.5,
    )

    print("[INFO] آموزش تمام شد. اعتبارسنجی نهایی روی داده‌ی val:")
    model.val(data=args.data)

    print("\n" + "=" * 50)
    print("وزن نهایی مدل معمولاً در این مسیر ذخیره شده:")
    print("runs/detect/train/weights/best.pt")
    print("این مسیر را در MODEL_PATH فایل config.py پروژه اصلی قرار دهید.")
    print("=" * 50)


if __name__ == "__main__":
    main()
