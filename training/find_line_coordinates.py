# -*- coding: utf-8 -*-
"""
find_line_coordinates.py
==========================
یک ابزار کمکی ساده برای پیدا کردن مختصات پیکسلی خط شمارش.

این اسکریپت یک فریم نمونه از ویدیوی شما را می‌گیرد (پیش‌فرض: از وسط
ویدیو، چون معمولاً واضح‌تر از فریم اول است)، یک شبکه‌ی مختصات (Grid) هر
۵۰ پیکسل رویش رسم می‌کند و آن را ذخیره می‌کند. با نگاه کردن به خطوط شبکه
می‌توانید مختصات (x, y) دو نقطه‌ی روی خط شمارش مورد نظرتان را به‌راحتی
تخمین بزنید، بدون نیاز به نرم‌افزار جانبی.

نحوه‌ی اجرا:
    python find_line_coordinates.py --video "X:\\ai projects\\belt_tracking\\data\\videos\\v1.mov"

خروجی:
    یک فایل به نام frame_with_grid.png در همان پوشه ساخته می‌شود.
"""

import argparse
import cv2


def main():
    parser = argparse.ArgumentParser(description="پیدا کردن مختصات خط شمارش با رسم شبکه‌ی مختصات")
    parser.add_argument("--video", required=True, help="مسیر فایل ویدیو")
    parser.add_argument("--output", default="frame_with_grid.png", help="مسیر ذخیره‌ی تصویر خروجی")
    parser.add_argument("--grid-step", type=int, default=50, help="فاصله‌ی خطوط شبکه به پیکسل")
    parser.add_argument(
        "--frame-position",
        type=float,
        default=0.5,
        help="کدام بخش از ویدیو را بگیرد (0.0=اول, 0.5=وسط, 1.0=آخر)",
    )
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError(f"امکان باز کردن ویدیو '{args.video}' وجود ندارد.")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_frame = int(total_frames * args.frame_position)
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)

    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("امکان خواندن فریم از ویدیو وجود ندارد.")

    height, width = frame.shape[:2]
    print(f"[INFO] اندازه‌ی فریم: {width} x {height}")
    print(f"[INFO] فریم شماره {target_frame} از مجموع {total_frames} فریم گرفته شد.")

    step = args.grid_step
    grid_color = (0, 255, 0)
    text_color = (0, 255, 255)

    # رسم خطوط عمودی + برچسب مختصات x
    for x in range(0, width, step):
        cv2.line(frame, (x, 0), (x, height), grid_color, 1)
        cv2.putText(frame, str(x), (x + 2, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.35, text_color, 1)

    # رسم خطوط افقی + برچسب مختصات y
    for y in range(0, height, step):
        cv2.line(frame, (0, y), (width, y), grid_color, 1)
        cv2.putText(frame, str(y), (2, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, text_color, 1)

    cv2.imwrite(args.output, frame)
    print(f"[INFO] تصویر با شبکه‌ی مختصات ذخیره شد: {args.output}")
    print("[INFO] این فایل را باز کنید و مختصات دو نقطه‌ی روی خط شمارش مورد نظرتان را از روی خطوط شبکه تخمین بزنید.")


if __name__ == "__main__":
    main()
