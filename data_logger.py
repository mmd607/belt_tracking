# -*- coding: utf-8 -*-
"""
data_logger.py
================
مدیریت ذخیره‌سازی رویدادهای شمارش در یک فایل CSV، شامل زمان دقیق ورود و
خروج هر قطعه به/از ناحیه‌ی دید دوربین و وضعیت نهایی آن (سالم/معیوب).
"""

import csv
import os
from datetime import datetime


class DataLogger:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        self._entry_times = {}  # object_id -> زمان ورود (اولین مشاهده)

        os.makedirs(os.path.dirname(csv_path) or ".", exist_ok=True)

        # اگر فایل وجود ندارد، آن را با هدر مناسب بساز.
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, mode="w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "object_id",
                        "class_name",
                        "status",
                        "entry_time",
                        "exit_time",
                        "duration_sec",
                    ]
                )

    # ------------------------------------------------------------------ #
    def mark_entry(self, object_id):
        """ثبت زمان ورود قطعه (اولین باری که تشخیص داده می‌شود)."""
        if object_id not in self._entry_times:
            self._entry_times[object_id] = datetime.now()

    # ------------------------------------------------------------------ #
    def log_crossing(self, object_id, class_name, status):
        """
        ثبت یک ردیف کامل در CSV در لحظه‌ی عبور قطعی قطعه از خط شمارش.
        """
        entry_time = self._entry_times.get(object_id, datetime.now())
        exit_time = datetime.now()
        duration = (exit_time - entry_time).total_seconds()

        with open(self.csv_path, mode="a", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    object_id,
                    class_name or "unknown",
                    status,
                    entry_time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                    exit_time.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                    f"{duration:.3f}",
                ]
            )

        self._entry_times.pop(object_id, None)

    # ------------------------------------------------------------------ #
    def write_summary(self, summary_path, total, ok, ng, elapsed_seconds):
        """نوشتن یک فایل خلاصه‌ی متنی در پایان اجرای برنامه."""
        with open(summary_path, mode="w", encoding="utf-8") as f:
            f.write("خلاصه‌ی گزارش Belt Tracking\n")
            f.write("=" * 40 + "\n")
            f.write(f"زمان اجرا (ثانیه): {elapsed_seconds:.1f}\n")
            f.write(f"مجموع قطعات شمارش‌شده: {total}\n")
            f.write(f"قطعات سالم (OK): {ok}\n")
            f.write(f"قطعات معیوب (NG): {ng}\n")
            if total > 0:
                f.write(f"نرخ معیوبی: {(ng/total)*100:.2f}%\n")
