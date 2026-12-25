# -*- coding: utf-8 -*-
"""
line_counter.py
================
پیاده‌سازی شمارش عبور از خط فرضی (Line Crossing Counter) با مکانیزم
Debounce برای جلوگیری از شمارش اشتباه در اثر لرزش قطعه یا نویز باکس.

منطق کار:
    ۱. برای هر قطعه، «سمت» فعلی آن نسبت به خط (با استفاده از حاصل‌ضرب
       برداری/Cross Product) محاسبه می‌شود: مثبت، منفی یا صفر (روی خط).
    ۲. اگر سمت قطعه نسبت به آخرین سمت "پایدار" ثبت‌شده تغییر کند، این
       تغییر به عنوان یک "نامزد عبور" (Pending Crossing) ثبت می‌شود؛
       ولی هنوز قطعی تلقی نمی‌شود.
    ۳. فقط زمانی که قطعه به مدت LINE_DEBOUNCE_FRAMES فریمِ متوالی در سمت
       جدید باقی بماند، عبور آن «قطعی» می‌شود و شمارش انجام می‌گیرد.
    ۴. هر ID فقط یک بار در طول عمر خود شمارش می‌شود (از طریق مجموعه‌ی
       counted_ids)، حتی اگر به دلیل نویز چند بار به عقب و جلو نوسان کند.

    این ترکیب (سمت پایدار + رأی‌گیری چند فریمی + شمارش یک‌باره‌ی هر ID)
    دقیقاً مکانیزمی است که از شمارش مضاعف ناشی از لرزش نوار نقاله یا
    انسداد موقت جلوگیری می‌کند.
"""


class LineCounter:
    def __init__(self, point1, point2, debounce_frames=4):
        """
        Parameters
        ----------
        point1, point2 : tuple(x, y)
            دو نقطه‌ای که خط فرضی شمارش را تعریف می‌کنند.
        debounce_frames : int
            تعداد فریم‌های متوالی لازم در سمت جدید برای تایید قطعی عبور.
        """
        self.p1 = point1
        self.p2 = point2
        self.debounce_frames = debounce_frames

        self.track_last_stable_side = {}   # object_id -> سمت پایدار آخر (±1)
        self.track_pending = {}            # object_id -> (سمت نامزد, تعداد فریم پیاپی)
        self.counted_ids = set()

        # آمار کلی
        self.count_total = 0
        self.count_ok = 0
        self.count_ng = 0

    # ------------------------------------------------------------------ #
    def _side_of_line(self, point):
        """
        تعیین سمت یک نقطه نسبت به خط با استفاده از حاصل‌ضرب برداری دوبعدی.
        خروجی: 1 (یک سمت)، -1 (سمت دیگر) یا 0 (دقیقاً روی خط).
        """
        x1, y1 = self.p1
        x2, y2 = self.p2
        px, py = point

        cross = (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1)
        if cross > 0:
            return 1
        elif cross < 0:
            return -1
        return 0

    # ------------------------------------------------------------------ #
    def update(self, object_id, centroid, defect_status="OK"):
        """
        به‌روزرسانی وضعیت شمارش برای یک قطعه‌ی خاص در فریم جاری.

        Parameters
        ----------
        object_id : int
            شناسه‌ی یکتای قطعه از CentroidTracker.
        centroid : tuple(x, y)
            مختصات فعلی مرکز قطعه.
        defect_status : str
            وضعیت نهایی قطعه ("OK" یا "NG") در لحظه‌ی عبور.

        Returns
        -------
        bool
            True اگر در همین فراخوانی، عبور قطعی این قطعه از خط ثبت شد.
        """
        side = self._side_of_line(centroid)

        # اولین باری که این قطعه دیده می‌شود: فقط سمت اولیه را ثبت کن.
        if object_id not in self.track_last_stable_side:
            # اگر دقیقاً روی خط ظاهر شده، هنوز سمتی ندارد؛ منتظر بمان.
            if side != 0:
                self.track_last_stable_side[object_id] = side
            return False

        # روی خط است یا سمتش تغییر نکرده -> نامزدی قبلی را پاک کن و برو.
        last_side = self.track_last_stable_side[object_id]
        if side == 0 or side == last_side:
            self.track_pending.pop(object_id, None)
            return False

        # سمت با آخرین سمت پایدار فرق دارد -> این یک نامزد عبور است.
        candidate_side, streak = self.track_pending.get(object_id, (side, 0))
        if candidate_side == side:
            streak += 1
        else:
            candidate_side, streak = side, 1
        self.track_pending[object_id] = (candidate_side, streak)

        # اگر هنوز به تعداد فریم لازم نرسیده، صبر کن (این همان بخشی است
        # که در برابر لرزش لحظه‌ای مقاوم می‌کند).
        if streak < self.debounce_frames:
            return False

        # عبور قطعی شد.
        self.track_last_stable_side[object_id] = side
        self.track_pending.pop(object_id, None)

        if object_id in self.counted_ids:
            # این قطعه قبلاً یک بار شمارش شده؛ دوباره شمارش نکن.
            return False

        self.counted_ids.add(object_id)
        self.count_total += 1
        if defect_status == "NG":
            self.count_ng += 1
        else:
            self.count_ok += 1

        return True
