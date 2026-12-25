# -*- coding: utf-8 -*-
"""
tracker.py
==========
پیاده‌سازی یک ردیاب ساده و سریع مبتنی بر «مرکز جرم» (Centroid Tracker).

ایده اصلی:
    در هر فریم، مرکز باکس‌های تشخیص‌داده‌شده‌ی جدید با مرکز قطعاتی که از
    فریم‌های قبل در حال ردیابی هستند مقایسه می‌شود. نزدیک‌ترین جفت‌ها به
    هم متصل (Match) می‌شوند و شناسه (ID) قبلی حفظ می‌شود.

مدیریت انسداد موقت (Occlusion):
    اگر یک قطعه در یک یا چند فریم متوالی تشخیص داده نشود (مثلاً به دلیل
    عبور از زیر بازوی رباتیک یا همپوشانی با قطعه دیگر)، بلافاصله حذف
    نمی‌شود؛ بلکه شمارنده‌ی `disappeared` آن افزایش می‌یابد. تا زمانی که
    این شمارنده از TRACKER_MAX_DISAPPEARED کمتر باشد، شناسه‌ی قطعه حفظ
    می‌شود و در صورت بازگشت مجدد تشخیص، همان ID قبلی به آن نسبت داده
    می‌شود. این موضوع دقیقاً همان چیزی است که از شمارش تکراری اشتباه
    (Double Counting) در اثر پرش لحظه‌ای تشخیص جلوگیری می‌کند.
"""

from collections import OrderedDict
import numpy as np


class CentroidTracker:
    def __init__(self, max_disappeared=25, max_distance=90):
        """
        Parameters
        ----------
        max_disappeared : int
            حداکثر تعداد فریم‌های متوالی که یک قطعه می‌تواند دیده نشود
            قبل از اینکه ردیابی آن به طور کامل لغو شود.
        max_distance : int
            حداکثر فاصله‌ی پیکسلی مجاز بین مرکز دو تشخیص برای این که
            به عنوان یک قطعه‌ی واحد در نظر گرفته شوند.
        """
        self.next_object_id = 0
        self.objects = OrderedDict()   # object_id -> centroid (x, y)
        self.bboxes = OrderedDict()    # object_id -> (x1, y1, x2, y2)
        self.disappeared = OrderedDict()  # object_id -> تعداد فریم‌های ناپدید بودن
        self.trails = OrderedDict()    # object_id -> لیست مرکزهای اخیر (برای رسم مسیر)

        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    # ------------------------------------------------------------------ #
    def register(self, centroid, bbox):
        """ثبت یک قطعه‌ی جدید با شناسه‌ی یکتا."""
        object_id = self.next_object_id
        self.objects[object_id] = centroid
        self.bboxes[object_id] = bbox
        self.disappeared[object_id] = 0
        self.trails[object_id] = [centroid]
        self.next_object_id += 1
        return object_id

    # ------------------------------------------------------------------ #
    def deregister(self, object_id):
        """حذف کامل یک قطعه از حافظه‌ی ردیاب (چون واقعاً از صحنه خارج شده)."""
        del self.objects[object_id]
        del self.bboxes[object_id]
        del self.disappeared[object_id]
        del self.trails[object_id]

    # ------------------------------------------------------------------ #
    @staticmethod
    def _bbox_to_centroid(bbox):
        x1, y1, x2, y2 = bbox
        return int((x1 + x2) / 2.0), int((y1 + y2) / 2.0)

    # ------------------------------------------------------------------ #
    def update(self, rects):
        """
        به‌روزرسانی وضعیت ردیاب با لیست باکس‌های تشخیص‌داده‌شده در فریم جاری.

        Parameters
        ----------
        rects : list[tuple(x1, y1, x2, y2)]
            لیست باکس‌های تشخیص YOLO در فریم فعلی.

        Returns
        -------
        OrderedDict
            نگاشت object_id -> centroid برای قطعاتی که در حال حاضر فعال هستند.
        """
        # حالت ۱: هیچ تشخیصی در این فریم نداریم -> همه‌ی قطعات موجود
        # یک فریم بیشتر «ناپدید» تلقی می‌شوند.
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for i, bbox in enumerate(rects):
            input_centroids[i] = self._bbox_to_centroid(bbox)

        # حالت ۲: هنوز هیچ قطعه‌ای ردیابی نمی‌شود -> همه را به عنوان جدید ثبت کن.
        if len(self.objects) == 0:
            for i in range(len(input_centroids)):
                self.register(self._bbox_to_centroid(rects[i]), rects[i])
        else:
            object_ids = list(self.objects.keys())
            object_centroids = np.array(list(self.objects.values()))

            # ماتریس فاصله‌ی اقلیدسی بین همه‌ی قطعات قبلی و تشخیص‌های جدید
            D = np.linalg.norm(
                object_centroids[:, np.newaxis] - input_centroids[np.newaxis, :],
                axis=2,
            )

            # همه‌ی جفت‌ها از نزدیک‌ترین به دورترین بررسی می‌شوند؛ اگر نزدیک‌ترین
            # تشخیص یک قطعه قبلاً گرفته شده باشد، نوبت به تشخیص بعدی آن می‌رسد.
            used_rows, used_cols = set(), set()
            for flat in np.argsort(D, axis=None):
                row, col = (int(v) for v in np.unravel_index(flat, D.shape))
                if D[row, col] > self.max_distance:
                    break
                if row in used_rows or col in used_cols:
                    continue

                object_id = object_ids[row]
                centroid = self._bbox_to_centroid(rects[col])
                self.objects[object_id] = centroid
                self.bboxes[object_id] = rects[col]
                self.disappeared[object_id] = 0

                self.trails[object_id].append(centroid)
                if len(self.trails[object_id]) > 60:
                    self.trails[object_id].pop(0)

                used_rows.add(row)
                used_cols.add(col)

            # قطعاتی که در این فریم دیده نشدند (احتمال انسداد موقت)
            for row in set(range(D.shape[0])) - used_rows:
                object_id = object_ids[row]
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)

            # تشخیص‌هایی که به هیچ قطعه‌ای وصل نشدند -> قطعات تازه‌وارد.
            # هر دو حالت ممکن است در یک فریم رخ دهند.
            for col in sorted(set(range(D.shape[1])) - used_cols):
                self.register(self._bbox_to_centroid(rects[col]), rects[col])

        return self.objects
