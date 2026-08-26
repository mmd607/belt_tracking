# -*- coding: utf-8 -*-
"""
defect_analyzer.py
===================
تحلیل و تفکیک قطعات سالم (OK) از قطعات معیوب (NG) در طول مسیر عبور از
نوار نقاله.

دو روش پشتیبانی می‌شود:

    ۱) روش اصلی و توصیه‌شده: اگر مدل YOLO شما مستقیماً کلاس‌های معیوب را
       تشخیص می‌دهد (مثلاً کلاس‌هایی مثل "scratch"، "crack"، "damaged")،
       همان برچسب کلاس مبنای تصمیم قرار می‌گیرد.

    ۲) روش پشتیبان (Heuristic Fallback): اگر مدل شما فقط "قطعه" را
       تشخیص می‌دهد و اطلاعاتی درباره‌ی سالم/معیوب بودن ندارد، یک تحلیل
       ساده‌ی تصویری بر پایه‌ی چگالی لبه (Edge Density) با OpenCV انجام
       می‌شود. این روش باید متناسب با نوع محصول واقعی شما تنظیم و
       جایگزین با منطق دقیق‌تر (مثلاً مقایسه با تصویر مرجع، تحلیل رنگ یا
       یک مدل طبقه‌بندی جداگانه) شود.

رأی‌گیری چند فریمی (Majority Voting):
    از آنجا که یک قطعه معمولاً در چندین فریم متوالی دیده می‌شود، به جای
    تکیه بر تشخیص یک فریم (که ممکن است به دلیل زاویه دید یا نور خطا
    داشته باشد)، وضعیت هر فریم برای یک ID جمع‌آوری شده و در نهایت با
    رأی اکثریت، وضعیت نهایی قطعه مشخص می‌شود.
"""

import cv2


class DefectAnalyzer:
    def __init__(
        self,
        defect_class_names=None,
        use_heuristic=False,
        edge_density_threshold=0.18,
        min_vote_samples=3,
    ):
        self.defect_class_names = set(
            name.lower() for name in (defect_class_names or [])
        )
        self.use_heuristic = use_heuristic
        self.edge_density_threshold = edge_density_threshold
        self.min_vote_samples = min_vote_samples

        # object_id -> لیست وضعیت‌های ثبت‌شده در فریم‌های مختلف
        self.votes = {}

    # ------------------------------------------------------------------ #
    def classify_from_class_name(self, class_name):
        """تصمیم‌گیری بر اساس نام کلاس خروجی مدل YOLO."""
        if class_name is not None and class_name.lower() in self.defect_class_names:
            return "NG"
        return "OK"

    # ------------------------------------------------------------------ #
    def classify_heuristic(self, crop_bgr):
        """
        تحلیل ساده‌ی تصویری پشتیبان بر پایه‌ی چگالی لبه‌ها.

        نکته مهم: این فقط یک نمونه‌ی پایه است. برای دقت واقعی صنعتی باید
        بر اساس نوع محصول (مثلاً مقایسه‌ی هیستوگرام رنگ با نمونه‌ی سالم،
        تشخیص ترک با فیلترهای مخصوص، یا یک مدل طبقه‌بندی مجزا) سفارشی شود.
        """
        if crop_bgr is None or crop_bgr.size == 0:
            return "OK"

        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float((edges > 0).sum()) / float(edges.size)

        return "NG" if edge_density > self.edge_density_threshold else "OK"

    # ------------------------------------------------------------------ #
    def register_frame_observation(self, object_id, class_name=None, crop_bgr=None):
        """
        ثبت یک مشاهده‌ی جدید برای یک قطعه در فریم جاری. باید در هر فریمی
        که قطعه دیده می‌شود فراخوانی شود.
        """
        if self.use_heuristic:
            status = self.classify_heuristic(crop_bgr)
        else:
            status = self.classify_from_class_name(class_name)

        self.votes.setdefault(object_id, []).append(status)

    # ------------------------------------------------------------------ #
    def get_final_status(self, object_id):
        """
        محاسبه‌ی وضعیت نهایی یک قطعه بر اساس رأی اکثریت مشاهدات جمع‌آوری
        شده در طول عبور آن از نوار نقاله.
        """
        observations = self.votes.get(object_id, [])
        if not observations:
            return "OK"

        ng_count = observations.count("NG")
        ok_count = observations.count("OK")

        # اگر تعداد نمونه‌ها خیلی کم است، محافظه‌کارانه به عنوان OK
        # در نظر گرفته می‌شود تا از هشدار کاذب جلوگیری شود؛ این آستانه
        # را می‌توانید بسته به حساسیت خط تولید خود تغییر دهید.
        if len(observations) < self.min_vote_samples:
            return "NG" if ng_count > ok_count else "OK"

        return "NG" if ng_count >= ok_count else "OK"

    # ------------------------------------------------------------------ #
    def cleanup(self, object_id):
        """پاک‌سازی حافظه‌ی رأی‌گیری بعد از خروج قطعی قطعه از صحنه."""
        self.votes.pop(object_id, None)
