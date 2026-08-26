# -*- coding: utf-8 -*-
"""
main.py
========
فایل اصلی اجرای سیستم Belt Tracking.

مراحل کاری در هر فریم:
    ۱. خواندن فریم از ویدیو/دوربین.
    ۲. اجرای مدل YOLO روی فریم برای تشخیص قطعات.
    ۳. تطبیق تشخیص‌های جدید با قطعات قبلی از طریق CentroidTracker
       (با تحمل انسداد موقت).
    ۴. ثبت مشاهده‌ی وضعیت سالم/معیوب هر قطعه در DefectAnalyzer.
    ۵. بررسی عبور هر قطعه از خط شمارش با LineCounter (با debounce ضد لرزش).
    ۶. در لحظه‌ی عبور قطعی، ثبت ردیف در فایل CSV و (اختیاری) ارسال MQTT.
    ۷. رسم اطلاعات روی فریم و نمایش/ذخیره‌ی خروجی.

اجرا:
    python main.py
    python main.py --source path/to/video.mp4
"""

import argparse
import time

import cv2
import numpy as np
from ultralytics import YOLO

import config
from tracker import CentroidTracker
from line_counter import LineCounter
from defect_analyzer import DefectAnalyzer
from data_logger import DataLogger
from mqtt_publisher import MQTTPublisher


def parse_args():
    parser = argparse.ArgumentParser(description="Belt Tracking - سیستم شمارش و ردیابی نوار نقاله")
    parser.add_argument("--source", type=str, default=None, help="مسیر ویدیو یا اندیس دوربین (پیش‌فرض از config.py)")
    parser.add_argument("--no-display", action="store_true", help="غیرفعال کردن پنجره‌ی نمایش زنده")
    return parser.parse_args()


def run_model_inference(model, frame):
    """
    اجرای مدل YOLO روی یک فریم و استخراج لیست تشخیص‌ها به شکل ساده.

    Returns
    -------
    list[dict]
        هر عنصر شامل: bbox=(x1,y1,x2,y2), class_name, confidence
    """
    results = model.predict(
        source=frame,
        conf=config.CONFIDENCE_THRESHOLD,
        iou=config.IOU_THRESHOLD,
        imgsz=config.IMG_SIZE,
        classes=config.CLASSES_FILTER,
        device=config.DEVICE,
        verbose=False,
    )

    detections = []
    if len(results) == 0:
        return detections

    result = results[0]
    names = result.names  # نگاشت اندیس کلاس -> نام کلاس

    if result.boxes is None:
        return detections

    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cls_idx = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        class_name = names.get(cls_idx, str(cls_idx)) if isinstance(names, dict) else str(cls_idx)

        detections.append(
            {
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "class_name": class_name,
                "confidence": conf,
            }
        )

    return detections


def match_detection_to_bbox(detections, target_bbox):
    """
    پیدا کردن نزدیک‌ترین تشخیص خام YOLO به یک باکس مشخص (برای استخراج
    نام کلاس آن قطعه بعد از این که ردیاب مرکز آن را به‌روزرسانی کرده است).
    """
    tx1, ty1, tx2, ty2 = target_bbox
    target_center = np.array([(tx1 + tx2) / 2, (ty1 + ty2) / 2])

    best_match, best_dist = None, float("inf")
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        dist = np.linalg.norm(center - target_center)
        if dist < best_dist:
            best_dist = dist
            best_match = det

    return best_match


def draw_overlay(frame, tracker, line_counter, defect_analyzer, active_ids):
    """رسم باکس‌ها، ID، مسیر حرکت، خط شمارش و آمار روی فریم."""
    # رسم خط شمارش
    cv2.line(frame, config.COUNTING_LINE_POINT_1, config.COUNTING_LINE_POINT_2, (0, 255, 255), 2)

    for object_id in active_ids:
        bbox = tracker.bboxes[object_id]
        centroid = tracker.objects[object_id]
        x1, y1, x2, y2 = bbox

        status = defect_analyzer.get_final_status(object_id)
        color = (0, 0, 255) if status == "NG" else (0, 200, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.circle(frame, centroid, 4, color, -1)
        cv2.putText(
            frame,
            f"ID {object_id} | {status}",
            (x1, max(0, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )

        if config.DRAW_TRACK_TRAILS:
            trail = tracker.trails.get(object_id, [])
            for i in range(1, len(trail)):
                cv2.line(frame, trail[i - 1], trail[i], color, 1)

    # پنل آمار
    stats_text = [
        f"مجموع: {line_counter.count_total}",
        f"سالم (OK): {line_counter.count_ok}",
        f"معیوب (NG): {line_counter.count_ng}",
    ]
    for i, text in enumerate(stats_text):
        cv2.putText(
            frame,
            text,
            (15, 30 + i * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

    return frame


def main():
    args = parse_args()
    video_source = args.source if args.source is not None else config.VIDEO_SOURCE

    # اگر ورودی یک عدد باشد (اندیس دوربین)، آن را به int تبدیل کن.
    if isinstance(video_source, str) and video_source.isdigit():
        video_source = int(video_source)

    print(f"[INFO] بارگذاری مدل از: {config.MODEL_PATH}")
    model = YOLO(config.MODEL_PATH)

    print(f"[INFO] باز کردن منبع ویدیو: {video_source}")
    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"امکان باز کردن منبع ویدیو '{video_source}' وجود ندارد.")

    fps_source = cap.get(cv2.CAP_PROP_FPS) or 25
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_writer = None
    if config.SAVE_OUTPUT_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(
            config.OUTPUT_VIDEO_PATH, fourcc, fps_source, (frame_width, frame_height)
        )

    tracker = CentroidTracker(
        max_disappeared=config.TRACKER_MAX_DISAPPEARED,
        max_distance=config.TRACKER_MAX_DISTANCE,
    )
    line_counter = LineCounter(
        config.COUNTING_LINE_POINT_1,
        config.COUNTING_LINE_POINT_2,
        debounce_frames=config.LINE_DEBOUNCE_FRAMES,
    )
    defect_analyzer = DefectAnalyzer(
        defect_class_names=config.DEFECT_CLASS_NAMES,
        use_heuristic=config.USE_HEURISTIC_DEFECT_CHECK,
        edge_density_threshold=config.HEURISTIC_EDGE_DENSITY_THRESHOLD,
        min_vote_samples=config.DEFECT_VOTE_MIN_SAMPLES,
    )
    data_logger = DataLogger(config.CSV_LOG_PATH)

    mqtt_client = None
    if config.ENABLE_MQTT:
        mqtt_client = MQTTPublisher(
            config.MQTT_BROKER_HOST,
            config.MQTT_BROKER_PORT,
            config.MQTT_TOPIC_COUNT,
            config.MQTT_CLIENT_ID,
        )

    object_class_names = {}  # object_id -> آخرین نام کلاس مشاهده‌شده (برای لاگ نهایی)

    frame_idx = 0
    start_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if config.PROCESS_EVERY_N_FRAME and frame_idx % config.PROCESS_EVERY_N_FRAME != 0:
                continue

            detections = run_model_inference(model, frame)
            rects = [d["bbox"] for d in detections]

            active_objects = tracker.update(rects)

            for object_id, centroid in list(active_objects.items()):
                # ثبت زمان ورود در اولین باری که این ID دیده می‌شود.
                data_logger.mark_entry(object_id)

                bbox = tracker.bboxes[object_id]
                matched_det = match_detection_to_bbox(detections, bbox)
                class_name = matched_det["class_name"] if matched_det else None
                object_class_names[object_id] = class_name or object_class_names.get(object_id)

                # استخراج تصویر برش‌خورده‌ی قطعه برای تحلیل هیوریستیک (در صورت فعال بودن)
                crop = None
                if config.USE_HEURISTIC_DEFECT_CHECK:
                    x1, y1, x2, y2 = bbox
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(frame_width, x2), min(frame_height, y2)
                    if x2 > x1 and y2 > y1:
                        crop = frame[y1:y2, x1:x2]

                defect_analyzer.register_frame_observation(object_id, class_name, crop)

                final_status = defect_analyzer.get_final_status(object_id)
                crossed = line_counter.update(object_id, centroid, final_status)

                if crossed:
                    data_logger.log_crossing(
                        object_id, object_class_names.get(object_id), final_status
                    )
                    if mqtt_client:
                        mqtt_client.publish_count(
                            line_counter.count_total,
                            line_counter.count_ok,
                            line_counter.count_ng,
                            event_status=final_status,
                            object_id=object_id,
                        )
                    print(
                        f"[COUNT] قطعه #{object_id} عبور کرد | وضعیت: {final_status} "
                        f"| مجموع: {line_counter.count_total}"
                    )

            frame = draw_overlay(frame, tracker, line_counter, defect_analyzer, list(active_objects.keys()))

            if video_writer is not None:
                video_writer.write(frame)

            if config.SHOW_LIVE_WINDOW and not args.no_display:
                cv2.imshow("Belt Tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[INFO] خروج توسط کاربر (کلید q).")
                    break

    finally:
        elapsed = time.time() - start_time
        cap.release()
        if video_writer is not None:
            video_writer.release()
        cv2.destroyAllWindows()
        if mqtt_client:
            mqtt_client.close()

        data_logger.write_summary(
            config.SUMMARY_LOG_PATH,
            line_counter.count_total,
            line_counter.count_ok,
            line_counter.count_ng,
            elapsed,
        )

        print("\n" + "=" * 40)
        print("پایان پردازش")
        print(f"مجموع قطعات: {line_counter.count_total}")
        print(f"سالم: {line_counter.count_ok} | معیوب: {line_counter.count_ng}")
        print(f"لاگ CSV: {config.CSV_LOG_PATH}")
        print(f"خلاصه: {config.SUMMARY_LOG_PATH}")
        print("=" * 40)


if __name__ == "__main__":
    main()
