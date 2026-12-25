# -*- coding: utf-8 -*-
"""رسم باکس‌ها، مسیر حرکت، خط شمارش و آمار روی فریم."""

import cv2

import config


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

    # پنل آمار (انگلیسی، چون cv2.putText حروف فارسی را به شکل ???? رسم می‌کند)
    stats_text = [
        f"Total: {line_counter.count_total}",
        f"OK: {line_counter.count_ok}",
        f"NG: {line_counter.count_ng}",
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
