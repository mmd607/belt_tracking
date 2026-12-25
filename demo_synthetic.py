"""Check the count without a camera or a YOLO model.

Parts slide along a drawn belt at known positions. Detections are the true boxes with jitter, random misses and a
covered zone, so the correct count is known. This tests tracking and counting only, not a detector.

    python demo_synthetic.py                      # 20 runs, prints counted against true
    python demo_synthetic.py --video demo.mp4     # also writes one annotated video
"""

import argparse
import random

import cv2
import numpy as np

import config
from defect_analyzer import DefectAnalyzer
from line_counter import LineCounter
from tracker import CentroidTracker

WIDTH, HEIGHT, LINE_X, SPEED = 800, 300, 520, 6
COVER = (300, 360)  # a robot arm hides parts here


def simulate(seed, frames=1500, miss=0.10, tracker_cls=CentroidTracker, counter_cls=LineCounter, draw=None):
    rng = random.Random(seed)
    tracker = tracker_cls(config.TRACKER_MAX_DISAPPEARED, config.TRACKER_MAX_DISTANCE)
    counter = counter_cls((LINE_X, 0), (LINE_X, HEIGHT), config.LINE_DEBOUNCE_FRAMES)
    votes = DefectAnalyzer(["crack"])
    parts, true_count, true_bad, next_gap = [], 0, 0, 0
    for frame_id in range(frames):
        if next_gap <= 0 and frame_id < frames - 150:  # the last parts have time to leave
            parts.append({"x": -30.0, "y": rng.choice((110, 190)), "bad": rng.random() < 0.25})
            next_gap = rng.randint(14, 34)
        next_gap -= 1
        for part in parts:
            before = part["x"]
            part["x"] += SPEED
            if before < LINE_X <= part["x"]:
                true_count += 1
                true_bad += part["bad"]
        parts = [p for p in parts if p["x"] < WIDTH + 40]
        detections = []
        for part in parts:
            hidden = COVER[0] < part["x"] < COVER[1]
            if hidden or not 20 < part["x"] < WIDTH - 20 or rng.random() < miss:
                continue
            x, y = part["x"] + rng.gauss(0, 2), part["y"] + rng.gauss(0, 2)
            wrong = rng.random() < 0.10  # the class label of one frame is wrong one time in ten
            detections.append(((int(x - 24), int(y - 24), int(x + 24), int(y + 24)), part["bad"] != wrong))
        tracker.update([box for box, _ in detections])
        label = {box: "crack" if bad else "part" for box, bad in detections}
        for object_id, centroid in list(tracker.objects.items()):
            if tracker.disappeared[object_id]:
                continue
            votes.register_frame_observation(object_id, label[tracker.bboxes[object_id]])
            counter.update(object_id, centroid, votes.get_final_status(object_id))
        if draw:
            draw(parts, tracker, counter, votes)
    return true_count, counter.count_total, true_bad, counter.count_ng


def video_drawer(path):
    from overlay import draw_overlay

    config.COUNTING_LINE_POINT_1, config.COUNTING_LINE_POINT_2 = (LINE_X, 60), (LINE_X, 240)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (WIDTH, HEIGHT))

    def draw(parts, tracker, counter, votes):
        frame = np.full((HEIGHT, WIDTH, 3), (72, 66, 60), np.uint8)
        cv2.rectangle(frame, (0, 66), (WIDTH, 234), (96, 90, 84), -1)
        for part in parts:
            x, y = int(part["x"]), part["y"]
            cv2.circle(frame, (x, y), 22, (190, 196, 200), -1, cv2.LINE_AA)
            cv2.circle(frame, (x, y), 9, (96, 90, 84), -1, cv2.LINE_AA)
            if part["bad"]:
                cv2.polylines(frame, [np.array([(x - 18, y - 8), (x - 11, y - 2), (x - 14, y + 4), (x - 8, y + 12)])],
                              False, (40, 40, 60), 3, cv2.LINE_AA)
        cv2.rectangle(frame, (COVER[0], 40), (COVER[1], 260), (52, 120, 210), -1)
        visible = [i for i in tracker.objects if tracker.disappeared[i] == 0]
        writer.write(draw_overlay(frame, tracker, counter, votes, visible))

    return draw, writer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--video", help="write one annotated run to this mp4")
    args = parser.parse_args()
    rows = [simulate(seed) for seed in range(args.runs)]
    true, counted, bad, found_bad = (sum(column) for column in zip(*rows))
    exact = sum(row[0] == row[1] for row in rows)
    print(f"parts: {true} true, {counted} counted; runs with the exact count: {exact}/{len(rows)}")
    print(f"defective: {bad} true, {found_bad} reported")
    if args.video:
        draw, writer = video_drawer(args.video)
        simulate(3, frames=450, draw=draw)
        writer.release()


if __name__ == "__main__":
    main()
