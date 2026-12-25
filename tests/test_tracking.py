"""Unit tests for the parts that decide the count. They need neither a video nor a YOLO model."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from defect_analyzer import DefectAnalyzer
from line_counter import LineCounter
from tracker import CentroidTracker


def box(x, y, half=10):
    return (x - half, y - half, x + half, y + half)


def test_id_is_kept_while_a_part_moves():
    tracker = CentroidTracker(max_distance=50)
    for x in range(0, 300, 20):
        tracker.update([box(x, 100)])
    assert list(tracker.objects) == [0]


def test_id_survives_a_short_occlusion_and_is_dropped_after_a_long_one():
    tracker = CentroidTracker(max_disappeared=3, max_distance=50)
    tracker.update([box(100, 100)])
    for _ in range(3):
        tracker.update([])
    tracker.update([box(110, 100)])
    assert list(tracker.objects) == [0]
    for _ in range(4):
        tracker.update([])
    assert not tracker.objects


def test_new_part_is_registered_in_the_frame_where_another_one_vanishes():
    tracker = CentroidTracker(max_distance=50)
    tracker.update([box(500, 100)])
    tracker.update([box(20, 100)])
    assert set(tracker.objects) == {0, 1}
    assert tracker.disappeared[0] == 1


def test_lost_part_ages_while_more_new_parts_arrive():
    tracker = CentroidTracker(max_distance=50)
    tracker.update([box(500, 100)])
    tracker.update([box(20, 100), box(120, 100)])
    assert tracker.disappeared[0] == 1


def test_part_takes_its_second_nearest_detection_when_the_nearest_is_taken():
    tracker = CentroidTracker(max_distance=80)
    tracker.update([box(100, 100), box(130, 100)])
    tracker.update([box(140, 100), box(170, 100)])
    assert len(tracker.objects) == 2


def test_crossing_counts_once_despite_jitter():
    counter = LineCounter((150, 0), (150, 300), debounce_frames=3)
    path = [100, 140, 152, 149, 153, 148, 155, 160, 170, 140, 130, 120, 160, 170, 180]
    assert sum(counter.update(7, (x, 100)) for x in path) == 1
    assert counter.count_total == 1


def test_part_first_seen_on_the_line_is_not_counted_when_it_moves_back():
    counter = LineCounter((150, 0), (150, 300), debounce_frames=2)
    for x in (150, 140, 130, 120, 110):
        counter.update(1, (x, 100))
    assert counter.count_total == 0


def test_defect_vote_is_a_majority():
    analyzer = DefectAnalyzer(["crack"])
    for name in ("part", "crack", "crack"):
        analyzer.register_frame_observation(1, name)
    analyzer.register_frame_observation(2, "part")
    assert analyzer.get_final_status(1) == "NG"
    assert analyzer.get_final_status(2) == "OK"
