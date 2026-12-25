<p align="center"><img src="docs/banner.svg" width="100%" alt="Belt Tracking: every part on the conveyor, counted once"></p>

# Belt Tracking

[![tests](https://github.com/mmd607/belt_tracking/actions/workflows/tests.yml/badge.svg)](https://github.com/mmd607/belt_tracking/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![YOLO](https://img.shields.io/badge/detector-Ultralytics%20YOLO-111F68)

[Results](#what-was-measured) · [How it works](#how-it-works) · [Run it](#run-it) · [Limits](#limits) · [فارسی](README.fa.md)

Counts parts on a conveyor belt from video and separates good from defective ones. A YOLO model finds the parts; this
project keeps one identity per part, counts it once when it crosses a line, and decides good or defective by a vote over
all frames.

![demo](docs/demo.gif)

*Synthetic belt with simulated detections. The orange arm hides the parts, and they keep their number.*

## What was measured

`demo_synthetic.py` moves parts along a drawn belt, so the true count is known. Boxes jitter, some detections are missing,
a covered zone hides every part, and one class label in ten is wrong. 20 runs per row, about 1,130 parts:

| detections missing | counted / true, first version | counted / true, now | runs with the exact count |
|---|---|---|---|
| 10% | 1092 / 1137 | **1137 / 1137** | 2 → **20** of 20 |
| 30% | 1061 / 1130 | **1130 / 1130** | 1 → **20** of 20 |
| 50% | 949 / 1124 | **1122 / 1124** | 0 → **18** of 20 |

The first version lost parts: a new part was ignored if another one disappeared in the same frame, a hidden part did not
age while new ones arrived, and a part first seen exactly on the line was counted even when it moved back. Each case now
has a test.

**The detector itself has not been measured here.** No trained weights or factory footage are in this repository.

## How it works

| file | what it does |
|---|---|
| `tracker.py` | matches detections to known parts by distance, nearest pairs first; keeps hidden parts for 25 frames |
| `line_counter.py` | counts a crossing after 4 frames on the new side, once per part |
| `defect_analyzer.py` | majority vote over the class labels, or a simple edge-density rule |
| `data_logger.py`, `mqtt_publisher.py` | CSV log, summary, optional MQTT messages |
| `overlay.py`, `main.py` | drawing and the video loop |
| `training/` | dataset split, YOLO training, a helper to place the counting line |

## Run it

```bash
pip install -r requirements.txt pytest
pytest -q                                  # no video or model needed
python demo_synthetic.py --video demo.mp4  # the table above, first row, and a video
python main.py --source belt.mp4           # your video; set MODEL_PATH and the line in config.py first
```

For a first try without your own weights, set `MODEL_PATH = "yolov8n.pt"` and `CLASSES_FILTER = None`. That model does not
know industrial parts. Training on your own images is described in [the Persian guide](README.fa.md), step by step.

## Limits

- Parts that touch, or that move further than `TRACKER_MAX_DISTANCE` (90 px) between frames, can swap identities.
- The edge-density rule is a placeholder. Real inspection needs labelled defects.
- Ultralytics YOLO is licensed under AGPL-3.0. Check this before commercial use.
