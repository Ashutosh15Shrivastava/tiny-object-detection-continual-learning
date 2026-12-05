"""AI-TOD adaptation of the YOLO-IOD pipeline (BTPYOLOAITOD project:
a copy of BTPNEWYOLOTEST with switchable improvements and MS COCO support).

Everything specific to running YOLO-IOD on AI-TOD lives in this package:
data preparation, config generation, CPR / pseudo-label scripts,
resumable training, evaluation, the step-by-step pipeline driver and checks.
The YOLO-IOD method itself (yolo_world/*) is used unchanged except for the
memory-safe assigner and the small fixes documented in the working guide.
"""
