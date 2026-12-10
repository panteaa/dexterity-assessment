"""Hand keypoint detectors.

Two unrelated detectors are wrapped behind one small interface:

* ``mediapipe``: Google's MediaPipe Hand Landmarker (palm detector plus landmark
  regressor). Fast, tracks a hand from frame to frame, and reports which hand it
  thinks it is.
* ``rtmpose``: OpenMMLab's RTMDet hand detector followed by RTMPose-m trained on
  five hand datasets. Slower, treats every frame independently, and reports a
  confidence for each keypoint.

Running both and comparing them is deliberate. Neither model was trained on the
hands of the children this app is meant for, so neither can be trusted blindly; where
two independently built models put a joint in the same place the estimate is far
more likely to be right, and where they disagree the app can say so.

Both use the same 21-keypoint layout:

    0 wrist
    1-4   thumb   (CMC, MCP, IP, tip)
    5-8   index   (MCP, PIP, DIP, tip)
    9-12  middle
    13-16 ring
    17-20 little
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ue_assess.pose.download import file_name

N_KEYPOINTS = 21
WRIST = 0
THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, LITTLE_TIP = 4, 8, 12, 16, 20
FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, LITTLE_TIP)
KNUCKLES = (5, 9, 13, 17)
# Wrist and knuckles: the rigid part of the hand, least affected by finger motion.
PALM = (WRIST, *KNUCKLES)
BONES = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


@dataclass
class HandDetection:
    """One hand found in one image."""

    keypoints: np.ndarray  # (21, 2) pixel coordinates
    scores: np.ndarray  # (21,) per-keypoint confidence, 0..1
    # +1 = right hand, -1 = left hand, scaled by the model's confidence; 0 = no opinion.
    handedness: float = 0.0
    # True when the hand was not found by this model's own detector but located in a
    # box suggested by the other model. Such keypoints are a second opinion on where
    # the joints are, not a second opinion on whether a hand is there.
    seeded: bool = False

    def box(self, margin: float = 0.15) -> np.ndarray:
        """Bounding box (x0, y0, x1, y1) around the keypoints, enlarged by ``margin``."""
        low, high = self.keypoints.min(axis=0), self.keypoints.max(axis=0)
        pad = margin * (high - low)
        return np.concatenate([low - pad, high + pad])


class MediaPipeHands:
    """MediaPipe Hand Landmarker in video mode."""

    name = "mediapipe"

    def __init__(self, models_folder: Path, max_hands: int):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(models_folder / file_name("mediapipe", "landmarks"))),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            # Lower than the library default of 0.5. A hand wrapped around a peg or
            # held in an unusual posture scores low; later stages weigh detections by
            # agreement between models and cameras, so it is better to let weak
            # candidates through here than to lose the hand.
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ms = -1

    def detect(self, image_bgr: np.ndarray, time_s: float, seeds: list[np.ndarray] | None = None) -> list[HandDetection]:
        """Find hands. ``seeds`` is ignored: this model tracks hands by itself."""
        height, width = image_bgr.shape[:2]
        # Video mode insists on strictly increasing integer milliseconds.
        stamp = max(int(round(time_s * 1000.0)), self._last_ms + 1)
        self._last_ms = stamp
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        result = self._landmarker.detect_for_video(image, stamp)

        hands = []
        for landmarks, sides in zip(result.hand_landmarks, result.handedness):
            keypoints = np.array([[p.x * width, p.y * height] for p in landmarks], dtype=np.float32)
            side = sides[0]
            # The landmarker gives one score for the whole hand, not one per joint.
            scores = np.full(N_KEYPOINTS, 1.0, dtype=np.float32)
            sign = 1.0 if side.category_name == "Right" else -1.0
            hands.append(HandDetection(keypoints, scores, handedness=sign * float(side.score)))
        return hands

    def close(self) -> None:
        self._landmarker.close()


class RTMPoseHands:
    """RTMDet hand detector + RTMPose hand keypoints, through ONNX Runtime."""

    name = "rtmpose"

    def __init__(self, models_folder: Path, max_hands: int):
        import onnxruntime
        from rtmlib import RTMDet, RTMPose

        # config.py also sets ORT_DISABLE_TELEMETRY; the Windows build may report
        # through the system's event tracing instead, which this call turns off.
        onnxruntime.disable_telemetry_events()
        self._detector = RTMDet(str(models_folder / file_name("rtmpose", "detector")), model_input_size=(320, 320),
                                backend="onnxruntime", device="cpu")
        self._pose = RTMPose(str(models_folder / file_name("rtmpose", "keypoints")), model_input_size=(256, 256),
                             backend="onnxruntime", device="cpu")
        self._max_hands = max_hands

    def detect(self, image_bgr: np.ndarray, time_s: float, seeds: list[np.ndarray] | None = None) -> list[HandDetection]:
        """Find hands with the model's own detector and in the ``seeds`` boxes.

        The small box detector is the weak part of this model: on our recordings it
        missed the hand in a third to two thirds of the frames in which both cameras
        saw it, while the keypoint network did well whenever it was given a box.
        Boxes around hands the other model found are therefore tried too, unless
        the detector already has a box there.
        """
        boxes = [np.asarray(b, dtype=float)[:4] for b in self._detector(image_bgr)]
        seeded = [False] * len(boxes)
        for seed in seeds or []:
            if all(_overlap(seed, box) < 0.3 for box in boxes):
                boxes.append(np.asarray(seed, dtype=float))
                seeded.append(True)
        # RTMPose treats an empty box list as "use the whole image", which would
        # invent a hand out of the tabletop. No box means no hand.
        if not boxes:
            return []
        boxes, seeded = boxes[: self._max_hands], seeded[: self._max_hands]
        keypoints, scores = self._pose(image_bgr, bboxes=boxes)
        return [
            HandDetection(k.astype(np.float32), np.clip(s, 0.0, 1.0).astype(np.float32), seeded=was_seeded)
            for k, s, was_seeded in zip(keypoints, scores, seeded)
        ]

    def close(self) -> None:
        pass


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two boxes given as (x0, y0, x1, y1)."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return float(shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared))


def load_hand_model(name: str, models_folder: Path, max_hands: int):
    """The named detector, set to report at most ``max_hands`` hands per image (``extract.MAX_HANDS``)."""
    if name == "mediapipe":
        return MediaPipeHands(models_folder, max_hands)
    if name == "rtmpose":
        return RTMPoseHands(models_folder, max_hands)
    raise ValueError(f"unknown hand model '{name}'")
