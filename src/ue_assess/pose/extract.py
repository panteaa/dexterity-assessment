"""Run the hand detectors over one camera's color frames and store the result.

This is the slow step of the analysis (tens of milliseconds per frame), so its
output is cached on disk and everything after it works from the cache.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ue_assess.io.recording import Camera, RecordingError
from ue_assess.pose.hand_models import N_KEYPOINTS, load_hand_model

# Room for the patient's two hands plus two belonging to someone else at the table.
MAX_HANDS = 4


@dataclass
class Detections2D:
    """Hand detections of every analyzed frame of one camera.

    For each model name, ``keypoints[name]`` is (frames, MAX_HANDS, 21, 2) in pixels,
    NaN where a slot is empty. Slots carry no identity: the hand in slot 0 of one
    frame need not be the hand in slot 0 of the next.
    """

    time: np.ndarray  # (frames,) seconds on the recording timeline
    frame: np.ndarray  # (frames,) index of the color frame that was analyzed
    keypoints: dict[str, np.ndarray]
    scores: dict[str, np.ndarray]  # (frames, MAX_HANDS, 21)
    handedness: dict[str, np.ndarray]  # (frames, MAX_HANDS)
    unreadable: np.ndarray  # (frames,) True where the image file could not be read
    # (frames, MAX_HANDS) True where a model located the hand in a box suggested by
    # another model rather than found by its own detector.
    seeded: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def models(self) -> tuple[str, ...]:
        return tuple(self.keypoints)

    def save(self, path: Path) -> None:
        arrays = {"time": self.time, "frame": self.frame, "unreadable": self.unreadable, "models": np.array(self.models)}
        for name in self.models:
            arrays[f"{name}_keypoints"] = self.keypoints[name]
            arrays[f"{name}_scores"] = self.scores[name]
            arrays[f"{name}_handedness"] = self.handedness[name]
            if name in self.seeded:
                arrays[f"{name}_seeded"] = self.seeded[name]
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Detections2D":
        with np.load(path) as z:
            models = [str(m) for m in z["models"]]
            return cls(
                time=z["time"],
                frame=z["frame"],
                keypoints={m: z[f"{m}_keypoints"] for m in models},
                scores={m: z[f"{m}_scores"] for m in models},
                handedness={m: z[f"{m}_handedness"] for m in models},
                unreadable=z["unreadable"],
                seeded={m: z[f"{m}_seeded"] for m in models if f"{m}_seeded" in z},
            )


def extract_hands(
    camera: Camera,
    models_folder: Path,
    model_names: tuple[str, ...],
    stride: int = 1,
    progress: Callable[[float], None] | None = None,
) -> Detections2D:
    """Detect hands in every ``stride``-th color frame of ``camera``."""
    frames = np.arange(0, camera.n_color, max(1, stride))
    n = len(frames)
    models = [load_hand_model(name, models_folder, MAX_HANDS) for name in model_names]
    keypoints = {m.name: np.full((n, MAX_HANDS, N_KEYPOINTS, 2), np.nan, dtype=np.float32) for m in models}
    scores = {m.name: np.zeros((n, MAX_HANDS, N_KEYPOINTS), dtype=np.float32) for m in models}
    handedness = {m.name: np.zeros((n, MAX_HANDS), dtype=np.float32) for m in models}
    seeded = {m.name: np.zeros((n, MAX_HANDS), dtype=bool) for m in models}
    unreadable = np.zeros(n, dtype=bool)

    try:
        for k, i in enumerate(frames):
            try:
                image = camera.read_color(int(i))
            except RecordingError:
                # A damaged frame leaves a gap; it does not end the analysis.
                unreadable[k] = True
                continue
            t = float(camera.color_time[i])
            # Models run in the order given. Each receives the boxes where earlier
            # models found hands and may look there as well.
            seeds: list[np.ndarray] = []
            for model in models:
                hands = model.detect(image, t, seeds)[:MAX_HANDS]
                for slot, hand in enumerate(hands):
                    keypoints[model.name][k, slot] = hand.keypoints
                    scores[model.name][k, slot] = hand.scores
                    handedness[model.name][k, slot] = hand.handedness
                    seeded[model.name][k, slot] = hand.seeded
                seeds.extend(hand.box() for hand in hands if not hand.seeded)
            if progress and (k % 50 == 0 or k == n - 1):
                progress((k + 1) / n)
    finally:
        for model in models:
            model.close()

    return Detections2D(camera.color_time[frames], frames, keypoints, scores, handedness, unreadable, seeded)
