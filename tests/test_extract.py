"""Running the hand detectors over a camera's frames, with stand-in detectors; no model files are needed."""

import numpy as np
import pytest

from synthetic import FRONT, NO_QUIRKS, write_recording
from ue_assess.io.recording import open_recording
from ue_assess.pose import extract
from ue_assess.pose.extract import MAX_HANDS, Detections2D, extract_hands
from ue_assess.pose.hand_models import N_KEYPOINTS, HandDetection


def hand_at(x: float, *, seeded: bool = False, handedness: float = 0.0) -> HandDetection:
    keypoints = np.column_stack([np.linspace(x, x + 40.0, N_KEYPOINTS), np.linspace(50.0, 90.0, N_KEYPOINTS)]).astype(np.float32)
    return HandDetection(keypoints, np.full(N_KEYPOINTS, 0.9, np.float32), handedness=handedness, seeded=seeded)


class StandIn:
    """A detector that reports given hands and notes the seeds it was shown."""

    def __init__(self, name, hands, fail_at=None):
        self.name, self.hands, self.fail_at = name, hands, fail_at
        self.seeds, self.closed = [], False

    def detect(self, image, time_s, seeds):
        if self.fail_at is not None and time_s >= self.fail_at:
            raise RuntimeError("the detector broke down")
        self.seeds.append([seed.tolist() for seed in seeds])
        return self.hands

    def close(self):
        self.closed = True


@pytest.fixture
def camera(tmp_path):
    truth = write_recording(tmp_path / "recording", frames=40, scale=0.25, quirks=NO_QUIRKS)
    camera = open_recording(truth.folder).cameras[FRONT]
    camera.color_path(2).unlink()  # lost after the recording was read
    return camera


def use(monkeypatch, *models):
    by_name = {model.name: model for model in models}
    monkeypatch.setattr(extract, "load_hand_model", lambda name, folder, max_hands: by_name[name])


def test_every_stride_th_frame_is_analyzed_and_a_lost_one_left_as_a_gap(camera, monkeypatch, tmp_path):
    first = StandIn("first", [hand_at(10.0, handedness=0.8), hand_at(120.0, seeded=True)])
    second = StandIn("second", [hand_at(12.0, seeded=True)])
    use(monkeypatch, first, second)
    det = extract_hands(camera, tmp_path, ("first", "second"), stride=2)

    assert det.frame.tolist() == list(range(0, camera.n_color, 2))
    assert det.time.tolist() == camera.color_time[::2].tolist()
    assert det.unreadable.tolist() == [k == 1 for k in range(len(det.frame))]
    # Nothing is reported for the lost frame, and no frame is shifted into its place.
    assert np.isnan(det.keypoints["first"][1]).all() and np.isfinite(det.keypoints["first"][0, :2]).all()
    assert det.seeded["first"][0].tolist() == [False, True] + [False] * (MAX_HANDS - 2)
    assert det.seeded["second"][0].tolist() == [True] + [False] * (MAX_HANDS - 1)
    assert det.handedness["first"][0, 0] == pytest.approx(0.8)
    # The second model is shown only the hands the first found itself, never ones it was shown.
    readable = len(det.frame) - 1
    assert second.seeds == [[hand_at(10.0).box().tolist()]] * readable
    assert first.seeds == [[]] * readable
    assert first.closed and second.closed


def test_the_detectors_are_closed_even_when_one_fails(camera, monkeypatch, tmp_path):
    first = StandIn("first", [hand_at(10.0)])
    second = StandIn("second", [], fail_at=0.1)
    use(monkeypatch, first, second)
    with pytest.raises(RuntimeError, match="broke down"):
        extract_hands(camera, tmp_path, ("first", "second"))
    assert first.closed and second.closed


def test_detections_come_back_from_disk_as_they_were_saved(camera, monkeypatch, tmp_path):
    use(monkeypatch, StandIn("first", [hand_at(10.0), hand_at(120.0, seeded=True)]))
    det = extract_hands(camera, tmp_path, ("first",), stride=3)
    det.save(tmp_path / "hands.npz")
    back = Detections2D.load(tmp_path / "hands.npz")
    assert back.models == ("first",)
    for name in ("time", "frame", "unreadable"):
        assert getattr(back, name).tolist() == getattr(det, name).tolist()
    for name in ("keypoints", "scores", "handedness", "seeded"):
        assert np.array_equal(getattr(back, name)["first"], getattr(det, name)["first"], equal_nan=True)
