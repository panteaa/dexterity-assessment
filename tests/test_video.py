"""The preview video: one picture per color frame, whatever happened to the files."""

import gc
import warnings

import cv2
import numpy as np
import pytest

from synthetic import FRONT, NO_QUIRKS, color_level, write_recording
from ue_assess.io import video
from ue_assess.io.recording import open_recording
from ue_assess.io.video import unreadable_frames_issue, write_preview_video
from ue_assess.workspace import read_json

FRAMES = 12


@pytest.fixture
def camera(tmp_path):
    truth = write_recording(tmp_path / "recording", frames=FRAMES, scale=0.25, quirks=NO_QUIRKS)
    # Without repeats or lost frames, color frame i is the camera's i-th frame, whose gray level is color_level(i).
    assert truth.cameras[FRONT].color_frame.tolist() == list(range(FRAMES))
    return open_recording(truth.folder).cameras[FRONT]


def shown_frames(path) -> list[int]:
    """Which color frame each picture of the video shows, told apart by its gray level."""
    capture = cv2.VideoCapture(str(path))
    levels = []
    while (picture := capture.read())[0]:
        levels.append(float(picture[1].mean()))
    capture.release()
    # Neighboring levels differ by 5 or more, far more than encoding changes them.
    candidates = np.array([color_level(i) for i in range(FRAMES)])
    return [int(np.argmin(np.abs(candidates - level))) for level in levels]


def test_the_video_has_one_picture_per_color_frame_and_their_times(tmp_path, camera):
    out = tmp_path / "out" / "video.mp4"
    table = write_preview_video(camera, out)
    assert table == read_json(out.with_suffix(".json"))
    assert table["frames"] == camera.n_color
    assert shown_frames(out) == list(range(FRAMES))
    assert table["times"] == [round(float(t), 4) for t in camera.color_time]
    assert table["stand_ins"] == []


@pytest.mark.parametrize("damage", ["deleted", "emptied", "cut off", "end marker cut off"])
def test_unreadable_frames_keep_their_place_in_the_video(tmp_path, camera, damage):
    # Whatever is drawn over the video is looked up by frame number, so a lost or
    # damaged file must not shift the frames after it: not in the middle, not at the start.
    for lost in (0, 1, 6):
        path = camera.color_path(lost)
        if damage == "deleted":
            path.unlink()
        else:
            # A full disk or a recorder stopped in mid-write leaves files empty or cut short.
            content = path.read_bytes()
            path.write_bytes({"emptied": b"", "cut off": content[: len(content) // 3], "end marker cut off": content[:-2]}[damage])
    # A file padded with zeros after its end is whole.
    camera.color_path(3).write_bytes(camera.color_path(3).read_bytes() + b"\x00" * 64)
    table = write_preview_video(camera, tmp_path / "video.mp4")
    # Frames 0 and 1 show the first readable frame, frame 6 shows frame 5, and every other frame itself.
    assert shown_frames(tmp_path / "video.mp4") == [2, 2, 2, 3, 4, 5, 5, 7, 8, 9, 10, 11]
    assert table["stand_ins"] == [0, 1, 6]


def test_a_camera_none_of_whose_images_can_be_read_gets_no_video_and_a_table_that_says_so(tmp_path, camera):
    out = tmp_path / "out" / "video.mp4"
    write_preview_video(camera, out)
    for i in range(FRAMES):
        content = camera.color_path(i).read_bytes()
        camera.color_path(i).write_bytes(content[: len(content) // 3])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = write_preview_video(camera, out)
        gc.collect()
    assert [w.message for w in caught if issubclass(w.category, ResourceWarning)] == []
    assert table == read_json(out.with_suffix(".json")) and table["stand_ins"] == list(range(FRAMES))
    assert video.no_readable_image(table)
    # The video of an earlier run, made when the images could still be read, is gone with nothing left in its place.
    assert [path.name for path in out.parent.iterdir()] == ["video.json"]
    assert not video.no_readable_image({**table, "stand_ins": list(range(1, FRAMES))})


def test_a_file_without_its_end_gets_a_stand_in_whatever_the_decoder_makes_of_it(tmp_path, camera, monkeypatch):
    content = camera.color_path(4).read_bytes()
    camera.color_path(4).write_bytes(content[:-2])
    # A decoder that makes a picture of any part of a file, as cv2.imread does.
    picture = np.zeros((camera.calibration.color.height, camera.calibration.color.width, 3), np.uint8)
    monkeypatch.setattr(cv2, "imdecode", lambda data, flags: picture)
    table = write_preview_video(camera, tmp_path / "video.mp4")
    assert table["stand_ins"] == [4]
    assert shown_frames(tmp_path / "video.mp4") == [0, 1, 2, 3, 3, 5, 6, 7, 8, 9, 10, 11]


def test_the_stand_ins_are_described_in_plain_words():
    assert unreadable_frames_issue(1, 1520, "") == ("1 of the camera's 1520 color images could not be read; the video repeats a neighboring "
                                                    "image in its place")
    assert unreadable_frames_issue(3, 640, " taken during the timed part") == ("3 of the camera's 640 color images taken during the timed "
                                                                               "part could not be read; the video repeats a neighboring "
                                                                               "image in their place")


def test_encoding_leaves_nothing_open(tmp_path, camera):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        write_preview_video(camera, tmp_path / "video.mp4")
        gc.collect()
    assert [w.message for w in caught if issubclass(w.category, ResourceWarning)] == []


def test_an_encoder_that_stops_is_reported_with_its_own_message(tmp_path, monkeypatch):
    # More small images than the pipe holds, so that some are still on their way when it breaks.
    truth = write_recording(tmp_path / "long", frames=200, scale=0.25, quirks=NO_QUIRKS)
    camera = open_recording(truth.folder).cameras[FRONT]
    stops = tmp_path / "stops.sh"
    stops.write_text("#!/bin/sh\necho 'no encoder here' >&2\nexit 1\n")
    stops.chmod(0o755)
    monkeypatch.setattr(video.imageio_ffmpeg, "get_ffmpeg_exe", lambda: str(stops))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(RuntimeError, match="no encoder here"):
            write_preview_video(camera, tmp_path / "video.mp4")
        gc.collect()
    assert [w.message for w in caught if issubclass(w.category, ResourceWarning)] == []
    assert not (tmp_path / "video.mp4").exists()
