"""The recording reader, against synthetic recordings whose frames and times are known."""

import csv
import shutil
from datetime import datetime

import cv2
import numpy as np
import pytest

import synthetic
from synthetic import FRONT, NO_QUIRKS, OPEN, SIDE, WORK_CENTER, Hand, Quirks, sway, write_recording
from ue_assess.io.recording import Gap, RecordingError, is_recording, open_recording, started_from_folder_name

# The reader never looks at what the images show, so most recordings here are
# written at a quarter of the real image size, which keeps them quick.
SMALL = {"frames": 30, "scale": 0.25}
PERIOD_S = 1.0 / 60.0
# Time stamps are epoch milliseconds, which leaves a double a quarter of a
# microsecond of resolution once they are turned into seconds.
CLOCK_TOLERANCE_S = 1e-6


def rewrite_table(folder, serial, columns=None, cut_from_last_row=0):
    """Rewrite a camera's timestamps.csv with only some columns, or with its last row cut short."""
    path = folder / serial / "timestamps.csv"
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    keep = [rows[0].index(c) for c in columns or rows[0]]
    rows = [[row[i] for i in keep] for row in rows]
    rows[-1] = rows[-1][: len(rows[-1]) - cut_from_last_row]
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)


def test_repeated_rows_collapse_to_distinct_frames(tmp_path):
    truth = write_recording(tmp_path / "rec", **SMALL)
    recording = open_recording(truth.folder)
    assert list(recording.cameras) == [FRONT, SIDE]
    for serial, expected in truth.cameras.items():
        camera = recording.cameras[serial]
        # The table really does hold repeats: more rows than either stream has frames.
        assert expected.rows > len(expected.color_time)
        assert camera.n_color == len(expected.color_time)
        assert camera.n_depth == len(expected.depth_time)
        assert camera.color_file.tolist() == expected.color_file.tolist()
        assert camera.depth_file.tolist() == expected.depth_file.tolist()
        assert camera.color_time == pytest.approx(expected.color_time, abs=CLOCK_TOLERANCE_S)
        assert camera.depth_time == pytest.approx(expected.depth_time, abs=CLOCK_TOLERANCE_S)
        assert camera.issues == []
    assert recording.issues == []


def test_each_listed_frame_is_read_from_its_own_file(tmp_path):
    # A hand that moves several pixels per frame, so that no two depth images are alike.
    hand = Hand("right", sway(WORK_CENTER, (0.10, 0.09, 0.02), 1.0))
    truth = write_recording(tmp_path / "rec", (hand,), **SMALL)
    recording = open_recording(truth.folder)
    for serial, expected in truth.cameras.items():
        camera = recording.cameras[serial]
        for i, frame in enumerate(expected.color_frame):
            image = camera.read_color(i)
            assert image.shape == (expected.color.height, expected.color.width, 3)
            assert np.all(image == synthetic.color_level(frame))
        images = [camera.read_depth(j) for j in range(camera.n_depth)]
        for image, frame in zip(images, expected.depth_frame):
            assert np.array_equal(image, truth.depth_image(serial, frame))
        assert all(not np.array_equal(a, b) for a, b in zip(images, images[1:]))


def test_a_color_image_cut_off_part_way_is_refused_though_part_of_it_decodes(tmp_path):
    truth = write_recording(tmp_path / "rec", frames=6, scale=0.25, quirks=NO_QUIRKS)
    camera = open_recording(truth.folder).cameras[FRONT]
    whole = camera.color_path(2).read_bytes()
    for cut in (2, len(whole) // 3):
        camera.color_path(2).write_bytes(whole[:-cut])
        # OpenCV still returns a picture, gray below the cut.
        assert cv2.imread(str(camera.color_path(2)), cv2.IMREAD_COLOR) is not None
        with pytest.raises(RecordingError, match="cannot read"):
            camera.read_color(2)
    # A file padded with zeros after its end is whole.
    camera.color_path(2).write_bytes(whole + b"\x00" * 64)
    assert np.all(camera.read_color(2) == synthetic.color_level(2))
    camera.color_path(2).unlink()
    with pytest.raises(RecordingError, match="cannot read"):
        camera.read_color(2)


def test_a_color_image_without_its_end_is_refused_whatever_the_decoder_makes_of_it(tmp_path, monkeypatch):
    truth = write_recording(tmp_path / "rec", frames=6, scale=0.25, quirks=NO_QUIRKS)
    camera = open_recording(truth.folder).cameras[FRONT]
    whole = camera.color_path(2).read_bytes()
    # A decoder that makes a picture of any part of a file, as cv2.imread does.
    picture = np.zeros((camera.calibration.color.height, camera.calibration.color.width, 3), np.uint8)
    monkeypatch.setattr(cv2, "imdecode", lambda data, flags: picture)
    camera.color_path(2).write_bytes(whole[:-2])
    with pytest.raises(RecordingError, match="cannot read"):
        camera.read_color(2)
    camera.color_path(2).write_bytes(whole + b"\x00" * 64)
    assert camera.read_color(2) is picture


def test_color_and_depth_are_paired_by_time(tmp_path):
    truth = write_recording(tmp_path / "rec", **SMALL)
    recording = open_recording(truth.folder)
    lead = Quirks().depth_lead_frames * PERIOD_S
    for serial, expected in truth.cameras.items():
        camera = recording.cameras[serial]
        for i, frame in enumerate(expected.color_frame):
            j, gap = camera.depth_index_at(camera.color_time[i])
            # The nearest depth frame is the one exposed just before this color frame.
            assert expected.depth_frame[j] == frame
            assert gap == pytest.approx(-lead, abs=CLOCK_TOLERANCE_S)
        # Times outside the recording get the first or the last frame, and say how far off it is.
        assert camera.depth_index_at(-1.0) == (0, pytest.approx(camera.depth_time[0] + 1.0))
        assert camera.depth_index_at(99.0) == (camera.n_depth - 1, pytest.approx(camera.depth_time[-1] - 99.0))


def test_pairing_steps_over_a_dropped_depth_frame(tmp_path):
    truth = write_recording(tmp_path / "rec", **SMALL, quirks=Quirks(dropped=((FRONT, "depth", 12),)))
    camera = open_recording(truth.folder).cameras[FRONT]
    expected = truth.cameras[FRONT]
    i = expected.color_frame.tolist().index(12)
    j, gap = camera.depth_index_at(camera.color_time[i])
    # Its own depth frame is gone. The next one is nearer in time than the previous one.
    assert expected.depth_frame[j] == 13
    assert gap == pytest.approx((1.0 - Quirks().depth_lead_frames) * PERIOD_S, abs=CLOCK_TOLERANCE_S)


def test_cameras_that_start_at_different_moments_share_one_timeline(tmp_path):
    truth = write_recording(tmp_path / "rec", **SMALL)
    recording = open_recording(truth.folder)
    front, side = recording.cameras[FRONT], recording.cameras[SIDE]
    late = Quirks().start_s[SIDE]
    assert side.color_time[0] - front.color_time[0] == pytest.approx(late, abs=CLOCK_TOLERANCE_S)
    # Zero is the earliest frame of any stream: the front camera's first depth frame.
    assert front.depth_time[0] == 0.0
    assert recording.clock_shared
    lead = Quirks().depth_lead_frames * PERIOD_S
    # Both stop together, 30 frame periods after the front camera started.
    last = lead + 29 * PERIOD_S
    assert recording.duration == pytest.approx(29 * PERIOD_S, abs=CLOCK_TOLERANCE_S)
    assert recording.overlap == pytest.approx((lead + late, last), abs=CLOCK_TOLERANCE_S)
    assert front.fps == pytest.approx(60.0, rel=1e-4)


def test_a_dropped_frame_leaves_a_gap_between_the_frames_on_either_side(tmp_path):
    truth = write_recording(tmp_path / "rec", **SMALL, quirks=Quirks(dropped=((SIDE, "color", 5), (SIDE, "depth", 9), (SIDE, "depth", 10))))
    recording = open_recording(truth.folder)
    side = recording.cameras[SIDE]
    color, depth = truth.cameras[SIDE].color_time, truth.cameras[SIDE].depth_time
    # Told by when it was lost (pipeline.image_problems), not among the remarks on the files.
    assert side.issues == [] and recording.cameras[FRONT].gaps == []
    assert side.gaps == [Gap("color", pytest.approx(color[4], abs=CLOCK_TOLERANCE_S), pytest.approx(color[5], abs=CLOCK_TOLERANCE_S), 1),
                         Gap("depth", pytest.approx(depth[8], abs=CLOCK_TOLERANCE_S), pytest.approx(depth[9], abs=CLOCK_TOLERANCE_S), 2)]
    assert side.n_color == len(color) == side.n_depth + 1 and side.n_depth == len(depth)
    assert side.color_time == pytest.approx(color, abs=CLOCK_TOLERANCE_S)
    steps = np.diff(side.color_time) / PERIOD_S
    assert sorted(np.round(steps).tolist())[-2:] == [1, 2]


def test_a_missing_image_file_is_reported_and_the_frame_left_out(tmp_path):
    truth = write_recording(tmp_path / "rec", **SMALL, quirks=Quirks(missing_files=((FRONT, "depth", 7),)))
    camera = open_recording(truth.folder).cameras[FRONT]
    expected = truth.cameras[FRONT]
    assert "1 depth image listed in timestamps.csv is missing" in camera.issues
    assert 7 not in expected.depth_frame
    assert camera.depth_file.tolist() == expected.depth_file.tolist()
    assert camera.depth_time == pytest.approx(expected.depth_time, abs=CLOCK_TOLERANCE_S)
    # Every frame still listed can be read.
    assert all(camera.read_depth(j) is not None for j in range(camera.n_depth))
    assert camera.n_color == len(expected.color_time)


def test_a_missing_image_file_is_not_also_called_a_dropped_frame(tmp_path):
    truth = write_recording(tmp_path / "rec", **SMALL, quirks=Quirks(missing_files=((FRONT, "depth", 7),)))
    camera = open_recording(truth.folder).cameras[FRONT]
    assert camera.issues == ["1 depth image listed in timestamps.csv is missing"] and camera.gaps == []


def test_cameras_without_a_shared_clock_each_start_at_zero_and_it_is_reported(tmp_path):
    folder = tmp_path / "recording_20261124_123457"
    truth = write_recording(folder, **SMALL, quirks=Quirks(shared_clock=False))
    recording = open_recording(folder)
    assert not recording.clock_shared
    assert len(recording.issues) == 1 and "did not share a clock (timestamp domain: hardware_clock)" in recording.issues[0]
    for serial, expected in truth.cameras.items():
        camera = recording.cameras[serial]
        assert min(camera.color_time[0], camera.depth_time[0]) == 0.0
        assert camera.color_time == pytest.approx(expected.color_time, abs=CLOCK_TOLERANCE_S)
        assert camera.depth_time == pytest.approx(expected.depth_time, abs=CLOCK_TOLERANCE_S)


def test_one_camera_on_its_own_clock_is_not_an_issue(tmp_path):
    truth = write_recording(tmp_path / "rec", **SMALL, quirks=Quirks(shared_clock=False))
    shutil.rmtree(truth.folder / SIDE)
    recording = open_recording(truth.folder)
    assert list(recording.cameras) == [FRONT]
    assert recording.issues == []


def test_a_camera_whose_time_stamps_lag_is_shifted_by_that_much(tmp_path):
    plain = write_recording(tmp_path / "plain", **SMALL)
    lagging = write_recording(tmp_path / "lagging", **SMALL, quirks=Quirks(timestamp_lag_s={SIDE: 0.025}))
    recording = open_recording(lagging.folder)
    assert recording.cameras[FRONT].color_time == pytest.approx(plain.cameras[FRONT].color_time, abs=CLOCK_TOLERANCE_S)
    assert recording.cameras[SIDE].color_time == pytest.approx(plain.cameras[SIDE].color_time + 0.025, abs=CLOCK_TOLERANCE_S)
    assert lagging.time_offset_s(SIDE) == pytest.approx(-0.025)


def test_depth_sampled_at_color_pixels_lands_on_the_right_pixels(tmp_path):
    # A hand at rest and depth exposed with color, so that the two streams show the same scene.
    hand = Hand("right", sway(WORK_CENTER, (0.0, 0.0, 0.0), 1.0), **OPEN)
    truth = write_recording(tmp_path / "rec", (hand,), frames=2, quirks=NO_QUIRKS)
    recording = open_recording(truth.folder)
    joints = hand.joints(0.0)
    for serial, camera in recording.cameras.items():
        sensor = truth.cameras[serial].color
        j, gap = camera.depth_index_at(camera.color_time[0])
        assert gap == 0.0
        depth = camera.read_depth(j)

        def seen(u, v):
            return camera.calibration.depth_at_color_pixels(depth, np.stack([u, v], axis=-1).astype(float))

        def table_at(u, v):
            with np.errstate(divide="ignore"):
                return -sensor.t[2] / (sensor.rays(u, v) @ sensor.R.T)[..., 2]

        # The table: a color pixel must show the depth at which its own ray meets it.
        v, u = np.mgrid[0:sensor.height:4, 0:sensor.width:4]
        table = table_at(u, v)
        pixels = sensor.project(joints)
        radius_px = sensor.fx * hand.radius_m / sensor.from_world(joints)[:, 2]
        low, high = pixels.min(axis=0) - 2 * radius_px.max(), pixels.max(axis=0) + 2 * radius_px.max()
        beside_hand = (u < low[0]) | (u > high[0]) | (v < low[1]) | (v > high[1])
        near = beside_hand & (table > 0) & (table < 1.0)
        found = seen(u[near], v[near])
        assert np.isfinite(found).all()
        # The reading is that of the depth pixel nearest the color pixel's ray, which
        # on the slanted table lies a little nearer or farther than the ray's own point.
        error_mm = (found - table[near]) * 1000.0
        assert abs(np.median(error_mm)) < 1.5
        assert np.abs(error_mm).max() < 6.0

        # The hand: at each joint's pixel the depth is that of the joint's ball, and
        # the ball's outline is centered on the joint. Ignoring the 15 mm between the
        # two sensors would put the ball 13 pixels to the side.
        centers = sensor.from_world(joints)
        surface = centers[:, 2] * (1.0 - hand.radius_m / np.linalg.norm(centers, axis=1))
        assert seen(pixels[:, 0], pixels[:, 1]) == pytest.approx(surface, abs=0.0015)
        for (pu, pv), r in zip(pixels, radius_px):
            reach = int(np.ceil(r + 1.5))
            v, u = np.mgrid[round(pv) - reach:round(pv) + reach + 1, round(pu) - reach:round(pu) + reach + 1]
            ball = (np.hypot(u - pu, v - pv) < r + 1.5) & (seen(u, v) < table_at(u, v) - 0.03)
            assert np.hypot(u[ball].mean() - pu, v[ball].mean() - pv) < 1.2


@pytest.mark.parametrize("name, started", [
    ("recording_20261124_123457", datetime(2026, 11, 24, 12, 34, 57)),
    ("P1-20261124-123457-left", datetime(2026, 11, 24, 12, 34, 57)),
    # Digits that look like a stamp but are no date.
    ("recording_20261324_123457", None),
    ("recording_2", None),
])
def test_the_start_is_read_from_the_folder_name_where_the_recorder_wrote_it(name, started):
    assert started_from_folder_name(name) == started


def test_a_hidden_folder_is_never_taken_for_a_camera(tmp_path):
    # As in the scan of the data folders: what macOS, Windows or a user hid is not a camera.
    truth = write_recording(tmp_path / "rec", **SMALL)
    (truth.folder / SIDE).rename(truth.folder / f".{SIDE}")
    assert list(open_recording(truth.folder).cameras) == [FRONT]
    (truth.folder / FRONT).rename(truth.folder / f"_{FRONT}")
    assert not is_recording(truth.folder)
    with pytest.raises(RecordingError):
        open_recording(truth.folder)


def test_only_folders_with_camera_folders_are_recordings(tmp_path):
    truth = write_recording(tmp_path / "rec", **SMALL)
    assert is_recording(truth.folder)
    assert not is_recording(truth.folder / FRONT)
    assert not is_recording(tmp_path)
    assert not is_recording(tmp_path / "nowhere")
    with pytest.raises(RecordingError):
        open_recording(tmp_path / "nowhere")
    with pytest.raises(RecordingError):
        open_recording(tmp_path)


def test_a_camera_without_usable_frames_is_an_error_not_an_empty_recording(tmp_path):
    truth = write_recording(tmp_path / "no_rows", **SMALL)
    (truth.folder / FRONT / "timestamps.csv").write_text("idx,ts_ms,color_ts_ms,depth_ts_ms,color_fn,depth_fn,ts_domain\r\n")
    with pytest.raises(RecordingError):
        open_recording(truth.folder)

    truth = write_recording(tmp_path / "no_images", **SMALL)
    for image in (truth.folder / FRONT).glob("color_*.jpg"):
        image.unlink()
    with pytest.raises(RecordingError):
        open_recording(truth.folder)

    truth = write_recording(tmp_path / "bad_calibration", **SMALL)
    (truth.folder / FRONT / "calibration.json").write_text("{")
    with pytest.raises(RecordingError):
        open_recording(truth.folder)


def test_a_table_with_one_time_stamp_per_row_is_read(tmp_path):
    # Older recorder versions logged only a row number and one time stamp. Without
    # repeats in the recording, every row is then a new color and a new depth frame.
    truth = write_recording(tmp_path / "rec", **SMALL, quirks=Quirks(repeated_rows=0.0))
    for serial in (FRONT, SIDE):
        rewrite_table(truth.folder, serial, columns=["idx", "ts_ms"])
    recording = open_recording(truth.folder)
    for serial, expected in truth.cameras.items():
        camera = recording.cameras[serial]
        assert camera.issues == []
        assert camera.n_color == camera.n_depth == expected.rows
        # The one time stamp was that of the depth frame.
        assert np.diff(camera.color_time) == pytest.approx(PERIOD_S, abs=CLOCK_TOLERANCE_S)
    # Nothing says which clock the stamps came from, so it is not taken to be shared.
    assert not recording.clock_shared


def test_a_table_without_depth_frame_counters_reports_no_dropped_frames(tmp_path):
    truth = write_recording(tmp_path / "rec", **SMALL, quirks=Quirks(dropped=((FRONT, "depth", 9),)))
    rewrite_table(truth.folder, FRONT, columns=["idx", "ts_ms", "color_ts_ms", "depth_ts_ms", "color_fn", "ts_domain"])
    camera = open_recording(truth.folder).cameras[FRONT]
    assert camera.issues == [] and camera.gaps == []


def test_a_table_cut_off_in_its_last_row_is_read_without_that_row(tmp_path):
    truth = write_recording(tmp_path / "rec", **SMALL, quirks=Quirks(repeated_rows=0.0))
    rewrite_table(truth.folder, FRONT, cut_from_last_row=3)
    recording = open_recording(truth.folder)
    camera, expected = recording.cameras[FRONT], truth.cameras[FRONT]
    # Without repeats every row is a new color and a new depth frame, so exactly one of each is lost.
    assert camera.n_color == camera.n_depth == expected.rows - 1
    assert camera.color_time == pytest.approx(expected.color_time[:-1], abs=CLOCK_TOLERANCE_S)
    assert camera.issues == ["the last row of timestamps.csv is incomplete and was ignored"]
    assert recording.cameras[SIDE].issues == []
