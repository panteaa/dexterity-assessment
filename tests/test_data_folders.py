"""Finding patients and recordings in data folders laid out in different ways."""

from datetime import datetime, timedelta

import pytest

from synthetic import FRONT, NO_QUIRKS, SIDE, Quirks, write_recording
from ue_assess.io.data_folders import _TASK_PATTERNS, MAX_DEPTH, TASKS, scan_data_folders, task_from_name
from ue_assess.tasks import MODULES

FPS = 60.0
FRAMES = 4
FIRST_START = datetime(2026, 11, 24, 12, 35, 4)
# Cameras that each stamp frames with their own clock, which says nothing about the time of day.
OWN_CLOCKS = Quirks(repeated_rows=0.0, depth_lead_frames=0.0, start_s={}, shared_clock=False)


def record(folder, minutes_later=0.0, quirks=NO_QUIRKS):
    """Write a tiny recording that started ``minutes_later`` after FIRST_START; return that start."""
    started = FIRST_START + timedelta(minutes=minutes_later)
    # The scan reads folder listings and time stamp tables only, so the images can be very small.
    write_recording(folder, frames=FRAMES, fps=FPS, scale=0.125, quirks=quirks, epoch_ms=started.timestamp() * 1000.0)
    return started


def only_patient(patients):
    assert len(patients) == 1
    return patients[0]


def test_the_documented_layout_is_found(tmp_path):
    started = record(tmp_path / "data" / "P7" / "9HPT" / "recording_20261124_123457")
    patient = only_patient(scan_data_folders([tmp_path / "data"]))
    assert patient.id == "P7"
    assert patient.folders == [tmp_path / "data" / "P7"]
    (entry,) = patient.recordings
    assert entry.patient == "P7"
    assert entry.name == "recording_20261124_123457"
    assert entry.folder == tmp_path / "data" / "P7" / "9HPT" / "recording_20261124_123457"
    assert entry.cameras == (FRONT, SIDE)
    assert entry.task_hint == "9HPT"
    assert entry.path_hint == "9HPT"
    assert entry.started_at == started
    assert entry.duration_s == pytest.approx((FRAMES - 1) / FPS, abs=1e-3)
    assert entry.to_dict()["started_at"] == started.isoformat()


def test_recordings_directly_in_the_data_folder_belong_to_a_patient_named_after_it(tmp_path):
    record(tmp_path / "clinic_room_2" / "recording_a")
    record(tmp_path / "clinic_room_2" / "FDT_recording_b", minutes_later=1)
    patient = only_patient(scan_data_folders([tmp_path / "clinic_room_2"]))
    assert patient.id == "clinic_room_2"
    assert [r.name for r in patient.recordings] == ["recording_a", "FDT_recording_b"]
    assert [r.path_hint for r in patient.recordings] == ["", ""]
    # With no folder in between, the recording's own name is all there is to go by.
    assert [r.task_hint for r in patient.recordings] == [None, "FDT"]


def test_recordings_are_found_down_to_the_depth_limit_and_no_deeper(tmp_path):
    patient_folder = tmp_path / "data" / "P1"
    record(patient_folder / "direct")
    below = patient_folder
    for level in range(1, MAX_DEPTH + 1):
        below = below / f"level{level}"
        record(below / f"at_depth_{level + 1}", minutes_later=level)
    patient = only_patient(scan_data_folders([tmp_path / "data"]))
    # A recording directly in the patient folder is at depth 1; the limit counts the recording's own level.
    assert [r.name for r in patient.recordings] == ["direct"] + [f"at_depth_{d}" for d in range(2, MAX_DEPTH + 1)]
    assert patient.recordings[-1].path_hint == "/".join(f"level{n}" for n in range(1, MAX_DEPTH))


def test_patients_are_listed_in_natural_order(tmp_path):
    for name in ("P10", "P2", "p3", "P1", "P11", "Anna", "12", "3"):
        record(tmp_path / "data" / name / "BBT" / "rec")
    assert [p.id for p in scan_data_folders([tmp_path / "data"])] == ["3", "12", "Anna", "P1", "P2", "p3", "P10", "P11"]


def test_recordings_of_a_patient_are_listed_oldest_first(tmp_path):
    patient_folder = tmp_path / "data" / "P1"
    # Folder names that sort the opposite way from the times of recording.
    record(patient_folder / "BBT" / "c_first", minutes_later=0)
    record(patient_folder / "9HPT" / "b_second", minutes_later=5)
    record(patient_folder / "FDT" / "a_third", minutes_later=9)
    # Neither the time stamps nor the folder name of this one say when it was made.
    record(patient_folder / "FDT" / "undated", quirks=OWN_CLOCKS)
    patient = only_patient(scan_data_folders([tmp_path / "data"]))
    assert [r.name for r in patient.recordings] == ["c_first", "b_second", "a_third", "undated"]
    assert patient.recordings[-1].started_at is None


def test_a_recording_without_wall_clock_times_is_dated_by_its_folder_name(tmp_path):
    record(tmp_path / "data" / "P1" / "recording_20261124_123457", quirks=OWN_CLOCKS)
    (entry,) = only_patient(scan_data_folders([tmp_path / "data"])).recordings
    assert entry.started_at == datetime(2026, 11, 24, 12, 34, 57)


def cut_last_row(csv_path):
    """Cut a table's last row inside its time stamp, as a recorder stopped in mid-write leaves it."""
    lines = csv_path.read_text().splitlines()
    idx, stamp = lines[-1].split(",")[:2]
    csv_path.write_text("\r\n".join(lines[:-1] + [f"{idx},{stamp[:7]}"]))


def test_a_table_cut_off_in_its_last_row_ends_the_recording_at_the_row_before(tmp_path):
    folder = tmp_path / "data" / "P1" / "rec"
    record(folder)
    cut_last_row(folder / FRONT / "timestamps.csv")
    (entry,) = only_patient(scan_data_folders([tmp_path / "data"])).recordings
    # The other camera's table is whole and runs to the end.
    assert entry.duration_s == pytest.approx((FRAMES - 1) / FPS, abs=1e-3)
    cut_last_row(folder / SIDE / "timestamps.csv")
    (entry,) = only_patient(scan_data_folders([tmp_path / "data"])).recordings
    assert entry.duration_s == pytest.approx((FRAMES - 2) / FPS, abs=1e-3)


def test_the_duration_of_a_recording_without_a_shared_clock_is_still_its_length(tmp_path):
    record(tmp_path / "data" / "P1" / "rec", quirks=OWN_CLOCKS)
    (entry,) = only_patient(scan_data_folders([tmp_path / "data"])).recordings
    assert entry.duration_s == pytest.approx((FRAMES - 1) / FPS, abs=1e-3)


UNCLEAR = "the name says nothing clear"


def test_every_registered_test_and_no_other_can_be_named_by_a_folder():
    # The scanner keeps its own list, so that listing recordings does not load the analysis.
    assert TASKS == tuple(MODULES) == tuple(_TASK_PATTERNS)


@pytest.mark.parametrize("name, task", [
    ("9HPT", "9HPT"), ("9-HPT", "9HPT"), ("9 hpt right", "9HPT"), ("NHPT", "9HPT"), ("9HP", "9HPT"),
    ("Nine Hole Peg", "9HPT"), ("Nine-Hole Peg Test", "9HPT"), ("nine_hole_peg_test", "9HPT"), ("9 Hole Peg Test", "9HPT"), ("9 pegs", "9HPT"),
    ("BBT", "BBT"), ("bbt_left", "BBT"), ("Box & Blocks", "BBT"), ("Box and Blocks", "BBT"), ("box_and_block", "BBT"),
    ("Box and Block Test", "BBT"), ("BoxBlocks", "BBT"), ("Box n Blocks", "BBT"), ("BnB", "BBT"), ("BB", "BBT"), ("Blocks", "BBT"),
    ("FDT", "FDT"), ("fdt_right", "FDT"), ("Functional Dexterity", "FDT"), ("Functional Dexterity Test", "FDT"), ("functional_dexterity_test", "FDT"),
    ("recording_20261124_123254", None), ("visit 2", None), ("2026-11-24", None), ("session1", None), ("right hand", None),
    ("DEMO_01", None), ("P10", None), ("", None), ("pegboard", None), ("9HPT and BBT", None),
    ("B&B", "BBT"),
    ("left trial", None),
    ("Left T2", None),
    ("9HPT left test", "9HPT"),
    ("BBT_left_trial1", "BBT"),
    ("9HP left", "9HPT"),
    ("Webb trial", None),
])
def test_the_test_is_guessed_from_a_folder_name(name, task):
    assert task_from_name(name) == task, UNCLEAR if task is None else f"'{name}' names the {task}"


def test_the_folder_nearest_the_recording_gives_the_hint(tmp_path):
    patient_folder = tmp_path / "data" / "P1"
    record(patient_folder / "BBT" / "visit 2" / "rec")
    record(patient_folder / "BBT" / "9HPT retest" / "rec", minutes_later=1)
    record(patient_folder / "Functional Dexterity" / "BBT_by_mistake", minutes_later=2)
    record(patient_folder / "visit 3" / "rec", minutes_later=3)
    hints = {r.path_hint + "/" + r.name: r.task_hint for r in only_patient(scan_data_folders([tmp_path / "data"])).recordings}
    assert hints == {
        "BBT/visit 2/rec": "BBT",
        "BBT/9HPT retest/rec": "9HPT",
        # The folders above a recording outrank the recording's own name.
        "Functional Dexterity/BBT_by_mistake": "FDT",
        "visit 3/rec": None,
    }


def test_ids_stay_the_same_and_tell_same_named_recordings_apart(tmp_path):
    patient_folder = tmp_path / "data" / "P1"
    record(patient_folder / "9HPT" / "recording_20261124_123457")
    record(patient_folder / "BBT" / "recording_20261124_123457", minutes_later=1)
    first = only_patient(scan_data_folders([tmp_path / "data"])).recordings
    second = only_patient(scan_data_folders([tmp_path / "data"])).recordings
    assert [r.id for r in first] == [r.id for r in second]
    assert first[0].id != first[1].id
    assert all(r.id.startswith("recording_20261124_123457-") for r in first)


def test_hidden_folders_and_macos_companion_files_are_ignored(tmp_path):
    data = tmp_path / "data"
    recording = data / "P1" / "9HPT" / "rec"
    record(recording)
    before = [r.to_dict() for r in only_patient(scan_data_folders([data])).recordings]

    # What an exFAT drive that has been used on a Mac holds next to every file and folder.
    for companion in (data / "._P1", data / "P1" / "._9HPT", recording.parent / "._rec", recording / f"._{FRONT}",
                      recording / FRONT / "._timestamps.csv", recording / FRONT / "._calibration.json", data / ".DS_Store"):
        companion.write_bytes(b"\x00\x05\x16\x07")
    record(data / ".Trashes" / "501" / "deleted_recording")
    record(data / ".hidden_patient" / "BBT" / "rec")
    record(data / "P1" / ".old" / "rec")
    record(data / "$RECYCLE.BIN" / "S-1-5" / "rec")

    assert [r.to_dict() for r in only_patient(scan_data_folders([data])).recordings] == before


def test_a_patient_under_two_data_folders_is_one_patient(tmp_path):
    record(tmp_path / "drive_a" / "P1" / "9HPT" / "morning", minutes_later=0)
    record(tmp_path / "drive_b" / "P1" / "9HPT" / "afternoon", minutes_later=200)
    record(tmp_path / "drive_a" / "P1" / "BBT" / "noon", minutes_later=100)
    record(tmp_path / "drive_b" / "P2" / "BBT" / "rec")
    patients = scan_data_folders([tmp_path / "drive_a", tmp_path / "missing_drive", tmp_path / "drive_b"])
    assert [p.id for p in patients] == ["P1", "P2"]
    assert patients[0].folders == [tmp_path / "drive_a" / "P1", tmp_path / "drive_b" / "P1"]
    assert [r.name for r in patients[0].recordings] == ["morning", "noon", "afternoon"]
    assert len({r.id for r in patients[0].recordings}) == 3
    # Naming the same data folder twice does not list its recordings twice.
    again = scan_data_folders([tmp_path / "drive_a", tmp_path / "drive_a"])
    assert [r.name for r in only_patient(again).recordings] == ["morning", "noon"]


def test_recordings_at_the_same_path_under_two_data_folders_keep_separate_ids(tmp_path):
    record(tmp_path / "visit_1" / "P1" / "9HPT" / "right_1", minutes_later=0)
    record(tmp_path / "visit_2" / "P1" / "9HPT" / "right_1", minutes_later=60 * 24 * 30)
    recordings = only_patient(scan_data_folders([tmp_path / "visit_1", tmp_path / "visit_2"])).recordings
    assert len(recordings) == 2
    assert recordings[0].id != recordings[1].id


def test_a_folder_that_holds_no_recordings_is_still_a_patient(tmp_path):
    (tmp_path / "data" / "P1" / "9HPT").mkdir(parents=True)
    (tmp_path / "data" / "notes.txt").write_text("not a patient")
    patient = only_patient(scan_data_folders([tmp_path / "data"]))
    assert patient.id == "P1" and patient.recordings == []
