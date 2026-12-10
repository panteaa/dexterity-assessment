"""The web API, exercised against a small library built in a temporary folder."""

import importlib.metadata
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn
from fastapi.testclient import TestClient

from synthetic import FRONT, NO_QUIRKS, SIDE, write_recording
from ue_assess import __main__ as cli
from ue_assess import chat, measures, pipeline, report
from ue_assess.config import (BOUNDS, MAX_FRAME_STRIDE, PROJECT_LIBRARY, PROJECT_ROOT, SETTING_KINDS, Settings, load_settings,
                              settings_path, settings_problems)
from ue_assess.io.data_folders import scan_data_folders
from ue_assess.model import MEASURED, UNAVAILABLE
from ue_assess.pipeline import StepFailed, review_read
from ue_assess.server import jobs
from ue_assess.server.app import SettingsBody, number_attempts
from ue_assess.workspace import STEP_VERSION, STEPS, Workspace, write_json


def _result(entry, task, value, unit="s", status=MEASURED, hand="right"):
    """A result.json with just the fields the list, compare and file routes read."""
    return {
        "recording": {**entry.to_dict()},
        "tested_hand": {"index": 0, "side": hand, "source": "detected"},
        "task": {
            "task": task, "outcome_label": "Time to complete", "selection": {"source": "detected"},
            "outcome": {"value": value, "unit": unit, "status": status, "reasons": [] if status == MEASURED else ["not finished"]},
            "trial": {"status": "completed" if status == MEASURED else "recording ended"}, "counts": {},
        },
        "measures": [{"key": "cycle_time", "label": "Time per peg", "group": "Timing", "headline": True, "definition": "",
                      "value": {"value": value / 9 if value else None, "unit": "s", "status": status, "reasons": []}}],
        "quality": {"overall": status, "items": []},
        "review": {},
    }


def _store(ws, result):
    """Keep a result as the analysis leaves it: result.json, and in task.json and measures.json the entries of the
    review that the reading of the test and the measures read."""
    write_json(ws.path("result.json"), result)
    for step in ("task", "measures"):
        write_json(ws.path(f"{step}.json"), {"review_read": review_read(result["review"], step)})


@pytest.fixture
def client(tmp_path, monkeypatch, request):
    """A server over two patients; P2's two 9HPT recordings are analyzed, P10's is not.

    A test can give other recordings, each with the time it was made (``request.param``).
    """
    data = tmp_path / "data"
    stamps = getattr(request, "param", {"P2/9HPT/recording_20260301_100000": 1.7723e12, "P2/9HPT/recording_20260308_100000": 1.7729e12,
                                        "P10/BBT/recording_20260302_090000": 1.7724e12})
    for path, epoch_ms in stamps.items():
        write_recording(data / path, frames=6, scale=0.25, quirks=NO_QUIRKS, epoch_ms=epoch_ms)
    settings_file = settings_path()
    stored = json.loads(settings_file.read_text())
    stored["data_folders"] = [str(data)]
    settings_file.write_text(json.dumps(stored))

    settings = load_settings()
    p2 = next(p for p in scan_data_folders(settings.data_roots()) if p.id == "P2")
    for entry, seconds in zip(p2.recordings, (30.0, 24.0)):
        ws = Workspace.for_recording(settings.library, entry.patient, entry.id)
        for step in STEPS:
            ws.mark(step, "done", "ok")
        _store(ws, _result(entry, "9HPT", seconds))
        ws.path("skeleton.f32").write_bytes(b"\x00" * 64)
        ws.path("calibration.json").write_text("{}")

    def no_language_model(url, timeout, body=None):
        raise ConnectionRefusedError

    # The tests must not depend on a language model program running on this machine.
    monkeypatch.setattr(report, "_call", no_language_model)
    ran = []
    monkeypatch.setattr(jobs, "process_recording",
                        lambda entry, settings, force_from=None, progress=None, only=None, on_reopen=None: ran.append((entry.id, force_from, only)))
    from ue_assess.server.app import create_app

    client = TestClient(create_app(), base_url="http://127.0.0.1:8000")
    client.ran = ran
    return client


@pytest.fixture
def held(client, monkeypatch):
    """Analyses that last until the test is over, so that it can act while one runs."""
    release = threading.Event()

    def analyze(entry, settings, force_from=None, progress=None, only=None, on_reopen=None):
        client.ran.append((entry.id, force_from, only))
        release.wait(5.0)

    monkeypatch.setattr(jobs, "process_recording", analyze)
    yield
    release.set()


def _workspace(patient, recording):
    return Workspace.for_recording(load_settings().library, patient, recording)


def _entry(patient, recording):
    return next(r for p in scan_data_folders(load_settings().data_roots()) if p.id == patient for r in p.recordings if r.id == recording)


def _when(patient, recording):
    """The date and time by which the server's sentences name a recording, as the note does, never by its folder."""
    return report.recording_times([_entry(patient, recording).to_dict()])[0]


def _wait_for(condition, seconds=3.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return False


def test_patients_are_listed_in_natural_order_with_what_is_left_to_do(client):
    patients = client.get("/api/patients").json()
    assert [p["id"] for p in patients] == ["P2", "P10"]
    assert patients[0]["recordings"] == 2 and patients[0]["waiting"] == 0
    assert patients[1]["waiting"] == 1 and patients[1]["tests"] == {"BBT": 1}


def test_a_patients_recordings_come_oldest_first_with_scores(client):
    rows = client.get("/api/patients/P2").json()["recordings"]
    assert [r["started_at"][:10] for r in rows] == sorted(r["started_at"][:10] for r in rows)
    assert [r["outcome"]["value"] for r in rows] == [30.0, 24.0]
    assert all(r["state"] == "ready" and r["task"] == "9HPT" and r["hand"] == "right" for r in rows)
    # Different days, so each is the first attempt of its day.
    assert [r["attempt"] for r in rows] == [1, 1]


def test_repeats_are_numbered_within_one_test_and_hand_on_one_day():
    def row(task, hand, hint=None, at="2026-02-03T10:00:00"):
        return {"started_at": at, "task": task, "task_hint": hint, "hand": hand}

    rows = [row("9HPT", "right"), row("9HPT", "right"), row("BBT", "right"), row("9HPT", "left"),
            # Not analyzed yet: the test comes from the folder name and the hand is unknown, so it
            # neither takes a right-hand attempt number nor moves one.
            row(None, None, hint="9HPT"),
            row("9HPT", "right"), row("9HPT", "right", at="2026-02-04T10:00:00")]
    number_attempts(rows)
    assert [r["attempt"] for r in rows] == [1, 2, 1, 1, 1, 3, 1]


def test_an_unanalyzed_recording_reports_waiting_steps(client):
    row = client.get("/api/patients/P10").json()["recordings"][0]
    assert row["state"] == "waiting" and row["task"] is None and row["task_hint"] == "BBT"
    detail = client.get(f"/api/recordings/P10/{row['id']}").json()
    assert detail["state"] == "waiting" and set(detail["steps"]) == set(STEPS)
    assert detail["recording"]["id"] == row["id"]


def test_a_step_written_by_older_code_makes_the_recording_outdated(client):
    row = client.get("/api/patients/P2").json()["recordings"][0]
    settings = load_settings()
    ws = Workspace.for_recording(settings.library, "P2", row["id"])
    status = ws.status()
    status["task"]["version"] = STEP_VERSION["task"] - 1
    write_json(ws.status_path, status)
    assert client.get(f"/api/recordings/P2/{row['id']}").json()["state"] == "outdated"


def test_unknown_patient_or_recording_is_not_found(client):
    assert client.get("/api/patients/nobody").status_code == 404
    assert client.get("/api/recordings/P2/nothing").status_code == 404


def test_only_named_result_files_are_served(client):
    rec = client.get("/api/patients/P2").json()["recordings"][0]["id"]
    base = f"/api/recordings/P2/{rec}/file/"
    assert client.get(base + "skeleton.f32").content == b"\x00" * 64
    assert client.get(base + "skeleton.f32", headers={"Range": "bytes=0-7"}).status_code == 206
    # Large files may be reused by the browser after it has checked them; everything else is never kept.
    assert client.get(base + "skeleton.f32").headers["cache-control"] == "no-cache"
    assert client.get("/api/patients").headers["cache-control"] == "no-store"
    # Present in the folder, but not for the browser.
    for name in ("calibration.json", "result.json", "status.json", "review.json"):
        assert client.get(base + name).status_code == 404
    # Allowed name that has not been produced.
    assert client.get(base + "video_123.mp4").status_code == 404
    for sneaky in ("..%2Fstatus.json", "%2E%2E%2F%2E%2E%2Fsettings.json", "skeleton.f32%00.json"):
        assert client.get(base + sneaky).status_code == 404


def test_requests_from_elsewhere_are_refused(client):
    # Another site, another program's page on this computer (another port or scheme), this server under
    # another name than the page's own, and a file or sandboxed page.
    for origin in ("http://example.org", "http://localhost:3000", "http://127.0.0.1:8001", "https://127.0.0.1:8000",
                   "http://localhost:8000", "null"):
        assert client.get("/api/patients", headers={"origin": origin}).status_code == 403, origin
        # A form posted from such a page needs no permission from the browser; it must not start an analysis.
        assert client.post("/api/patients/P10/process", headers={"origin": origin}).status_code == 403, origin
    time.sleep(0.2)
    assert client.ran == []
    # A name that is not this computer (a rebinding attack), and this computer on a port the server is not on.
    for host in ("example.org", "127.0.0.1:3000", "localhost"):
        assert client.get("/api/patients", headers={"host": host}).status_code == 403, host
    # The server's own pages, under each of its names, and programs that are not browsers.
    assert client.get("/api/patients", headers={"origin": "http://127.0.0.1:8000"}).status_code == 200
    assert client.get("/api/patients", headers={"host": "localhost:8000", "origin": "http://localhost:8000"}).status_code == 200
    assert client.get("/api/patients").status_code == 200


def _fetch(site, mode, dest):
    """The headers in which a browser says where a request comes from and what it is for."""
    return {"sec-fetch-site": site, "sec-fetch-mode": mode, "sec-fetch-dest": dest}


def test_no_other_page_may_show_the_app_or_load_its_files(client):
    rec = client.get("/api/patients/P2").json()["recordings"][0]["id"]
    series = f"/api/recordings/P2/{rec}/file/skeleton.f32"
    for path in ("/", "/api/patients", series):
        headers = client.get(path).headers
        assert headers["content-security-policy"] == "frame-ancestors 'none'" and headers["x-frame-options"] == "DENY"
        assert headers["cross-origin-resource-policy"] == "same-origin" and "access-control-allow-origin" not in headers
    # The app inside a frame of another site, its data as a video of another page on this computer, its
    # patient list fetched by another site.
    assert client.get("/", headers=_fetch("cross-site", "navigate", "iframe")).status_code == 403
    assert client.get(series, headers=_fetch("same-site", "no-cors", "video")).status_code == 403
    assert client.get("/api/patients", headers=_fetch("cross-site", "no-cors", "empty")).status_code == 403
    # A link on another page opens the app as a page of its own; a typed address and the app's own requests pass.
    for opened in ("cross-site", "none"):
        assert client.get("/", headers=_fetch(opened, "navigate", "document")).status_code == 200
    assert client.get(series, headers=_fetch("same-origin", "no-cors", "video")).status_code == 200
    # Another page asking for leave to send a body is refused, without CORS headers; no refusal may be framed either.
    refused = client.options("/api/settings", headers={"origin": "http://localhost:3000", "access-control-request-method": "PUT"})
    assert refused.status_code == 403 and "access-control-allow-origin" not in refused.headers
    assert refused.headers["x-frame-options"] == "DENY"


def test_the_server_listens_on_the_loopback_address_only(monkeypatch):
    # The check of where a request comes from stops browsers only; another computer could send any
    # Host header, so the address the server listens on is what keeps it off the network.
    seen = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: seen.update(options))
    assert cli.main(["serve", "--port", "8123"]) == 0
    assert seen["host"] == "127.0.0.1" and seen["port"] == 8123


def test_saving_a_review_stores_it_and_reruns_the_quick_steps(client):
    rec = client.get("/api/patients/P2").json()["recordings"][0]["id"]
    review = {"task": "9HPT", "hand": "left", "trial_start_s": 2.0, "trial_end_s": 20.0, "note": "used the other hand to steady the board",
              "marks": [{"t": 5.5, "label": "dropped a peg"}], "reviewer": "RN"}
    response = client.put(f"/api/recordings/P2/{rec}/review", json=review)
    assert response.status_code == 200
    stored = Workspace.for_recording(load_settings().library, "P2", rec).review()
    assert stored["hand"] == "left" and stored["marks"][0]["label"] == "dropped a peg" and "updated" in stored
    # Penalties that were never entered are not stored as zeros.
    assert stored["penalties"] is None
    # Only the quick steps: saving must never set off the slow ones.
    assert response.json()["analysis_queued"] is True
    assert _wait_for(lambda: (rec, "task", ("task", "measures")) in client.ran)
    # The detail route returns the review as stored now, not as it was at analysis time.
    assert client.get(f"/api/recordings/P2/{rec}").json()["review"]["note"].startswith("used the other hand")


def test_times_saved_on_the_timeline_note_the_camera_whose_clock_it_follows(client):
    rec = client.get("/api/patients/P2").json()["recordings"][0]["id"]
    ws = _workspace("P2", rec)
    # The result on screen follows SIDE's clock.
    _store(ws, {**_result(_entry("P2", rec), "9HPT", 30.0), "calibration": {"reference": SIDE}})
    url = f"/api/recordings/P2/{rec}/review"
    assert client.put(url, json={"trial_start_s": 2.0, "trial_end_s": 20.0}).json()["review"]["timeline_camera"] == SIDE
    # Saved again with the same times, they keep the clock they were set on, whatever the result on screen follows now.
    _store(ws, {**_result(_entry("P2", rec), "9HPT", 30.0), "calibration": {"reference": FRONT}})
    assert client.put(url, json={"trial_start_s": 2.0, "trial_end_s": 20.0, "note": "tired"}).json()["review"]["timeline_camera"] == SIDE
    assert client.put(url, json={"trial_start_s": 2.5, "trial_end_s": 20.0}).json()["review"]["timeline_camera"] == FRONT
    assert "timeline_camera" not in client.put(url, json={"note": "no times"}).json()["review"]


def test_a_result_analyzed_with_another_reference_camera_than_settings_name_is_out_of_date(client):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    ws = _workspace("P2", second)
    write_json(ws.path("calibration.json"), {"reference": FRONT, "world_from_camera": {FRONT: {}, SIDE: {}}, "settings_read": {"reference": FRONT}})
    rows = client.get("/api/patients/P2").json()["recordings"]
    assert [(row["state"], row["older_than_settings"]) for row in rows] == [("ready", False), ("ready", False)]
    stored = json.loads(settings_path().read_text())
    settings_path().write_text(json.dumps({**stored, "reference_camera": SIDE}))
    rows = client.get("/api/patients/P2").json()["recordings"]
    assert [(row["state"], row["older_than_settings"]) for row in rows] == [("ready", False), ("outdated", True)]
    detail = client.get(f"/api/recordings/P2/{second}").json()
    assert detail["state"] == "outdated" and detail["older_than_settings"]
    assert {step: entry["state"] for step, entry in detail["steps"].items()} == {
        "video": "done", "hands": "done", "calibration": "outdated", "skeleton": "outdated", "task": "outdated", "measures": "outdated"}
    refused = client.post("/api/compare", json={"patient": "P2", "recordings": [first, second]})
    assert refused.status_code == 409 and refused.json()["detail"] == (
        f"The recording of {_when('P2', second)} was analyzed with a different reference camera than Settings now names; analyze it again first.")
    assert client.post("/api/patients/P2/process").json() == {"queued": 1}
    assert _wait_for(lambda: any(run[0] == second for run in client.ran))
    # The first recording's calibration does not say which cameras it had, so it is as it was.
    assert client.get(f"/api/recordings/P2/{first}").json()["state"] == "ready"


def test_cameras_are_called_by_the_names_settings_give_them_in_what_the_app_is_sent(client):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    ws = _workspace("P2", second)
    items = [{"key": "frames", "label": f"Camera {SIDE}", "status": "estimated", "affects_score": False, "asks": False,
              "text": f"Of the depth images needed to read the test, 2 taken by camera {SIDE} could not be read."}]
    result = {**_result(_entry("P2", second), "9HPT", 24.0), "cameras": [{"serial": FRONT, "used_for_3d": True}, {"serial": SIDE, "used_for_3d": True}],
              "quality": {"overall": "estimated", "items": items}}
    _store(ws, result)
    stored = json.loads(settings_path().read_text())
    settings_path().write_text(json.dumps({**stored, "camera_names": {SIDE: "window"}}))
    detail = client.get(f"/api/recordings/P2/{second}").json()
    assert [camera["name"] for camera in detail["cameras"]] == [None, "window"]
    assert detail["quality"]["items"][0]["label"] == "Camera window"
    assert detail["quality"]["items"][0]["text"] == "Of the depth images needed to read the test, 2 taken by camera window could not be read."
    # A new name shows at once, and what the analysis stored never holds a name.
    settings_path().write_text(json.dumps({**stored, "camera_names": {SIDE: "door"}}))
    assert client.get(f"/api/recordings/P2/{second}").json()["quality"]["items"][0]["label"] == "Camera door"
    assert json.loads(ws.path("result.json").read_text())["quality"]["items"] == items
    # The same goes for what the comparison and the note receive.
    compared = client.post("/api/report", json={"patient": "P2", "recordings": [first, second]})
    assert compared.status_code == 200 and f"camera {SIDE}" not in json.dumps(compared.json()) and "camera door" in json.dumps(compared.json())


def test_a_request_the_clinician_has_answered_no_longer_asks_while_the_test_waits_to_be_read_again(client):
    rec = client.get("/api/patients/P2").json()["recordings"][0]["id"]
    ws = _workspace("P2", rec)
    asking = [{"key": "side", "label": "Left or right", "status": "estimated", "affects_score": False, "asks": True,
               "text": "Whether this is a left or a right hand could not be told. Please choose the hand."},
              {"key": "task", "label": "Test", "status": "estimated", "affects_score": True, "asks": True,
               "text": "The folder name says BBT but the video looks like 9HPT. Please confirm which test this is."},
              {"key": "task_check", "label": "Test", "status": "estimated", "text": "Please check who did the test.", "affects_score": True,
               "asks": True}]
    _store(ws, {**_result(_entry("P2", rec), "9HPT", 30.0), "quality": {"overall": "estimated", "items": asking}})

    def asks():
        return [item["key"] for item in client.get(f"/api/recordings/P2/{rec}").json()["quality"]["items"] if item["asks"]]
    assert asks() == ["side", "task", "task_check"]
    # The hand is chosen: its request goes at once, while the test waits to be read again; the item stays in the panel,
    # stating what it found.
    assert client.put(f"/api/recordings/P2/{rec}/review", json={"hand": "left"}).json()["analysis_queued"] is True
    assert asks() == ["task", "task_check"]
    assert [(item["key"], item["text"]) for item in client.get(f"/api/recordings/P2/{rec}").json()["quality"]["items"]][:2] == [
        ("side", "Whether this is a left or a right hand could not be told."), ("task", asking[1]["text"])]
    client.put(f"/api/recordings/P2/{rec}/review", json={"hand": "left", "task": "9HPT"})
    assert asks() == ["task_check"]
    assert client.get(f"/api/recordings/P2/{rec}").json()["quality"]["items"][1]["text"] == "The folder name says BBT but the video looks like 9HPT."
    # The stored result is left as the analysis wrote it.
    assert all(item["asks"] for item in json.loads(ws.path("result.json").read_text())["quality"]["items"])


def test_a_note_a_mark_or_an_exclusion_is_stored_without_running_the_analysis_again(client):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    url = f"/api/recordings/P2/{second}/review"
    for review in ({"note": "tired today"}, {"note": "tired today", "marks": [{"t": 3.0, "label": "yawn"}]},
                   {"note": "tired today", "excluded": True, "clinician_score": {"value": 25.0, "unit": "s", "method": "stopwatch"}}):
        assert client.put(url, json=review).json()["analysis_queued"] is False
    time.sleep(0.2)
    assert client.ran == []
    # Comparison and note read the review as it is now, not as it was when the analysis ran.
    group = client.post("/api/compare", json={"patient": "P2", "recordings": [first, second]}).json()["groups"][0]
    assert [r["excluded"] for r in group["recordings"]] == [False, True] and group["recordings"][1]["clinician_score"]["value"] == 25.0
    assert group["rows"][0]["change"] == [None, None]
    note = client.post("/api/report", json={"patient": "P2", "recordings": [first, second]}).json()
    assert any("tired today" in s["text"] for s in note["sentences"])
    # Penalties are read by the analysis: entering them, also as "none occurred", runs it again.
    assert client.put(url, json={"note": "tired today", "penalties": {"supination": 0, "board_touch": 0, "drop": 0}}).json()["analysis_queued"] is True


def test_a_correction_to_a_recording_not_yet_analyzed_queues_nothing(client):
    rec = client.get("/api/patients/P10").json()["recordings"][0]["id"]
    assert client.put(f"/api/recordings/P10/{rec}/review", json={"hand": "left"}).json()["analysis_queued"] is False
    time.sleep(0.2)
    assert client.ran == [] and client.get("/api/jobs").json()["queued"] == []


def test_a_correction_made_while_the_recording_is_analyzed_is_read_by_that_analysis(client, held):
    rec = client.get("/api/patients/P10").json()["recordings"][0]["id"]
    client.post(f"/api/recordings/P10/{rec}/process")
    assert _wait_for(lambda: client.get("/api/jobs").json()["running"])
    # The running analysis has not reached the test yet, and reads the review when it does.
    assert client.put(f"/api/recordings/P10/{rec}/review", json={"hand": "left"}).json()["analysis_queued"] is True
    assert client.get("/api/jobs").json()["queued"] == []


def test_a_correction_keeps_the_recording_out_of_comparisons_until_the_test_is_read_again(client):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    selection = {"patient": "P2", "recordings": [first, second]}
    assert client.put(f"/api/recordings/P2/{second}/review", json={"hand": "left"}).json()["analysis_queued"] is True
    assert _wait_for(lambda: (second, "task", ("task", "measures")) in client.ran)
    # The steps to redo are kept in status.json, not only in the queue: here the run did nothing, as after a
    # restart that emptied the queue, and the old result still does not count as current.
    row = next(r for r in client.get("/api/patients/P2").json()["recordings"] if r["id"] == second)
    assert row["state"] == "waiting" and row["steps"]["task"]["state"] == "waiting"
    for route, body in (("/api/compare", selection), ("/api/report", selection), ("/api/ask", {**selection, "question": "faster?"})):
        refused = client.post(route, json=body)
        assert refused.status_code == 409 and refused.json()["detail"] == (
            f"The analysis of the recording of {_when('P2', second)} is not complete; analyze it first.")
    # Once the test has been read again with the correction, the recording is compared as a left-hand one.
    ws = _workspace("P2", second)
    _store(ws, {**_result(_entry("P2", second), "9HPT", 24.0, hand="left"), "review": ws.review()})
    for step in ("task", "measures"):
        ws.mark(step, "done", "ok")
    groups = client.post("/api/compare", json=selection).json()["groups"]
    assert sorted(group["hand"] for group in groups) == ["left", "right"]


def test_a_review_changed_outside_the_app_keeps_the_older_result_out_of_comparisons(client):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    assert client.get(f"/api/recordings/P2/{second}").json()["older_than_review"] is False
    _workspace("P2", second).save_review({"hand": "left"})
    refused = client.post("/api/report", json={"patient": "P2", "recordings": [first, second]})
    assert refused.status_code == 409 and refused.json()["detail"] == (
        f"The results of the recording of {_when('P2', second)} were computed before the latest change to its test, hand, trial times or penalties; "
        "have the test read again.")
    # The recording's page and the patient's list get the same answer, by the same rule, so that they can offer to read
    # the test again.
    detail = client.get(f"/api/recordings/P2/{second}").json()
    assert detail["state"] == "ready" and detail["older_than_review"] is True
    rows = client.get("/api/patients/P2").json()["recordings"]
    assert [(row["state"], row["older_than_review"]) for row in rows] == [("ready", False), ("ready", True)]
    # A note saved since is no reason to read the test again.
    _workspace("P2", first).save_review({"note": "tired today"})
    assert client.get(f"/api/recordings/P2/{first}").json()["older_than_review"] is False


def test_a_result_whose_measures_alone_were_computed_again_is_still_older_than_the_review(client):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    ws = _workspace("P2", second)
    ws.save_review({"hand": "left"})
    # The measures computed again on their own, by a run that read nothing else: the result carries the review as it is
    # now, but the test was read before the hand was entered.
    _store(ws, {**_result(_entry("P2", second), "9HPT", 24.0), "review": ws.review()})
    write_json(ws.path("task.json"), {"review_read": review_read({}, "task")})
    assert client.get(f"/api/recordings/P2/{second}").json()["older_than_review"] is True
    refused = client.post("/api/compare", json={"patient": "P2", "recordings": [first, second]})
    assert refused.status_code == 409 and f"The results of the recording of {_when('P2', second)} were computed before" in refused.json()["detail"]
    client.post(f"/api/recordings/P2/{second}/process", json={"from": "measures"})
    assert _wait_for(lambda: client.ran[-1:] == [(second, "task", None)])


def test_a_recording_without_a_result_is_not_older_than_its_review(client):
    rec = client.get("/api/patients/P10").json()["recordings"][0]["id"]
    _workspace("P10", rec).save_review({"hand": "left"})
    assert client.get(f"/api/recordings/P10/{rec}").json()["older_than_review"] is False
    assert client.get("/api/patients/P10").json()["recordings"][0]["older_than_review"] is False


@pytest.mark.parametrize("bad", [
    {"trial_start_s": 10.0, "trial_end_s": 5.0},
    {"hand": "both"},
    {"task": "ARAT"},
    {"trial_start_s": -1.0},
    {"penalties": {"drop": -2}},
    {"marks": [{"t": 1.0}]},
    {"reviewer": "A" * 81},
])
def test_a_malformed_review_is_rejected_and_nothing_is_stored(client, bad):
    rec = client.get("/api/patients/P2").json()["recordings"][0]["id"]
    assert client.put(f"/api/recordings/P2/{rec}/review", json=bad).status_code == 422
    assert Workspace.for_recording(load_settings().library, "P2", rec).review() == {}


def test_processing_can_be_queued_for_one_recording_and_for_a_patient(client):
    rec = client.get("/api/patients/P10").json()["recordings"][0]["id"]
    assert client.post(f"/api/recordings/P10/{rec}/process", json={"from": "hands"}).json() == {"queued": True}
    assert _wait_for(lambda: (rec, "hands", None) in client.ran)
    assert _wait_for(lambda: client.get("/api/jobs").json()["recent"])
    assert client.get("/api/jobs").json()["recent"][0]["ok"] is True
    # P2 is fully analyzed: nothing to queue.
    assert client.post("/api/patients/P2/process").json() == {"queued": 0}
    assert client.post(f"/api/recordings/P10/{rec}/process", json={"from": "nonsense"}).status_code == 422


def test_a_result_older_than_its_review_has_its_test_read_again_whatever_is_asked(client):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    ws = _workspace("P2", second)
    ws.save_review({"hand": "left"})
    # Made by an earlier version of the measures: analyzed again as the page offers, the measures alone would be computed,
    # and the result would take the review as it is now although its test was read for the other hand.
    status = ws.status()
    status["measures"]["version"] = STEP_VERSION["measures"] - 1
    write_json(ws.status_path, status)
    assert client.post("/api/patients/P2/process").json() == {"queued": 1}
    assert _wait_for(lambda: (second, "task", None) in client.ran)
    assert _wait_for(lambda: not client.get("/api/jobs").json()["running"])
    for asked, run in ((None, "task"), ("measures", "task"), ("hands", "hands")):
        client.post(f"/api/recordings/P2/{second}/process", json={"from": asked} if asked else None)
        assert _wait_for(lambda: client.ran[-1] == (second, run, None)), asked
        assert _wait_for(lambda: not client.get("/api/jobs").json()["running"])
    # A result as recent as its review is analyzed as asked.
    client.post(f"/api/recordings/P2/{first}/process")
    assert _wait_for(lambda: client.ran[-1] == (first, None, None))
    assert _wait_for(lambda: not client.get("/api/jobs").json()["running"])

    # The test read with the review as it is now and the measures not (the review was changed between the two): the
    # measures are computed again. A recording that is ready is queued for it as well.
    ws.mark("measures", "done", "ok")
    write_json(ws.path("task.json"), {"review_read": review_read(ws.review(), "task")})
    for asked, run in ((None, "measures"), ("task", "task")):
        client.post(f"/api/recordings/P2/{second}/process", json={"from": asked} if asked else None)
        assert _wait_for(lambda: client.ran[-1] == (second, run, None)), asked
        assert _wait_for(lambda: not client.get("/api/jobs").json()["running"])
    assert client.get(f"/api/recordings/P2/{second}").json()["state"] == "ready"
    assert client.post("/api/patients/P2/process").json() == {"queued": 1}
    assert _wait_for(lambda: client.ran[-1] == (second, "measures", None))


def test_comparison_gives_the_change_from_the_first_recording(client):
    ids = [r["id"] for r in client.get("/api/patients/P2").json()["recordings"]]
    groups = client.post("/api/compare", json={"patient": "P2", "recordings": ids}).json()["groups"]
    assert len(groups) == 1 and groups[0]["task"] == "9HPT" and groups[0]["hand"] == "right"
    score = groups[0]["rows"][0]
    assert score["key"] == "score" and score["better"] == "lower"
    assert score["change"] == [None, {"absolute": -6.0, "percent": -20.0}]
    assert groups[0]["measurement_error_note"]


def test_comparison_refuses_recordings_that_were_not_analyzed(client):
    rec = client.get("/api/patients/P10").json()["recordings"][0]["id"]
    assert client.post("/api/compare", json={"patient": "P10", "recordings": [rec]}).status_code == 409
    # Every step done, and the result still gone.
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    _workspace("P2", second).path("result.json").unlink()
    refused = client.post("/api/compare", json={"patient": "P2", "recordings": [first, second]})
    assert refused.status_code == 409 and refused.json()["detail"] == f"The recording of {_when('P2', second)} has not been analyzed yet."


@pytest.mark.parametrize("state, said", [("failed", "failed"), ("outdated", "earlier version")])
def test_a_result_whose_analysis_failed_or_is_out_of_date_is_neither_compared_nor_written_up(client, state, said):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    ws = _workspace("P2", second)
    if state == "failed":
        # The test was read again after a correction and that failed; the result of the run before it is still there.
        ws.mark("task", "failed", "the apparatus was not found")
    else:
        status = ws.status()
        status["task"]["version"] = STEP_VERSION["task"] - 1
        write_json(ws.status_path, status)
    selection = {"patient": "P2", "recordings": [first, second]}
    for route, body in (("/api/compare", selection), ("/api/report", selection), ("/api/ask", {**selection, "question": "faster?"})):
        refused = client.post(route, json=body)
        assert refused.status_code == 409 and said in refused.json()["detail"] and f"recording of {_when('P2', second)}" in refused.json()["detail"]
        assert "recording_20260308_100000" not in refused.json()["detail"]


def test_a_recording_being_analyzed_is_not_compared(client, held):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    client.post(f"/api/recordings/P2/{second}/process", json={"from": "measures"})
    assert _wait_for(lambda: client.get("/api/jobs").json()["running"])
    refused = client.post("/api/compare", json={"patient": "P2", "recordings": [first, second]})
    assert refused.status_code == 409 and refused.json()["detail"] == (
        f"The recording of {_when('P2', second)} is being analyzed; try again when that is done.")


@pytest.mark.parametrize("client", [{"P2/9HPT/recording_20260301_100000": 1.7723e12, "P2/9HPT/recording_20260301_100020": 1.7723e12 + 20000}],
                         indirect=True)
def test_recordings_made_within_one_minute_are_named_to_the_second(client):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    _workspace("P2", first).mark("task", "failed", "the apparatus was not found")
    _workspace("P2", second).save_review({"hand": "left"})
    times = report.recording_times([_entry("P2", first).to_dict(), _entry("P2", second).to_dict()])
    # As the note would name them: the minute alone does not distinguish them.
    assert all(time.count(":") == 2 for time in times)
    assert client.post("/api/compare", json={"patient": "P2", "recordings": [first, second]}).json()["detail"] == (
        f"The last analysis of the recording of {times[0]} failed; analyze it again first. The results of the recording of {times[1]} were "
        "computed before the latest change to its test, hand, trial times or penalties; have the test read again.")


def test_an_unavailable_score_is_never_compared(client):
    rows = client.get("/api/patients/P2").json()["recordings"]
    settings = load_settings()
    entry = next(r for p in scan_data_folders(settings.data_roots()) if p.id == "P2" for r in p.recordings if r.id == rows[1]["id"])
    ws = Workspace.for_recording(settings.library, "P2", entry.id)
    write_json(ws.path("result.json"), _result(entry, "9HPT", None, status=UNAVAILABLE))
    score = client.post("/api/compare", json={"patient": "P2", "recordings": [r["id"] for r in rows]}).json()["groups"][0]["rows"][0]
    assert score["change"] == [None, None]


def test_settings_round_trip_and_are_validated(client):
    settings = client.get("/api/settings").json()
    assert (settings["reference_camera"], settings["camera_names"]) == ("", {})
    settings.update(reference_camera="222", camera_names={"111": "A", "222": "window"}, frame_stride=2)
    assert client.put("/api/settings", json=settings).json()["frame_stride"] == 2
    stored = json.loads(settings_path().read_text())
    assert (stored["reference_camera"], stored["camera_names"]) == ("222", {"111": "A", "222": "window"})
    for stride in (0, MAX_FRAME_STRIDE + 1):
        settings["frame_stride"] = stride
        assert client.put("/api/settings", json=settings).status_code == 422
    settings["frame_stride"] = 1
    # Two cameras with one name could not be distinguished.
    settings["camera_names"] = {"111": "Left", "222": " left"}
    assert client.put("/api/settings", json=settings).json()["detail"] == "Cameras 111 and 222 cannot have the same name, 'Left'."

    # The rules of the tests and the reviewer's name are settings too.
    settings.update(camera_names={}, bbt_seconds=30.0, fdt_time_limit_s=90.0, reviewer="A. Therapist")
    saved = client.put("/api/settings", json=settings).json()
    assert (saved["bbt_seconds"], saved["fdt_time_limit_s"], saved["reviewer"]) == (30.0, 90.0, "A. Therapist")
    assert load_settings().test_rules == {"bbt_seconds": 30.0, "fdt_time_limit_s": 90.0}
    settings["bbt_seconds"] = 0.0
    assert client.put("/api/settings", json=settings).status_code == 422


@pytest.mark.parametrize("change, said", [
    ({"frame_stride": MAX_FRAME_STRIDE + 1}, f"The frame stride must be a whole number from 1 to {MAX_FRAME_STRIDE}"),
    ({"frame_stride": 1.5}, "The frame stride must be a whole number."),
    ({"marker_check_line_mm": 0}, "The check line on the printed marker board must measure from 80 to 120 mm."),
    ({"marker_check_line_mm": "long"}, "The length of the check line on the printed marker board must be a number."),
    ({"bbt_seconds": 5.0}, "The Box and Blocks Test must last from 10 to 600 seconds."),
    ({"fdt_time_limit_s": 4000}, "The Functional Dexterity Test must be stopped after 10 to 3600 seconds."),
    ({"fdt_time_limit_s": None}, "The time limit of the Functional Dexterity Test must be a number of seconds."),
    ({"reviewer": "A" * 81}, "The reviewer's name must be at most 80 characters long."),
    ({"reference_camera": 900000000001}, "The reference camera must be given as its serial number, in text."),
    ({"reference_camera": " 900000000001"}, "The reference camera must be a serial number without spaces around it"),
    ({"camera_names": {"111": "the camera on the left of the window"}}, "The name of camera 111 must be at most 30 characters long."),
    ({"camera_names": {"111": "A\nB"}}, "The name of camera 111 must be on one line, without tabs."),
    ({"use_second_hand_model": "sometimes"}, "Whether the second hand model is used must be true or false."),
    ({"models_folder": 5}, "The models folder must be a full path."),
    ({"color": "blue"}, "There is no setting called color."),
])
def test_a_setting_out_of_bounds_or_of_another_kind_is_refused_in_a_sentence(client, change, said):
    settings = client.get("/api/settings").json()
    before = settings_path().read_text()
    refused = client.put("/api/settings", json={**settings, **change})
    # The same shape as every other refusal, so that the app can show it as it is.
    assert refused.status_code == 422 and isinstance(refused.json()["detail"], str) and said in refused.json()["detail"]
    assert settings_path().read_text() == before


def test_a_missing_setting_is_named_and_every_setting_has_a_sentence(client):
    settings = client.get("/api/settings").json()
    del settings["frame_stride"]
    assert client.put("/api/settings", json=settings).json() == {"detail": "The frame stride must be a whole number."}
    assert set(SETTING_KINDS) == set(SettingsBody.model_fields) == set(client.get("/api/settings").json())


def test_settings_edited_by_hand_into_values_of_another_kind_are_refused_not_crashed_on():
    edited = Settings(data_folders="/Volumes/Drive/recordings", library_folder=None, models_folder=5, frame_stride="2",
                      use_second_hand_model="no", reference_camera=None, camera_names=["A"], marker_check_line_mm="100", bbt_seconds=True,
                      reviewer=None)
    assert settings_problems(edited) == [SETTING_KINDS[name] for name in ("data_folders", "library_folder", "models_folder", "frame_stride",
                                                                          "use_second_hand_model", "reference_camera", "camera_names",
                                                                          "marker_check_line_mm", "bbt_seconds", "reviewer")]
    # Nor may a list or a table hold a value of another kind.
    assert settings_problems(Settings(data_folders=["/Volumes/Drive/recordings", 5], camera_names={"900000000001": True})) == [
        SETTING_KINDS["data_folders"], SETTING_KINDS["camera_names"]]
    # A whole number is a number, and a number that is not one (NaN) lies within no bounds.
    assert settings_problems(Settings(marker_check_line_mm=100, fdt_time_limit_s=float("nan"))) == [BOUNDS["fdt_time_limit_s"][2]]
    assert settings_problems(Settings(frame_stride=2.0)) == [SETTING_KINDS["frame_stride"]]
    # Each bound is a value that can be saved.
    for name, (low, high, _) in BOUNDS.items():
        assert settings_problems(Settings(**{name: low})) == settings_problems(Settings(**{name: high})) == []


def test_an_earlier_versions_front_camera_becomes_the_reference_and_its_labels_no_names(client, capsys):
    stored = json.loads(settings_path().read_text())
    settings_path().write_text(json.dumps({**stored, "camera_roles": {"900000000002": "front", "900000000001": "side"}}))
    settings = load_settings()
    assert (settings.reference_camera, settings.camera_names, settings_problems(settings)) == ("900000000002", {}, [])
    # The command line and the app start with the file; the Settings page shows the reference and saves the file in the new form.
    assert cli.main(["list"]) == 0
    capsys.readouterr()
    assert client.get("/api/system").json()["settings_notes"] == []
    page = client.get("/api/settings").json()
    assert "camera_roles" not in page and page["reference_camera"] == "900000000002"
    client.put("/api/settings", json=page)
    assert "camera_roles" not in json.loads(settings_path().read_text())
    # A page loaded before the update may still send the earlier form.
    old_page = {key: value for key, value in page.items() if key not in ("reference_camera", "camera_names")}
    saved = client.put("/api/settings", json={**old_page, "camera_roles": {"900000000001": "front"}}).json()
    assert saved["reference_camera"] == "900000000001"


@pytest.mark.parametrize("roles", [{"900000000002": "front", "900000000001": "Front"}, {"900000000001": "front", "900000000002": "front"}])
def test_of_two_cameras_labelled_front_the_one_whose_serial_number_sorts_first_is_the_reference_and_the_user_is_told(client, roles):
    stored = json.loads(settings_path().read_text())
    settings_path().write_text(json.dumps({**stored, "camera_roles": roles}))
    assert load_settings().reference_camera == "900000000001" and settings_problems(load_settings()) == []
    notes = client.get("/api/system").json()["settings_notes"]
    assert len(notes) == 1 and "900000000001, 900000000002" in notes[0] and "Camera 900000000001" in notes[0]
    # Saved in the new form, the file names one reference and the note goes away.
    client.put("/api/settings", json=client.get("/api/settings").json())
    assert client.get("/api/system").json()["settings_notes"] == []
    # A file that names the reference itself keeps it, whatever labels it still holds.
    settings_path().write_text(json.dumps({**stored, "reference_camera": "900000000002", "camera_roles": roles}))
    assert load_settings().reference_camera == "900000000002"


def test_the_command_line_names_a_setting_edited_by_hand_into_another_kind(capsys):
    stored = json.loads(settings_path().read_text())
    settings_path().write_text(json.dumps({**stored, "library_folder": None, "data_folders": "/Volumes/Drive/recordings"}))
    assert cli.main(["list"]) == 1
    said = capsys.readouterr().err
    assert SETTING_KINDS["library_folder"] in said and SETTING_KINDS["data_folders"] in said


def test_each_folder_is_asked_for_as_a_full_path_with_an_example_that_fits_it():
    assert settings_problems(Settings(data_folders=["data"], library_folder="results", models_folder="models")) == [
        "The results folder must be a full path, such as /Volumes/Drive/results, not 'results'.",
        "The models folder must be a full path, such as /Volumes/Drive/models, not 'models'.",
        "The data folder data must be a full path, such as /Volumes/Drive/recordings, not 'data'."]


def test_the_coarsest_frame_stride_keeps_the_movement_measures():
    # At the cameras' 60 frames a second the coarsest stride allowed still gives the hand's position as
    # often as the movement measures need it, and one more would not.
    assert 60.0 / (MAX_FRAME_STRIDE + 1) < measures.MIN_RATE_HZ <= 60.0 / MAX_FRAME_STRIDE


def test_settings_that_would_write_into_the_data_or_the_published_code_are_refused(client, tmp_path):
    settings = client.get("/api/settings").json()
    data = Path(settings["data_folders"][0])
    before = settings_path().read_text()
    for change in ({"library_folder": str(data)}, {"library_folder": str(data / "results")}, {"library_folder": str(data.parent)},
                   {"library_folder": "results"}, {"data_folders": ["data"]}, {"library_folder": str(PROJECT_ROOT / "results")}):
        refused = client.put("/api/settings", json={**settings, **change})
        assert refused.status_code == 422 and refused.json()["detail"], change
    assert settings_path().read_text() == before
    assert client.put("/api/settings", json={**settings, "library_folder": str(tmp_path / "results")}).status_code == 200


def test_inside_the_program_folder_results_may_only_go_to_its_library_folder(tmp_path):
    assert settings_problems(Settings()) == []
    for inside in (PROJECT_LIBRARY, PROJECT_LIBRARY / "clinic"):
        assert settings_problems(Settings(data_folders=[str(tmp_path / "data")], library_folder=str(inside))) == []
    assert settings_problems(Settings(library_folder=str(PROJECT_ROOT)))


def test_the_command_line_refuses_settings_edited_by_hand_into_a_problem(capsys, monkeypatch):
    stored = json.loads(settings_path().read_text())
    settings_path().write_text(json.dumps({**stored, "library_folder": "results", "frame_stride": 4}))
    started = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: started.append(options))
    for command in (["process"], ["list"], ["serve"]):
        assert cli.main(command) == 1
        said = capsys.readouterr().err
        assert "must be a full path" in said and "frame stride" in said
    assert started == []


def test_a_copy_of_the_package_outside_a_clone_refuses_to_load(tmp_path):
    # What a regular `pip install` makes: the package alone in site-packages, without the web app,
    # settings.json, the results folder or the models folder around it.
    package = tmp_path / "lib" / "python3.12" / "site-packages" / "ue_assess"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "config.py").write_text((PROJECT_ROOT / "src" / "ue_assess" / "config.py").read_text())
    code = f"import sys; sys.path.insert(0, {str(package.parent)!r}); import ue_assess.config"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode != 0 and str(package) in done.stderr and "pip install -e ." in done.stderr


def test_system_reports_missing_models_and_folders(client):
    system = client.get("/api/system").json()
    assert system["version"] == importlib.metadata.version("ue-assess")
    assert system["models_missing"]  # the temporary models folder is empty
    assert system["data_folders"][0]["exists"] is True and system["library"]["writable"] is True
    assert system["language_model"] == {"configured": "", "reachable": False, "available": []}
    assert system["cameras"] == sorted([FRONT, SIDE])


def test_what_the_clinician_wrote_about_a_set_of_recordings_is_kept_with_the_patient(client):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    url = "/api/patients/P2/interpretations"
    assert client.get(url).json() == {}
    saved = client.put(url, json={"recordings": [second, first], "text": "Faster than last week.", "reviewer": "RN"}).json()
    (kept,) = saved.values()
    assert kept["recordings"] == sorted([first, second]) and kept["text"] == "Faster than last week." and kept["reviewer"] == "RN"
    # The same recordings, picked in the other order, are the same selection.
    client.put(url, json={"recordings": [first, second], "text": "Faster, and steadier."})
    assert [note["text"] for note in client.get(url).json().values()] == ["Faster, and steadier."]
    # Another selection is another text; an emptied text is removed.
    client.put(url, json={"recordings": [first], "text": "Baseline."})
    assert len(client.get(url).json()) == 2
    client.put(url, json={"recordings": [first], "text": "  "})
    assert [note["text"] for note in client.get(url).json().values()] == ["Faster, and steadier."]
    # The longest reviewer's name the Settings page accepts.
    assert client.put(url, json={"recordings": [first], "text": "Baseline.", "reviewer": "A" * 80}).status_code == 200
    assert client.put(url, json={"recordings": [first], "text": "Baseline.", "reviewer": "A" * 81}).status_code == 422
    # Only this patient's recordings, and only an existing patient.
    assert client.put(url, json={"recordings": ["somebody_elses"], "text": "x"}).status_code == 404
    assert client.get("/api/patients/nobody/interpretations").status_code == 404


def test_two_patients_whose_folder_names_clean_alike_keep_separate_notes(client, tmp_path):
    # "P2." and "P2" share a folder in the results, which cannot end in a dot.
    write_recording(tmp_path / "data" / "P2." / "9HPT" / "recording_20260301_100000", frames=6, scale=0.25, quirks=NO_QUIRKS,
                    epoch_ms=1.7723e12)
    assert "P2." in [p["id"] for p in client.get("/api/patients", params={"refresh": True}).json()]
    for patient in ("P2", "P2."):
        rec = client.get(f"/api/patients/{patient}").json()["recordings"][0]["id"]
        assert client.put(f"/api/patients/{patient}/interpretations", json={"recordings": [rec], "text": f"about {patient}"}).status_code == 200
    for patient in ("P2", "P2."):
        assert [note["text"] for note in client.get(f"/api/patients/{patient}/interpretations").json().values()] == [f"about {patient}"]


def _queue_entry(name):
    # The queue reads nothing of an entry but whose recording it is.
    return SimpleNamespace(patient="P", id=name)


@pytest.fixture
def queue(monkeypatch):
    """A queue whose first analysis of recording "a" waits until released; "bad" fails and "crash" crashes.

    ``reopens`` names, by recording, the recordings its calibration sends back to calibration.
    """
    release, calls, reopens = threading.Event(), [], {}

    def analyze(entry, settings, force_from=None, progress=None, only=None, on_reopen=None):
        calls.append((entry.id, force_from, only))
        if entry.id == "a" and [c[0] for c in calls].count("a") == 1:
            release.wait(5.0)
        for other in reopens.get(entry.id, ()):
            on_reopen(_queue_entry(other))
        if entry.id == "bad":
            raise StepFailed("The apparatus was not found.")
        if entry.id == "crash":
            raise RuntimeError("the drive was disconnected")

    monkeypatch.setattr(jobs, "process_recording", analyze)
    work = jobs.JobQueue(settings=lambda: None)
    work.calls, work.release, work.reopens = calls, release, reopens
    yield work
    release.set()


def _running(queue, name):
    return _wait_for(lambda: queue.running is not None and queue.running.entry.id == name)


def test_a_correction_saved_while_its_recording_is_analyzed_gets_a_run_of_its_own(queue):
    a = _queue_entry("a")
    assert queue.add(a) and _running(queue, "a")
    # Asking again for what is running adds nothing; asking for steps to be redone does, since the
    # running analysis may have read the review before the correction.
    assert queue.add(a) is False and queue.is_busy("P", "a")
    assert queue.add(a, force_from="task", only=("task", "measures")) is True
    queue.release.set()
    assert _wait_for(lambda: len(queue.recent) == 2)
    assert queue.calls == [("a", None, None), ("a", "task", ("task", "measures"))]


def test_requests_for_a_waiting_recording_are_merged_into_one_run(queue):
    assert queue.add(_queue_entry("a")) and _running(queue, "a")
    # The earliest step to redo from wins, and a request for every step outweighs a limited one.
    assert queue.add(_queue_entry("b"), force_from="task", only=("task", "measures")) is True
    assert queue.add(_queue_entry("b"), force_from="hands") is False
    # Two limited requests run the steps of both, in their order.
    assert queue.add(_queue_entry("c"), force_from="measures", only=("measures",)) is True
    assert queue.add(_queue_entry("c"), force_from="task", only=("task",)) is False
    assert [(j.entry.id, j.force_from, j.only) for j in queue.queued] == [("b", "hands", None), ("c", "task", ("task", "measures"))]
    queue.release.set()
    assert _wait_for(lambda: len(queue.recent) == 3)
    assert queue.calls[1:] == [("b", "hands", None), ("c", "task", ("task", "measures"))]


def test_a_failed_or_crashed_analysis_does_not_stop_the_queue(queue):
    for name in ("bad", "crash", "fine"):
        queue.add(_queue_entry(name))
    assert _wait_for(lambda: len(queue.recent) == 3)
    assert [(r["recording"], r["ok"], r["message"]) for r in queue.recent] == [
        ("fine", True, "analyzed"), ("crash", False, pipeline.UNEXPECTED),
        ("bad", False, "The apparatus was not found.")]
    # A crash is reported in a sentence; the error's own name stays in the technical detail.
    assert queue.recent[1]["technical"] == "RuntimeError: the drive was disconnected"


def test_a_recording_sent_back_to_calibration_is_analyzed_again_in_the_same_run(queue):
    # Calibrating "late" gives "early", processed before it, a camera relation to borrow.
    queue.reopens["late"] = ["early"]
    for name in ("early", "late"):
        queue.add(_queue_entry(name))
    assert _wait_for(lambda: len(queue.recent) == 3)
    assert queue.calls == [("early", None, None), ("late", None, None), ("early", None, None)]


# ---------------------------------------------------------------------------
# Report formats, the kept report, the chat, and the export of marks
# ---------------------------------------------------------------------------


def _with_language_model(monkeypatch, *answers):
    """Settings that name a language model, and a stand-in that gives these answers in place of the program."""
    from test_report import Replies

    stored = json.loads(settings_path().read_text())
    settings_path().write_text(json.dumps({**stored, "ollama_model": "qwen3:8b"}))
    stand_in = Replies(*answers)
    monkeypatch.setattr(report, "_call", stand_in)
    return stand_in


@pytest.mark.parametrize("form, sections", [("soap", ["s", "o", "a", "p"]), ("dap", ["d", "a", "p"]), ("narrative", ["findings", "interpretation"]),
                                            ("bullets", ["findings", "assessment", "next_steps"])])
def test_a_report_comes_in_the_format_asked_for_with_what_each_sentence_rests_on(client, form, sections):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    selection = {"patient": "P2", "recordings": [first, second]}
    note = client.post("/api/report", json={**selection, "format": form}).json()
    assert note["format"] == form and [section["key"] for section in note["sections"]] == sections
    assert note["check"]["status"] == "skipped" and note["model"] is None and note["prose"] is None
    told = [sentence for section in note["sections"] for sentence in section["sentences"]]
    assert all(set(sentence) >= {"text", "refs"} for sentence in told)
    # A score points at its recording and its measure; every recording named is one of the selection.
    assert {"recording": first, "measure": "score"} in [{key: ref[key] for key in ("recording", "measure") if key in ref}
                                                        for sentence in told for ref in sentence["refs"]]
    assert {ref["recording"] for sentence in told for ref in sentence["refs"]} == {first, second}
    # What the note page of earlier versions reads is all still there, and the same with or without a format.
    plain = client.post("/api/report", json=selection).json()
    for key in ("recordings", "sentences", "tables", "prose", "notice"):
        assert note[key] == plain[key], key
    assert plain["format"] == "narrative"
    assert client.post("/api/report", json={**selection, "format": "letter"}).status_code == 422


def test_the_interpretive_part_of_a_report_is_the_models_only_after_the_check(client, monkeypatch):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    selection = {"patient": "P2", "recordings": [first, second], "format": "soap", "prose": True}
    passing = {"assessment": "In recording B, the time to complete was 24 s.", "plan": ["Review the start of the trial in recording B."]}
    program = _with_language_model(monkeypatch, passing)
    note = client.post("/api/report", json=selection).json()
    # Nothing in these two recordings was marked for another look, so the plan item rests on nothing and is not kept.
    assert note["check"]["status"] == "removed" and note["model"] == "qwen3:8b"
    assert [section["source"] for section in note["sections"] if section["key"] in "ap"] == ["model", "software"]
    assessment = next(section for section in note["sections"] if section["key"] == "a")
    assert assessment["source"] == "model" and assessment["sentences"][0]["text"] == f"In the recording of {_when('P2', second)}, the time to complete was 24 s."
    assert assessment["sentences"][0]["refs"][0]["recording"] == second
    for private in ("P2", first, second, "2026"):
        assert private not in program.sent
    # A part that fails twice is the software's own wording, and the report says so.
    failing = {"assessment": "The time of 24 s is normal for a child.", "plan": ["Start therapy."]}
    _with_language_model(monkeypatch, failing, failing)
    note = client.post("/api/report", json=selection).json()
    assert note["check"]["status"] == "flags" and note["model"] is None and note["check"]["items"]
    assert "normal" not in json.dumps(note["sections"]) and "therapy" not in json.dumps(note["sections"])


def test_a_report_the_clinician_edited_is_kept_with_the_patient_by_format_and_selection(client):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    url = "/api/patients/P2/reports"
    assert client.get(url).json() == {}
    saved = client.put(url, json={"recordings": [second, first], "format": "soap", "text": "S: ...\nO: 30 s, then 24 s.", "edited": True,
                                  "reviewer": "RN"}).json()
    assert list(saved) == [f"soap {first} {second}"]
    (kept,) = saved.values()
    assert (kept["recordings"], kept["format"], kept["text"], kept["edited"], kept["reviewer"]) == (
        [first, second], "soap", "S: ...\nO: 30 s, then 24 s.", True, "RN") and "updated" in kept
    # The same selection in another format is another text; in the same format it replaces the one kept.
    client.put(url, json={"recordings": [first, second], "format": "dap", "text": "D: 30 s, then 24 s."})
    client.put(url, json={"recordings": [first, second], "format": "soap", "text": "S: none."})
    assert {key: kept["text"] for key, kept in client.get(url).json().items()} == {
        f"soap {first} {second}": "S: none.", f"dap {first} {second}": "D: 30 s, then 24 s."}
    # An emptied text is removed.
    client.put(url, json={"recordings": [first, second], "format": "dap", "text": " "})
    assert list(client.get(url).json()) == [f"soap {first} {second}"]
    assert not list((load_settings().library / "P2").glob("*.tmp"))
    assert client.put(url, json={"recordings": [first], "format": "letter", "text": "x"}).status_code == 422
    assert client.put(url, json={"recordings": [first], "text": "x"}).status_code == 422
    assert client.put(url, json={"recordings": ["somebody_elses"], "format": "soap", "text": "x"}).status_code == 404
    assert client.get("/api/patients/nobody/reports").status_code == 404
    # The clinician's notes on a selection are another file and are left alone.
    assert client.get("/api/patients/P2/interpretations").json() == {}


def test_a_chat_question_is_answered_from_the_recordings_and_kept_in_the_patients_thread(client):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    selection = {"patient": "P2", "recordings": [first, second]}
    assert client.get("/api/patients/P2/chat").json() == {"turns": [], "notice": chat.NOTICE}
    reply = client.post("/api/chat", json={**selection, "question": "What was the time to complete in the last recording?"}).json()
    assert set(reply) == {"answer", "refused", "facts", "refs", "focus", "model", "status", "detail", "reason", "notice"}
    # No language model is set up: the software's own sentences.
    assert (reply["status"], reply["refused"], reply["model"]) == ("facts", False, None)
    assert reply["facts"][0] == f"Time to complete in the recording of {_when('P2', second)}: 24 s."
    assert reply["focus"] == {"recordings": [second], "measures": ["score"]} and reply["refs"][0]["recording"] == second
    refused = client.post("/api/chat", json={**selection, "question": "What is the diagnosis?"}).json()
    assert (refused["status"], refused["refused"], refused["reason"], refused["answer"]) == ("refused", True, "clinical", report.REFUSAL)
    turns = client.get("/api/patients/P2/chat").json()["turns"]
    assert [(turn["role"], turn["text"]) for turn in turns] == [
        ("clinician", "What was the time to complete in the last recording?"), ("assistant", reply["answer"]),
        ("clinician", "What is the diagnosis?"), ("assistant", report.REFUSAL)]
    assert turns[0]["recordings"] == [first, second] and turns[1]["focus"] == reply["focus"] and turns[3]["refused"] is True
    # The thread is this patient's, in the results library, and is emptied on request.
    assert client.get("/api/patients/P10/chat").json()["turns"] == []
    assert len(list((load_settings().library / "P2").glob("chat-*.json"))) == 1
    assert client.delete("/api/patients/P2/chat").json() == {"turns": [], "notice": chat.NOTICE}
    assert client.get("/api/patients/P2/chat").json()["turns"] == [] and not list((load_settings().library / "P2").glob("chat-*.json"))


def test_a_chat_answer_of_the_language_model_is_shown_only_after_the_check(client, monkeypatch):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    body = {"patient": "P2", "recordings": [first, second], "question": "What was the time to complete in the last recording?",
            "history": [{"role": "clinician", "text": "And before that?"}, {"role": "assistant", "text": f"In the recording of {_when('P2', first)}, it was 30 s."}]}
    program = _with_language_model(monkeypatch, {"answer": "In recording B, the time to complete was 24 s."})
    reply = client.post("/api/chat", json=body).json()
    assert (reply["status"], reply["model"]) == ("answered", "qwen3:8b")
    assert reply["answer"] == f"In the recording of {_when('P2', second)}, the time to complete was 24 s."
    assert reply["refs"] == [{"recording": second, "measure": "score"}] and reply["focus"]["recordings"] == [second]
    assert "Assistant: In recording A, it was 30 s." in program.asked[0]
    for private in ("P2", first, second, "2026"):
        assert private not in program.sent
    wrong = {"answer": "In recording B, the time to complete was 19 s, which is normal."}
    _with_language_model(monkeypatch, wrong, wrong)
    reply = client.post("/api/chat", json=body).json()
    assert (reply["status"], reply["model"]) == ("replaced", None) and "19" not in reply["answer"] and "normal" not in reply["answer"]


def test_a_chat_question_needs_analyzed_recordings_of_an_existing_patient_and_a_wellformed_body(client):
    first = client.get("/api/patients/P2").json()["recordings"][0]["id"]
    waiting = client.get("/api/patients/P10").json()["recordings"][0]["id"]
    assert client.post("/api/chat", json={"patient": "P10", "recordings": [waiting], "question": "What was the score?"}).status_code == 409
    assert client.get("/api/patients/P10/chat").json()["turns"] == []
    assert client.post("/api/chat", json={"patient": "nobody", "recordings": [first], "question": "What was the score?"}).status_code == 404
    for bad in ({"question": ""}, {"question": "x" * 501}, {"history": [{"role": "system", "text": "x"}]}, {"recordings": []},
                {"model": "another"}):
        assert client.post("/api/chat", json={"patient": "P2", "recordings": [first], "question": "What was the score?", **bad}).status_code == 422
    assert client.get("/api/patients/nobody/chat").status_code == 404 and client.delete("/api/patients/nobody/chat").status_code == 404


def test_a_failed_step_is_listed_with_its_sentence_and_the_errors_own_name_apart_from_it(client):
    first = client.get("/api/patients/P2").json()["recordings"][0]["id"]
    _workspace("P2", first).mark("hands", "failed", "The worker processes of the analysis could not start.", technical="EOFError", detail="Traceback ...")
    row = client.get("/api/patients/P2").json()["recordings"][0]
    assert row["state"] == "failed" and row["steps"]["hands"] == {
        "state": "failed", "message": "The worker processes of the analysis could not start.", "technical": "EOFError"}
    # The trace stays in the status file; the app is not sent it.
    assert "detail" not in client.get(f"/api/recordings/P2/{first}").json()["steps"]["hands"]


def test_the_kept_reports_of_a_patient_are_capped_and_an_edited_one_is_never_dropped_for_another(client, monkeypatch):
    from ue_assess.server import app as server_app

    monkeypatch.setattr(server_app, "MAX_REPORTS", 3)
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    url = "/api/patients/P2/reports"

    def keep(recordings, form, edited, text="x"):
        return client.put(url, json={"recordings": recordings, "format": form, "text": text, "edited": edited})

    assert keep([first], "soap", False).status_code == 200
    assert keep([first], "dap", True).status_code == 200
    assert keep([first], "bullets", False).status_code == 200
    # A fourth makes room by dropping the oldest that was not edited, and only that one.
    assert list(keep([second], "soap", True).json()) == [f"dap {first}", f"bullets {first}", f"soap {second}"]
    assert list(keep([second], "dap", True).json()) == [f"dap {first}", f"soap {second}", f"dap {second}"]
    # With only edited ones kept, another is refused in a sentence, and nothing is lost.
    refused = keep([second], "bullets", True)
    assert refused.status_code == 409 and "3 edited reports" in refused.json()["detail"] and "Generate again" in refused.json()["detail"]
    assert list(client.get(url).json()) == [f"dap {first}", f"soap {second}", f"dap {second}"]
    # One already kept can still be replaced, and removing one makes room again.
    assert keep([second], "dap", True, "changed").json()[f"dap {second}"]["text"] == "changed"
    keep([first], "dap", True, " ")
    assert keep([second], "bullets", True).status_code == 200 and len(client.get(url).json()) == 3


def test_the_chat_the_reports_and_the_exports_answer_only_this_apps_own_pages_and_only_for_a_patient_folder(client):
    first = client.get("/api/patients/P2").json()["recordings"][0]["id"]
    other = client.get("/api/patients/P10").json()["recordings"][0]["id"]
    question = {"patient": "P2", "recordings": [first], "question": "What was the score?"}
    edited = {"recordings": [first], "format": "soap", "text": "mine"}
    elsewhere = {"origin": "http://localhost:3000"}
    for call in (lambda **more: client.post("/api/chat", json=question, **more), lambda **more: client.get("/api/patients/P2/chat", **more),
                 lambda **more: client.delete("/api/patients/P2/chat", **more), lambda **more: client.get("/api/patients/P2/reports", **more),
                 lambda **more: client.put("/api/patients/P2/reports", json=edited, **more),
                 lambda **more: client.get(f"/api/recordings/P2/{first}/marks.csv", **more),
                 lambda **more: client.get(f"/api/recordings/P2/{first}/marks.json", **more)):
        assert call(headers=elsewhere).status_code == 403
        assert call(headers=_fetch("cross-site", "cors", "empty")).status_code == 403
    assert client.get("/api/patients/P2/chat").json()["turns"] == [] and client.get("/api/patients/P2/reports").json() == {}
    # A patient is one of the folders found, never a path: nothing is read or written for any other name.
    before = sorted(str(path) for path in load_settings().library.rglob("*"))
    for name in ("..", "%2e%2e", "..%2F..%2Fx", "P2%2F..%2FP10", "nobody", "p2%00"):
        # (404, or 405 where the client itself resolves ".." and asks for another address.)
        assert client.get(f"/api/patients/{name}/chat").status_code in (404, 405), name
        assert client.delete(f"/api/patients/{name}/chat").status_code in (404, 405), name
        assert client.put(f"/api/patients/{name}/reports", json=edited).status_code in (404, 405), name
        assert client.post("/api/chat", json={**question, "patient": name.replace("%2F", "/").replace("%2e", ".")}).status_code == 404, name
    # Nor is a report kept, or a question taken, for a recording of another patient.
    assert client.put("/api/patients/P2/reports", json={**edited, "recordings": [first, other]}).status_code == 404
    assert client.post("/api/chat", json={**question, "recordings": [other]}).status_code == 404
    assert sorted(str(path) for path in load_settings().library.rglob("*")) == before


def test_the_question_box_of_the_earlier_note_page_answers_as_before_and_never_sends_the_question(client, monkeypatch):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    program = _with_language_model(monkeypatch, {"sentences": []})
    reply = client.post("/api/ask", json={"patient": "P2", "recordings": [first, second], "question": "What was the time to complete in zebra week?"}).json()
    # The shape that page reads; the model receives the software's sentences to reword, never the question.
    assert set(reply) == {"answer", "facts", "status", "detail"} and reply["facts"] and "zebra" not in program.sent
    assert client.get("/api/patients/P2/chat").json()["turns"] == []


def test_a_report_on_several_recordings_has_range_of_motion_only_when_asked_for(client):
    first, second = (r["id"] for r in client.get("/api/patients/P2").json()["recordings"])
    for rec in (first, second):
        ws = _workspace("P2", rec)
        result = ws_result = __import__("json").loads(ws.path("result.json").read_text())
        result["rom"] = {"joints": [{"key": "palm_turn", "label": "Palm turn", "definition": "", "unit": "deg", "min": 4.0, "max": 88.0, "range": 84.0,
                                     "typical": 20.0, "n": 300, "status": "measured", "reasons": [], "series": "rom_palm_turn"}], "notes": []}
        ws.path("result.json").write_text(__import__("json").dumps(ws_result))

    def keys(**body):
        response = client.post("/api/report", json={"patient": "P2", "format": "soap", **body})
        assert response.status_code == 200, response.text
        return [section["key"] for section in response.json()["sections"]]

    assert keys(recordings=[first]) == keys(recordings=[first], rom=True) == ["s", "o", "rom", "a", "p"]
    assert keys(recordings=[first], rom=False) == keys(recordings=[first, second]) == keys(recordings=[first, second], rom=False) == ["s", "o", "a", "p"]
    assert keys(recordings=[first, second], rom=True) == ["s", "o", "rom", "a", "p"]
    assert client.post("/api/report", json={"patient": "P2", "recordings": [first], "rom": "sometimes"}).status_code == 422


def test_a_number_that_is_none_is_refused_and_not_stored(client):
    # The body is read as Python reads JSON, which takes Infinity and NaN for numbers; neither can be a time or a score,
    # and neither could be written to the review file.
    rec = client.get("/api/patients/P2").json()["recordings"][0]["id"]
    url = f"/api/recordings/P2/{rec}/review"
    before = _workspace("P2", rec).review()
    for body in ('{"marks": [{"t": Infinity, "label": "x"}]}', '{"marks": [{"t": 1.0, "t_end": Infinity, "label": "x"}]}', '{"marks": [{"t": NaN, "label": "x"}]}',
                 '{"trial_start_s": Infinity}', '{"clinician_score": {"value": NaN, "unit": "s"}}', '{"clinician_score": {"value": Infinity, "unit": "s"}}'):
        response = client.put(url, content=body, headers={"Content-Type": "application/json"})
        assert response.status_code == 422, body
    assert _workspace("P2", rec).review() == before


def test_a_mark_may_span_time_and_carry_a_kind_and_a_plain_mark_is_stored_as_before(client):
    rec = client.get("/api/patients/P2").json()["recordings"][0]["id"]
    url = f"/api/recordings/P2/{rec}/review"
    marks = [{"t": 5.5, "label": "dropped a peg"}, {"t": 7.0, "t_end": 9.25, "label": "regrasped twice", "kind": "regrasp"},
             {"t": 12.0, "label": "looked away", "kind": "attention"}]
    saved = client.put(url, json={"marks": marks})
    assert saved.status_code == 200 and saved.json()["analysis_queued"] is False
    assert _workspace("P2", rec).review()["marks"] == marks
    assert client.get(f"/api/recordings/P2/{rec}").json()["review"]["marks"] == marks
    # A span follows the clock of the camera the timeline was drawn on, as the times of the trial do.
    assert "timeline_camera" not in saved.json()["review"]
    _store(_workspace("P2", rec), {**_result(_entry("P2", rec), "9HPT", 30.0), "calibration": {"reference": SIDE}, "review": {}})
    assert client.put(url, json={"marks": [{"t": 7.0, "t_end": 9.5, "label": "regrasped"}]}).json()["review"]["timeline_camera"] == SIDE
    for bad in ({"t": 7.0, "t_end": 7.0, "label": "x"}, {"t": 7.0, "t_end": 3.0, "label": "x"}, {"t": 7.0, "t_end": -1, "label": "x"},
                {"t": 7.0, "label": "x", "kind": "k" * 31}, {"t": 7.0, "label": "x", "color": "red"}):
        assert client.put(url, json={"marks": [bad]}).status_code == 422, bad
    # The note reports a span as one item, with its kind.
    client.put(url, json={"marks": marks})
    note = client.post("/api/report", json={"patient": "P2", "recordings": [rec]}).json()
    assert any("regrasped twice" in s["text"] and "7.0" in s["text"] and "9.2" in s["text"] for s in note["sentences"])


def test_marks_and_the_softwares_events_are_exported_as_json_and_as_a_table(client):
    rec = client.get("/api/patients/P2").json()["recordings"][0]["id"]
    ws = _workspace("P2", rec)
    result = _result(_entry("P2", rec), "9HPT", 30.0)
    result["calibration"] = {"reference": FRONT}
    result["task"]["trial"] = {"start": 2.5, "end": 32.5, "status": "completed"}
    result["task"]["events"] = [
        {"kind": "placed", "time": 6.2, "earliest": 6.0, "latest": 6.4, "site": 0, "hand": 0, "confidence": 0.93, "evidence": {}, "flags": [],
         "source": "detected"},
        {"kind": "placed", "time": 4.1, "earliest": 3.9, "latest": 4.3, "site": 4, "hand": 0, "confidence": 0.41,
         "evidence": {"counted": False, "why_not_counted": "the peg was lifted out again within a second"}, "flags": ["brief"], "source": "detected"}]
    _store(ws, result)
    client.put(f"/api/recordings/P2/{rec}/review", json={"marks": [{"t": 7.0, "t_end": 9.25, "label": "=SUM(A1) regrasped, twice", "kind": "regrasp"},
                                                                    {"t": 5.5, "label": "dropped a peg"}]})
    response = client.get(f"/api/recordings/P2/{rec}/marks.json")
    assert response.status_code == 200 and response.headers["content-disposition"].startswith('attachment; filename="marks_')
    export = response.json()
    assert (export["recording"], export["test"], export["hand"], export["timeline_camera"], export["events_current"]) == (rec, "9HPT", "right", FRONT, True)
    assert export["trial"] == {"start": 2.5, "end": 32.5, "status": "completed"}
    assert export["marks"] == [{"t": 5.5, "label": "dropped a peg"}, {"t": 7.0, "t_end": 9.25, "label": "=SUM(A1) regrasped, twice", "kind": "regrasp"}]
    assert [(e["kind"], e["time"], e["place"], e["counted"], e["why_not_counted"], e["confidence"]) for e in export["events"]] == [
        ("placed", 4.1, 5, False, "the peg was lifted out again within a second", 0.41), ("placed", 6.2, 1, True, "", 0.93)]

    table = client.get(f"/api/recordings/P2/{rec}/marks.csv")
    assert table.headers["content-type"] == "text/csv; charset=utf-8" and table.headers["content-disposition"].endswith('.csv"')
    import csv
    import io
    # Excel takes a table without a byte-order mark for the computer's own encoding and spoils accented letters.
    assert table.content.startswith(b"\xef\xbb\xbf") and table.content.count(b"\xef\xbb\xbf") == 1
    rows = list(csv.DictReader(io.StringIO(table.content.decode("utf-8-sig"))))
    assert list(rows[0]) == ["source", "kind", "time_s", "end_s", "label", "earliest_s", "latest_s", "place", "hand", "confidence", "counted",
                             "why_not_counted", "flags"]
    assert [(row["source"], row["kind"], row["time_s"], row["end_s"]) for row in rows] == [
        ("software", "placed", "4.1", ""), ("clinician", "", "5.5", ""), ("software", "placed", "6.2", ""), ("clinician", "regrasp", "7.0", "9.25")]
    assert (rows[0]["counted"], rows[0]["why_not_counted"], rows[0]["flags"], rows[0]["place"]) == (
        "no", "the peg was lifted out again within a second", "brief", "5")
    # What the clinician typed can never run as a formula in a spreadsheet.
    assert rows[3]["label"] == "'=SUM(A1) regrasped, twice"
    risky = ["=1+1", "+1", "-2+3", "@SUM(A1)", "  =HYPERLINK(\"http://example.com\")", "\t=1", "\n=1", "\r=1"]
    client.put(f"/api/recordings/P2/{rec}/review", json={"marks": [{"t": float(n), "label": label, "kind": label[:30]} for n, label in enumerate(risky)]
                                                         + [{"t": 20.0, "label": "5 pegs = half; a-b", "kind": "ok"}]})
    typed = [row for row in csv.DictReader(io.StringIO(client.get(f"/api/recordings/P2/{rec}/marks.csv").content.decode("utf-8-sig")))
             if row["source"] == "clinician"]
    assert [row["label"] for row in typed[:-1]] == ["'" + label for label in risky] and [row["kind"] for row in typed[:-1]] == ["'" + label[:30] for label in risky]
    assert (typed[-1]["label"], typed[-1]["kind"]) == ("5 pegs = half; a-b", "ok")  # a sign inside the text is no formula
    # An accented label comes through as typed, and the place is the number the app shows (from 1), in both files.
    client.put(f"/api/recordings/P2/{rec}/review", json={"marks": [{"t": 3.0, "label": "Poign\u00e9e l\u00e2ch\u00e9e"}]})
    accented = client.get(f"/api/recordings/P2/{rec}/marks.csv")
    assert "Poign\u00e9e l\u00e2ch\u00e9e".encode("utf-8") in accented.content
    in_table = [row["place"] for row in csv.DictReader(io.StringIO(accented.content.decode("utf-8-sig"))) if row["source"] == "software"]
    in_json = [str(event["place"]) for event in client.get(f"/api/recordings/P2/{rec}/marks.json").json()["events"]]
    assert in_table == in_json == ["5", "1"]
    # A recording not analyzed yet has its marks and no events; one that does not exist has neither.
    waiting = client.get("/api/patients/P10").json()["recordings"][0]["id"]
    empty = client.get(f"/api/recordings/P10/{waiting}/marks.json").json()
    assert (empty["marks"], empty["events"], empty["events_current"], empty["trial"]) == ([], [], False, None)
    assert client.get("/api/recordings/P2/nothing/marks.csv").status_code == 404
