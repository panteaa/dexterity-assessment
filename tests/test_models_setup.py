"""The set-up page's model files: their state, the download with its progress, and copying them from a folder.

A server on this computer stands in for the publishers' servers, so the real download code runs without any other
network access.
"""

import hashlib
import io
import json
import ssl
import sys
import threading
import time
import types
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from ue_assess.config import load_settings
from ue_assess.pose import download
from ue_assess.pose.download import ModelFile
from ue_assess.server import app as server_app

LANDMARKS, KEYPOINTS = b"landmark model " * 4000, b"keypoint network " * 20000
# The address a browser on this computer uses; the server refuses any other.
BASE = "http://127.0.0.1:8000"


def files_in(folder) -> list[str]:
    """The files in a folder, without the "._" files macOS adds on drives formatted exFAT."""
    return sorted(p.name for p in folder.iterdir() if not p.name.startswith("._"))


def zipped(name: str, data: bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, data)
    return buffer.getvalue()


class Publisher(BaseHTTPRequestHandler):
    """Serves ``files`` by path, in pieces, saying how long each is."""

    files: dict[str, bytes] = {}

    def do_GET(self):
        data = self.files.get(self.path)
        if data is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        for start in range(0, len(data), 1 << 14):
            self.wfile.write(data[start:start + (1 << 14)])

    def log_message(self, *args):
        pass


@pytest.fixture
def publisher(monkeypatch):
    """A stand-in publisher with two model files: a plain one and one inside a zip archive."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), Publisher)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    files = (ModelFile("mediapipe", "landmarks", "landmarks.task", f"{base}/landmarks.task", hashlib.sha256(LANDMARKS).hexdigest(),
                       0.06, "Landmarks, test terms."),
             ModelFile("rtmpose", "keypoints", "keypoints.onnx", f"{base}/keypoints.zip", hashlib.sha256(KEYPOINTS).hexdigest(),
                       0.34, "Keypoints, test terms.", member_suffix="end2end.onnx"))
    Publisher.files = {"/landmarks.task": LANDMARKS, "/keypoints.zip": zipped("x/end2end.onnx", KEYPOINTS)}
    monkeypatch.setattr(download, "MODEL_FILES", files)
    monkeypatch.setattr(server_app, "MODEL_FILES", files)
    yield files
    server.shutdown()
    server.server_close()


@pytest.fixture
def client():
    with TestClient(server_app.create_app(), base_url=BASE) as client:
        yield client


def follow(client: TestClient) -> tuple[dict, list[float]]:
    """The models state once the download is over, and the fractions seen on the way."""
    seen, deadline = [], time.monotonic() + 30
    while True:
        state = client.get("/api/models").json()
        seen.append(state["download"]["fraction"])
        if state["download"]["state"] != "running":
            return state, seen
        assert time.monotonic() < deadline, "the download never ended"
        time.sleep(0.01)


def test_the_model_files_are_downloaded_with_their_progress_and_checked(publisher, client):
    models = load_settings().models
    before = client.get("/api/models").json()
    assert before["missing"] == ["landmarks.task", "keypoints.onnx"] and before["folder"] == str(models)
    assert [f["present"] for f in before["files"]] == [False, False] and before["download"]["state"] == "idle"
    assert client.get("/api/system").json()["models_missing"] == ["landmarks.task", "keypoints.onnx"]

    assert client.post("/api/models/download").status_code == 200
    after, seen = follow(client)
    assert after["download"]["state"] == "done" and after["download"]["problems"] == [] and after["missing"] == []
    assert seen == sorted(seen) and seen[-1] == 1.0
    assert (models / "landmarks.task").read_bytes() == LANDMARKS and (models / "keypoints.onnx").read_bytes() == KEYPOINTS
    assert files_in(models) == ["keypoints.onnx", "landmarks.task"]
    assert client.get("/api/system").json()["models_missing"] == []


def test_a_file_that_is_not_the_tested_one_is_not_kept_and_the_page_is_told_why(publisher, client):
    Publisher.files["/landmarks.task"] = b"another file"
    del Publisher.files["/keypoints.zip"]
    client.post("/api/models/download")
    after, _ = follow(client)
    assert after["download"]["state"] == "failed" and after["missing"] == ["landmarks.task", "keypoints.onnx"]
    landmarks, keypoints = after["download"]["problems"]
    assert landmarks.startswith("landmarks.task: ") and "checksum differs" in landmarks
    assert keypoints.startswith("keypoints.onnx: ") and "could not be fetched" in keypoints and "internet" in keypoints
    assert not load_settings().models.exists() or files_in(load_settings().models) == []


def test_only_one_download_runs_at_a_time(publisher, client, monkeypatch):
    release = threading.Event()
    real = download.fetch

    def slow(model, on_bytes=None):
        release.wait(10)
        return real(model, on_bytes)

    monkeypatch.setattr(download, "fetch", slow)
    assert client.post("/api/models/download").status_code == 200
    assert client.post("/api/models/download").status_code == 409
    # Copying into the folder being downloaded into would mix the two.
    assert client.post("/api/models/copy", json={"folder": "/somewhere"}).status_code == 409
    release.set()
    assert follow(client)[0]["download"]["state"] == "done"


def test_the_files_can_be_copied_from_a_folder_and_only_the_tested_ones_are(publisher, client, tmp_path):
    stick = tmp_path / "USB stick" / "models"
    stick.mkdir(parents=True)
    (stick / "landmarks.task").write_bytes(LANDMARKS)
    (stick / "keypoints.onnx").write_bytes(b"damaged")
    refused = client.post("/api/models/copy", json={"folder": str(stick)})
    assert refused.status_code == 422 and "keypoints.onnx" in refused.json()["detail"] and "checksum differs" in refused.json()["detail"]
    # The good file was copied; the damaged one was not.
    models = load_settings().models
    assert (models / "landmarks.task").read_bytes() == LANDMARKS and not (models / "keypoints.onnx").exists()
    (stick / "keypoints.onnx").write_bytes(KEYPOINTS)
    copied = client.post("/api/models/copy", json={"folder": str(stick)})
    assert copied.status_code == 200 and copied.json()["missing"] == []
    assert files_in(models) == ["keypoints.onnx", "landmarks.task"]
    # Copying from the models folder itself changes nothing.
    assert client.post("/api/models/copy", json={"folder": str(models)}).status_code == 200


def test_the_download_reports_how_much_of_a_file_has_arrived(publisher):
    seen = []
    assert download.fetch(publisher[1], on_bytes=lambda received, total: seen.append((received, total))) == KEYPOINTS
    size = len(Publisher.files["/keypoints.zip"])
    assert size > download.CHUNK_BYTES and len(seen) >= 2
    assert seen[-1] == (size, size) and all(a < b for (a, _), (b, _) in zip(seen, seen[1:]))


def test_a_copy_that_comes_out_different_from_its_source_is_not_kept(publisher, client, tmp_path, monkeypatch):
    stick = tmp_path / "stick"
    stick.mkdir()
    (stick / "landmarks.task").write_bytes(LANDMARKS)
    (stick / "keypoints.onnx").write_bytes(KEYPOINTS)

    def cut_short(source, target):  # as a stick pulled out during the copy
        target.write_bytes(source.read_bytes()[:1000])

    monkeypatch.setattr(download.shutil, "copyfile", cut_short)
    refused = client.post("/api/models/copy", json={"folder": str(stick)})
    assert refused.status_code == 422 and "landmarks.task could not be copied" in refused.json()["detail"]
    models = load_settings().models
    assert files_in(models) == []


def test_a_model_file_that_cannot_be_read_is_reported_and_nothing_is_left_waiting(publisher, client, tmp_path, monkeypatch):
    real = download.is_tested_file

    def unreadable(path, model):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(download, "is_tested_file", unreadable)
    client.post("/api/models/download")
    after, _ = follow(client)
    assert after["download"]["state"] == "failed" and len(after["download"]["problems"]) == 2
    assert all("Permission denied" in problem for problem in after["download"]["problems"])
    stick = tmp_path / "stick"
    stick.mkdir()
    refused = client.post("/api/models/copy", json={"folder": str(stick)})
    assert refused.status_code == 422 and "could not be read" in refused.json()["detail"]
    # Anything else that goes wrong ends the download too, rather than leaving the page waiting.
    monkeypatch.setattr(download, "is_tested_file", lambda path, model: 1 / 0)
    client.post("/api/models/download")
    after, _ = follow(client)
    assert after["download"]["state"] == "failed" and "ZeroDivisionError" in after["download"]["problems"][-1]
    monkeypatch.setattr(download, "is_tested_file", real)
    assert client.post("/api/models/download").status_code == 200
    assert follow(client)[0]["download"]["state"] == "done"


def test_while_files_are_copied_another_copy_and_a_download_are_refused(publisher, client, tmp_path, monkeypatch):
    stick = tmp_path / "stick"
    stick.mkdir()
    (stick / "landmarks.task").write_bytes(LANDMARKS)
    (stick / "keypoints.onnx").write_bytes(KEYPOINTS)
    entered, release, answers = threading.Event(), threading.Event(), {}
    real = server_app.copy_models

    def slow(source, folder, models):  # a slow USB stick
        entered.set()
        release.wait(10)
        return real(source, folder, models)

    monkeypatch.setattr(server_app, "copy_models", slow)
    first = threading.Thread(target=lambda: answers.update(first=client.post("/api/models/copy", json={"folder": str(stick)})))
    first.start()
    try:
        assert entered.wait(10)
        again = client.post("/api/models/copy", json={"folder": str(stick)})
        assert again.status_code == 409 and "being copied" in again.json()["detail"]
        assert client.post("/api/models/download").status_code == 409
    finally:
        release.set()
        first.join(20)
    assert answers["first"].status_code == 200 and answers["first"].json()["missing"] == []


def test_a_folder_that_is_not_there_or_not_a_full_path_is_refused_in_a_sentence(publisher, client, tmp_path):
    for folder, said in ((str(tmp_path / "unplugged"), "plug it in"), ("models", "full path"), (str(tmp_path), "is not in")):
        refused = client.post("/api/models/copy", json={"folder": folder})
        assert refused.status_code == 422 and said in refused.json()["detail"], folder


def test_only_the_files_of_the_hand_models_in_use_are_asked_for(publisher, client, tmp_path):
    settings = client.get("/api/settings").json()
    assert client.put("/api/settings", json={**settings, "use_second_hand_model": False}).status_code == 200
    assert client.get("/api/models").json()["missing"] == ["landmarks.task"]
    stick = tmp_path / "stick"
    stick.mkdir()
    (stick / "landmarks.task").write_bytes(LANDMARKS)
    assert client.post("/api/models/copy", json={"folder": str(stick)}).json()["missing"] == []


def test_quitting_from_the_page_is_offered_only_where_the_launcher_runs_the_server():
    with TestClient(server_app.create_app(), base_url=BASE) as plain:
        assert plain.get("/api/system").json()["can_quit"] is False
        assert plain.post("/api/quit").status_code != 200
    asked = []
    with TestClient(server_app.create_app(on_quit=lambda: asked.append(True)), base_url=BASE) as launched:
        assert launched.get("/api/system").json()["can_quit"] is True
        assert launched.get("/api/app").json()["name"] == "Dexterity Assessment"
        assert launched.post("/api/quit").json() == {"quitting": True}
        # Another site's page cannot make the browser stop the app.
        assert launched.post("/api/quit", headers={"Origin": "https://elsewhere.example"}).status_code == 403
    assert asked == [True]


def test_downloads_use_the_operating_systems_certificates_where_truststore_is_installed(monkeypatch):
    monkeypatch.setitem(sys.modules, "truststore", None)  # not installed
    assert download._tls_context() is None
    made = []
    fake = types.SimpleNamespace(SSLContext=lambda protocol: made.append(protocol) or "system store")
    monkeypatch.setitem(sys.modules, "truststore", fake)
    assert download._tls_context() == "system store" and made == [ssl.PROTOCOL_TLS_CLIENT]
