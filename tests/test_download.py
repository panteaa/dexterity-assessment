"""Fetching the model files: only the tested files are kept, and nothing is fetched twice. No network is used."""

import hashlib
import io
import zipfile

import pytest

from ue_assess.pose import download
from ue_assess.pose.download import MODEL_FILES, ModelFile, download_models

PLAIN, PACKED = b"weights of the landmark model", b"weights of the keypoint network"


def zipped(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def model_file(name: str, url: str, content: bytes, member_suffix: str | None = None) -> ModelFile:
    return ModelFile(model="test", role=name, name=name, url=url, sha256=hashlib.sha256(content).hexdigest(),
                     megabytes=1.0, terms="test terms", member_suffix=member_suffix)


@pytest.fixture
def server(monkeypatch):
    """What each address serves, and the addresses asked for."""
    served: dict[str, bytes] = {}
    asked: list[str] = []

    class Response:
        def __init__(self, data):
            self.stream = io.BytesIO(data)
            self.headers = {"Content-Length": str(len(data))}

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

        def read(self, size=-1):
            return self.stream.read(size)

    def urlopen(url, timeout, context=None):
        asked.append(url)
        return Response(served[url])

    monkeypatch.setattr(download.urllib.request, "urlopen", urlopen)
    return served, asked


def quiet(*_):
    pass


def test_every_address_names_a_fixed_version_of_its_file():
    # A "latest" alias moves to the publisher's next file, which the checksum then refuses.
    assert all("/latest/" not in model.url for model in MODEL_FILES)


def test_files_other_than_the_tested_ones_are_refused_and_nothing_is_left(tmp_path, server):
    served, _ = server
    for model in MODEL_FILES:
        served[model.url] = b"not the model"
    assert download_models(tmp_path / "models", report=quiet) == [model.name for model in MODEL_FILES]
    assert list((tmp_path / "models").iterdir()) == []


def test_a_zip_member_that_is_not_the_tested_file_is_refused(tmp_path, server, monkeypatch):
    served, _ = server
    monkeypatch.setattr(download, "MODEL_FILES", (model_file("model.onnx", "https://example.org/a.zip", PACKED, "end2end.onnx"),))
    served["https://example.org/a.zip"] = zipped({"x/end2end.onnx": b"other weights"})
    assert download_models(tmp_path / "models", report=quiet) == ["model.onnx"]
    assert list((tmp_path / "models").iterdir()) == []


def test_an_archive_without_the_member_is_reported(tmp_path, server, monkeypatch):
    served, _ = server
    monkeypatch.setattr(download, "MODEL_FILES", (model_file("model.onnx", "https://example.org/a.zip", PACKED, "end2end.onnx"),))
    served["https://example.org/a.zip"] = zipped({"x/readme.txt": b"read me"})
    assert download_models(tmp_path / "models", report=quiet) == ["model.onnx"]
    assert list((tmp_path / "models").iterdir()) == []


def test_the_tested_files_are_kept_a_damaged_one_fetched_again_and_none_twice(tmp_path, server, monkeypatch):
    served, asked = server
    monkeypatch.setattr(download, "MODEL_FILES", (
        model_file("landmarks.task", "https://example.org/landmarks.task", PLAIN),
        model_file("keypoints.onnx", "https://example.org/keypoints.zip", PACKED, "end2end.onnx"),
    ))
    served["https://example.org/landmarks.task"] = PLAIN
    served["https://example.org/keypoints.zip"] = zipped({"x/readme.txt": b"read me", "x/end2end.onnx": PACKED})
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "landmarks.task").write_bytes(b"damaged")

    assert download_models(tmp_path / "models", report=quiet) == []
    assert (tmp_path / "models" / "landmarks.task").read_bytes() == PLAIN
    assert (tmp_path / "models" / "keypoints.onnx").read_bytes() == PACKED
    assert sorted(p.name for p in (tmp_path / "models").iterdir()) == ["keypoints.onnx", "landmarks.task"]

    del asked[:]
    assert download_models(tmp_path / "models", report=quiet) == []
    assert asked == []
