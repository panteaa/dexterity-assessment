"""Fetch the hand model files.

The model files are not part of this repository: they belong to their publishers and
come under their own terms, listed below. This module downloads them from the
publishers' servers into the models folder and checks each against a known SHA-256,
so that everyone runs exactly the files the software was tested with. For a computer
without internet, ``copy_models`` takes them from a folder instead (another
computer's models folder, a USB stick), with the same check.

This is the only part of the software that contacts the internet, and it runs only
when asked to: with ``python -m ue_assess download-models``, or with the download
button on the app's set-up page (``ModelFetch``).
"""

from __future__ import annotations

import hashlib
import io
import shutil
import ssl
import threading
import urllib.request
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelFile:
    model: str  # the hand model that uses it: "mediapipe" or "rtmpose"
    role: str  # its part in that model
    name: str  # file name in the models folder
    url: str
    sha256: str
    megabytes: float
    terms: str
    # For a zip archive, the member to take out of it.
    member_suffix: str | None = None


# Each address names one version of a file, never a "latest" alias that the
# publisher moves to newer files, which would no longer match the checksum.
MODEL_FILES = (
    ModelFile(
        model="mediapipe", role="landmarks",
        name="hand_landmarker.task",
        url="https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        sha256="fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
        megabytes=7.8,
        terms="MediaPipe Hand Landmarker, Google, Apache License 2.0.",
    ),
    ModelFile(
        model="rtmpose", role="detector",
        name="rtmdet_nano_8xb32-300e_hand-267f9c8f.onnx",
        url="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmdet_nano_8xb32-300e_hand-267f9c8f.zip",
        sha256="568d3ea97a5b142488366b67e036b6a5cb0a1fef9087a710cb8e66b6979fbac2",
        megabytes=4.0,
        terms="RTMDet-nano hand detector, OpenMMLab (MMPose project), code under Apache License 2.0.",
        member_suffix="end2end.onnx",
    ),
    ModelFile(
        model="rtmpose", role="keypoints",
        name="rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.onnx",
        url="https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-hand5_pt-aic-coco_210e-256x256-74fb594_20230320.zip",
        sha256="39e858936bca0f94c09847d4e70b68a51d6c0adac61f36b457fcadb54621cd29",
        megabytes=55.1,
        terms=(
            "RTMPose-m hand keypoints, OpenMMLab (MMPose project), code under Apache License 2.0. The weights were "
            "trained on five hand datasets, some of which restrict use to research; check their terms before any "
            "commercial use."
        ),
        member_suffix="end2end.onnx",
    ),
)

# How much of a download is read at a time; progress is reported after each piece.
CHUNK_BYTES = 1 << 18


class DownloadFailed(Exception):
    """A model file could not be fetched or was not the tested one. The message completes "<file name>: ..."."""


def file_name(model: str, role: str) -> str:
    """Name of the file that plays ``role`` in ``model``."""
    return next(f.name for f in MODEL_FILES if f.model == model and f.role == role)


def missing_model_files(models_folder: Path, models: tuple[str, ...]) -> list[str]:
    """Files of the named hand models that are not in the models folder. A file that is there is not checked here."""
    return [f.name for f in MODEL_FILES if f.model in models and not (models_folder / f.name).is_file()]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def is_tested_file(path: Path, model: ModelFile) -> bool:
    """Whether ``path`` holds exactly the file the software was tested with."""
    return path.is_file() and sha256_of(path) == model.sha256


def _tls_context() -> ssl.SSLContext | None:
    """The operating system's certificate store, where the truststore package is installed (the built app has it).

    A hospital network that inspects encrypted traffic signs it with its own
    certificate, which the operating system trusts and Python's own list does not. The
    built app also cannot rely on the certificate file of the computer it was built on.
    Without truststore, Python's default applies.
    """
    try:
        import truststore
    except ImportError:
        return None
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def _host(model: ModelFile) -> str:
    return model.url.split("/")[2]


def fetch(model: ModelFile, on_bytes: Callable[[int, int], None] | None = None) -> bytes:
    """The tested file, downloaded from its publisher. ``on_bytes(received, total)`` reports progress; total is 0
    when the server does not say. Raises DownloadFailed."""
    try:
        with urllib.request.urlopen(model.url, timeout=60, context=_tls_context()) as response:
            total = int(response.headers.get("Content-Length") or 0)
            pieces, received = [], 0
            while piece := response.read(CHUNK_BYTES):
                pieces.append(piece)
                received += len(piece)
                if on_bytes:
                    on_bytes(received, total)
    except (OSError, ValueError) as exc:
        raise DownloadFailed(f"it could not be fetched from {_host(model)} ({exc}). Check that this computer is connected "
                             "to the internet, or copy the files from another computer.") from exc
    data = b"".join(pieces)
    if model.member_suffix:
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                member = next(n for n in archive.namelist() if n.endswith(model.member_suffix))
                data = archive.read(member)
        except StopIteration:
            raise DownloadFailed(f"the archive from {_host(model)} does not hold the model file.") from None
        except (zipfile.BadZipFile, OSError, ValueError) as exc:
            raise DownloadFailed(f"what {_host(model)} sent is not a readable archive ({exc}).") from exc
    if hashlib.sha256(data).hexdigest() != model.sha256:
        raise DownloadFailed(
            "the downloaded file is not the one this software was tested with (its SHA-256 checksum differs), so it was "
            "not saved. The publisher may have replaced the file at this address; copy the tested file from another "
            "installation instead.")
    return data


def _save(data: bytes, target: Path) -> None:
    """Write a whole file or nothing: a file cut off by a full disk is never left under the model's name."""
    tmp = target.with_name(target.name + ".part")
    try:
        tmp.write_bytes(data)
        tmp.replace(target)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise DownloadFailed(f"it could not be saved in {target.parent} ({exc}).") from exc


def download_models(models_folder: Path, report=print) -> list[str]:
    """Download whatever is missing or damaged. Returns the names that failed."""
    models_folder.mkdir(parents=True, exist_ok=True)
    failed = []
    for model in MODEL_FILES:
        target = models_folder / model.name
        if is_tested_file(target, model):
            report(f"{model.name}: already there")
            continue
        report(f"{model.name}: downloading {model.megabytes:.0f} MB from {_host(model)}\n   {model.terms}")
        try:
            _save(fetch(model), target)
        except DownloadFailed as exc:
            report(f"   failed: {exc}")
            failed.append(model.name)
    return failed


def copy_models(source: Path, models_folder: Path, models: tuple[str, ...]) -> list[str]:
    """Copy the files of the named hand models from ``source`` into the models folder, for a computer without
    internet. Only the tested files are copied. Returns what could not be done, in sentences; empty when every file
    is now in the models folder."""
    if not source.is_dir():
        return [f"{source} is not a folder this computer can read. If it is on a USB stick or another drive, plug it in."]
    try:
        models_folder.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return [f"The models folder {models_folder} cannot be made ({exc})."]
    problems = []
    for model in (f for f in MODEL_FILES if f.model in models):
        target, found = models_folder / model.name, source / model.name
        try:
            if is_tested_file(target, model):
                continue
            if not found.is_file():
                problems.append(f"{model.name} is not in {source}.")
                continue
            tested = sha256_of(found) == model.sha256
        except OSError as exc:
            # A file that cannot be read: a drive pulled out, or a folder this program may not read.
            problems.append(f"{model.name} could not be read ({exc}).")
            continue
        if not tested:
            problems.append(f"{model.name} in {source} is not the file this software was tested with (its SHA-256 "
                            "checksum differs), so it was not copied.")
            continue
        tmp = target.with_name(target.name + ".part")
        try:
            shutil.copyfile(found, tmp)
            # Checked again as written: a stick pulled out during the copy leaves a shorter file.
            if sha256_of(tmp) != model.sha256:
                raise OSError("the copy differs from the file it was copied from")
            tmp.replace(target)
        except OSError as exc:
            tmp.unlink(missing_ok=True)
            problems.append(f"{model.name} could not be copied into {models_folder} ({exc}).")
    return problems


class ModelFetch:
    """The download started from the app's set-up page: one at a time, in the background, with its progress.

    ``snapshot()`` is what the page shows: ``state`` (idle, running, done or failed),
    ``fraction`` of the whole download, the ``file`` being fetched with its ``index``
    and the ``count`` of files, and in ``problems`` a sentence for each file that
    failed. Files already in the models folder, checked by their checksum, are not
    fetched again.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict = {"state": "idle", "fraction": 0.0, "file": None, "index": 0, "count": 0, "problems": []}

    def snapshot(self) -> dict:
        with self._lock:
            return {**self._state, "problems": list(self._state["problems"])}

    def start(self, models_folder: Path, models: tuple[str, ...]) -> bool:
        """Begin downloading the files of the named hand models; False if a download is already under way."""
        wanted = [f for f in MODEL_FILES if f.model in models]
        with self._lock:
            if self._state["state"] == "running":
                return False
            self._state = {"state": "running", "fraction": 0.0, "file": None, "index": 0, "count": len(wanted), "problems": []}
        threading.Thread(target=self._run, args=(models_folder, wanted), name="model download", daemon=True).start()
        return True

    def _update(self, **changes) -> None:
        with self._lock:
            self._state.update(changes)

    def _run(self, models_folder: Path, wanted: list[ModelFile]) -> None:
        try:
            self._fetch_all(models_folder, wanted)
        except Exception as exc:  # the page must never wait for a download that has stopped
            self._update(state="failed", file=None,
                         problems=[*self.snapshot()["problems"], f"The download stopped: {type(exc).__name__}: {exc}"])

    def _fetch_all(self, models_folder: Path, wanted: list[ModelFile]) -> None:
        # Each file is weighted by its size; progress within a file uses the total the server reports.
        total = sum(f.megabytes for f in wanted) or 1.0
        done, problems = 0.0, []
        try:
            models_folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self._update(state="failed", problems=[f"The models folder {models_folder} cannot be made ({exc})."])
            return
        for index, model in enumerate(wanted, start=1):
            self._update(file=model.name, index=index)
            target = models_folder / model.name

            def on_bytes(received: int, size: int, before: float = done, model: ModelFile = model) -> None:
                share = min(1.0, received / size) if size else 0.0
                self._update(fraction=(before + share * model.megabytes) / total)

            try:
                if not is_tested_file(target, model):
                    _save(fetch(model, on_bytes), target)
            except DownloadFailed as exc:
                problems.append(f"{model.name}: {exc}")
            except OSError as exc:
                # The file already in the models folder cannot be read to be checked.
                problems.append(f"{model.name}: it could not be read in {models_folder} ({exc}).")
            done += model.megabytes
            self._update(fraction=done / total, problems=list(problems))
        self._update(state="failed" if problems else "done", file=None)
