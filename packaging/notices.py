"""Write THIRD-PARTY-NOTICES.txt for a build: the third-party software inside the app, with its licenses.

dexterity_assessment.spec calls ``write`` with every file PyInstaller collected. Each
file is traced to the installed Python package that holds it (from the package's
RECORD), so the list covers what the app contains, not whatever happens to be installed.
For each package the notice shows the license its metadata declares and the license
files it ships, and nothing more. The ffmpeg program from imageio-ffmpeg is
described by what it reports about itself (``ffmpeg -version`` and ``ffmpeg -L``).

``write`` returns what it could not determine (a package that declares no license, a
library no package owns). build.py prints these so the owner can look into them.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import os
import platform
import subprocess
import sys
from collections.abc import Iterable
from importlib import metadata
from pathlib import Path

APP_NAME = "Dexterity Assessment"
NOTICES = "THIRD-PARTY-NOTICES.txt"
LICENSE_NAMES = ("license", "licence", "copying", "notice", "thirdpartynotices", "third-party-notices")
RULE = "=" * 79


def _norm(path: str | os.PathLike) -> str:
    return os.path.normcase(os.path.normpath(os.path.realpath(path)))


def _owners() -> dict[str, list[tuple[metadata.Distribution, str | None]]]:
    """Map each installed file's normalized path to the packages whose RECORD lists it, with the hash each RECORD has for it."""
    owners: dict[str, list[tuple[metadata.Distribution, str | None]]] = {}
    seen = set()
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if not name or name.lower() in seen or not dist.files:
            continue
        seen.add(name.lower())
        root = os.path.realpath(dist.locate_file(""))
        for file in dist.files:
            digest = file.hash.value if file.hash is not None and file.hash.mode == "sha256" else None
            owners.setdefault(os.path.normcase(os.path.normpath(os.path.join(root, file))), []).append((dist, digest))
    return owners


def _owners_of(path: str, owners: dict) -> list[metadata.Distribution]:
    """The package a collected file came from. Two packages can install the same file (opencv-python and
    opencv-contrib-python both fill cv2/); the one whose RECORD has the file's hash put it there. If no
    hash matches, all of them are returned."""
    candidates = owners.get(path, [])
    if len(candidates) > 1:
        digest = base64.urlsafe_b64encode(hashlib.sha256(Path(path).read_bytes()).digest()).rstrip(b"=").decode()
        matching = [dist for dist, recorded in candidates if recorded == digest]
        if matching:
            return matching
    return [dist for dist, _ in candidates]


def _declared(dist: metadata.Distribution) -> str:
    """The license as the package's metadata names it."""
    meta = dist.metadata
    expression = meta.get("License-Expression")
    text = (meta.get("License") or "").strip()
    classifiers = [c.split("::")[-1].strip() for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
    named = expression or (text if text and "\n" not in text and len(text) <= 80 else "")
    if not named and text:
        named = "stated in full in its metadata (below)"
    if classifiers and (not named or not any(c.lower() in named.lower() for c in classifiers)):
        named = f"{named}; classifier: {', '.join(classifiers)}" if named else f"classifier: {', '.join(classifiers)}"
    return named


def _source(dist: metadata.Distribution) -> str:
    meta = dist.metadata
    urls = {}
    for entry in meta.get_all("Project-URL") or []:
        label, _, url = entry.partition(",")
        urls[label.strip().lower()] = url.strip()
    for label in ("source", "source code", "repository", "code", "homepage", "home"):
        if label in urls:
            return urls[label]
    return meta.get("Home-page") or f"https://pypi.org/project/{meta['Name']}/{dist.version}/"


def _license_files(dist: metadata.Distribution) -> list[tuple[str, str]]:
    """(name, text) of the license files the package ships: those its metadata names and those in its .dist-info
    folder, else, for a package whose metadata names none, files named like a license among its own files."""
    files = [f for f in dist.files or [] if not str(f).endswith((".py", ".pyc", ".pyi"))]
    named = set(dist.metadata.get_all("License-File") or [])
    chosen = [f for f in files if ".dist-info" in str(f) and (
        "licenses" in f.parts or f.name.lower().startswith(LICENSE_NAMES) or any(str(f).endswith(n) for n in named))]
    if not chosen:
        chosen = [f for f in files if f.name.lower().replace("_", "-").startswith(LICENSE_NAMES)]
    texts = []
    for file in sorted(set(chosen), key=str):
        try:
            texts.append((str(file), Path(dist.locate_file(file)).read_text(encoding="utf-8", errors="replace").strip()))
        except OSError:
            continue
    return texts


def _ffmpeg(executable: str) -> tuple[str, str]:
    """What the ffmpeg program says about its version and build, and about its license."""

    def ask(option: str) -> str:
        try:
            return subprocess.run([executable, "-hide_banner", option], capture_output=True, text=True, timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError) as exc:
            return f"(could not run it: {exc})"

    version = ask("-version").splitlines()
    return "\n".join(line for line in version if line.startswith(("ffmpeg version", "built with", "configuration"))), ask("-L")


def _indent(text: str, by: str = "    ") -> str:
    return "\n".join(by + line if line else "" for line in text.splitlines())


def _python_license() -> Path | None:
    base = Path(sys.base_prefix)
    for path in (base / "LICENSE.txt", base / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "LICENSE.txt"):
        if path.is_file():
            return path
    return None


def _is_library(path: str) -> bool:
    name = os.path.basename(path)
    return name.endswith((".so", ".dylib", ".dll", ".pyd")) or ".so." in name or name == "Python"


def _shown(path: str) -> str:
    """A library's path for the notice, with the home folder of whoever ran the build replaced by ~."""
    home = str(Path.home())
    return "~" + path[len(home):] if path.startswith(home) else path


def write(out: Path, sources: Iterable[str], project: Path, version: str) -> list[str]:
    """Write the notices for a build whose collected files came from ``sources``; returns the problems a person should look at."""
    owners = _owners()
    project_root, python_root, environment = _norm(project) + os.sep, _norm(sys.base_prefix) + os.sep, _norm(sys.prefix) + os.sep
    bundled: dict[str, metadata.Distribution] = {}
    python_libraries, other_libraries, ffmpeg = set(), set(), None
    for source in sources:
        if not source or not os.path.exists(source):
            continue
        path = _norm(source)
        dists = _owners_of(path, owners)
        for dist in dists:
            if dist.metadata["Name"].lower() != "ue-assess":
                bundled.setdefault(dist.metadata["Name"].lower(), dist)
            if dist.metadata["Name"].lower() == "imageio-ffmpeg" and Path(source).name.startswith("ffmpeg"):
                ffmpeg = (source, dist)
        # The project's own files need no notice. A build environment inside the project folder is not the project's own.
        own = path.startswith(project_root) and not path.startswith(environment)
        if not dists and not own and _is_library(path):
            if not path.startswith(python_root):
                other_libraries.add(_shown(os.path.realpath(source)))
            # The standard library's extension modules are part of Python and are not listed.
            # The interpreter and the libraries that came with it (OpenSSL, SQLite and others) are.
            elif "lib-dynload" not in path and not path.endswith(".pyd"):
                python_libraries.add(os.path.relpath(path, python_root))
    # PyInstaller's loader is the app's executable, even though no file of the PyInstaller package is collected.
    with_pyinstaller = {**bundled}
    try:
        with_pyinstaller.setdefault("pyinstaller", metadata.distribution("pyinstaller"))
    except metadata.PackageNotFoundError:
        pass
    packages = sorted(with_pyinstaller.values(), key=lambda d: d.metadata["Name"].lower())

    problems = []
    system = {"darwin": "macOS", "win32": "Windows"}.get(sys.platform, sys.platform)
    today = datetime.date.today()
    lines = [
        f"Third-party software in {APP_NAME} {version} for {system}",
        "",
        f"{APP_NAME} is under the MIT License, in the file LICENSE beside this one. The",
        "app holds the software listed below, which keeps its own license. For each Python",
        "package this file gives the license its metadata declares and the license files",
        "it ships, as they are; it does not interpret them. The hand models are not part of",
        "the app: it downloads them from their publishers, and they keep their own licenses.",
        f"Made by packaging/notices.py when the app was built, on {today:%b} {today.day}, {today.year}.",
        "",
        "1. Python packages",
        "2. The ffmpeg program",
        f"3. Python {platform.python_version()}",
        *(["4. Other libraries"] if other_libraries else []),
        f"{5 if other_libraries else 4}. License texts of the Python packages",
        "",
        RULE,
        "1. Python packages",
        RULE,
        "",
    ]
    for dist in packages:
        declared = _declared(dist)
        if not declared:
            declared = "not declared in its metadata"
            problems.append(f"{dist.metadata['Name']} {dist.version}: its metadata declares no license")
        lines += [f"{dist.metadata['Name']} {dist.version}", f"    License: {declared}", f"    Source: {_source(dist)}"]
        if dist.metadata["Name"].lower() == "pyinstaller":
            lines.append("    Its loader is the app's executable.")
        lines.append("")

    lines += [RULE, "2. The ffmpeg program", RULE, ""]
    if ffmpeg is None:
        lines += ["Not found in this build.", ""]
        problems.append("the ffmpeg program of imageio-ffmpeg is not among the collected files")
    else:
        source, dist = ffmpeg
        about, license_text = _ffmpeg(source)
        lines += [
            f"The file imageio_ffmpeg/binaries/{Path(source).name}, which came with the imageio-ffmpeg",
            f"package {dist.version} ({_source(dist)}). The app runs it as a separate program to",
            "encode the preview videos.",
            "",
            "Its version and build configuration, as it reports them (ffmpeg -version):",
            "",
            _indent(about),
            "",
            "Its license, as it states it (ffmpeg -L):",
            "",
            _indent(license_text),
            "",
            "FFmpeg's source code: https://ffmpeg.org/download.html. Where imageio-ffmpeg gets",
            f"its builds of ffmpeg: {_source(dist)}.",
            "",
        ]
        if "--enable-gpl" in about or "General Public License" in license_text:
            problems.append(f"the bundled ffmpeg ({Path(source).name}) is built with --enable-gpl and states the GNU GPL as its "
                            "license; what that asks of a distributor is for the owner to decide")

    lines += [RULE, f"3. Python {platform.python_version()}", RULE, ""]
    python_license = _python_license()
    if python_libraries:
        lines += ["Files of the Python installation the app was built with, other than its standard library", "modules:", ""]
        lines += [f"    {name}" for name in sorted(python_libraries)] + [""]
    if python_license is None:
        lines += ["The license file of this Python installation was not found.", ""]
        problems.append(f"no LICENSE.txt found in {sys.base_prefix}")
    else:
        lines += [f"Its license file ({python_license.name}), as shipped with it:", "", _indent(python_license.read_text(encoding="utf-8", errors="replace").strip()), ""]

    section = 4
    if other_libraries:
        lines += [RULE, "4. Other libraries", RULE, "",
                  "Libraries the build collected because the program needs them, which no Python",
                  "package holds. Their licenses were not read from any metadata:", ""]
        lines += [f"    {name}" for name in sorted(other_libraries)] + [""]
        problems.append(f"{len(other_libraries)} collected libraries belong to no Python package; their licenses are not "
                        f"recorded: {', '.join(sorted(Path(p).name for p in other_libraries))}")
        section = 5

    lines += [RULE, f"{section}. License texts of the Python packages", RULE, ""]
    for dist in packages:
        name = f"{dist.metadata['Name']} {dist.version}"
        texts = _license_files(dist)
        full = (dist.metadata.get("License") or "").strip()
        if "\n" in full or len(full) > 80:
            texts.insert(0, ("License field of its metadata", full))
        lines += ["-" * 79, name, "-" * 79, ""]
        if not texts:
            lines += ["The package ships no license file.", ""]
            problems.append(f"{name}: no license text in the package, only the name of its license")
        for file, text in texts:
            lines += [f"[{file}]", "", text, ""]

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return problems
