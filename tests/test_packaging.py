"""The package's published requirements agree with the versions it was tested with, and the build installs those."""

import platform
import tomllib
from importlib import metadata
from pathlib import Path

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
PINNED = dict(line.split("==") for line in (ROOT / "requirements.txt").read_text().splitlines() if "==" in line and not line.startswith("#"))


def test_no_python_is_admitted_that_a_tested_dependency_cannot_run_on():
    declared = SpecifierSet(PROJECT["requires-python"])
    oldest = min(Version(spec.version) for spec in declared if spec.operator == ">=")
    assert platform.python_version() in declared
    for name, version in PINNED.items():
        if metadata.version(name) != version:
            continue  # only installed releases say which Python they need
        needs = metadata.metadata(name).get("Requires-Python")
        assert needs is None or oldest in SpecifierSet(needs), f"{name} {version} needs Python {needs}"


def test_every_dependency_is_pinned_within_its_published_bounds():
    for line in PROJECT["dependencies"] + PROJECT["optional-dependencies"]["dev"]:
        requirement = Requirement(line)
        assert requirement.specifier.contains(PINNED[requirement.name]), f"{requirement.name} {PINNED[requirement.name]}"


# ---- the build lock and the notices (packaging/) ------------------------------------------------

LOCK_FILE = ROOT / "packaging" / "requirements-lock.txt"
# The two systems the app is built for, as environment markers see them.
SYSTEMS = {
    "macOS": {"sys_platform": "darwin", "platform_system": "Darwin", "os_name": "posix", "platform_machine": "arm64"},
    "Windows": {"sys_platform": "win32", "platform_system": "Windows", "os_name": "nt", "platform_machine": "AMD64"},
}


def requirements_in(path: Path) -> dict[str, Requirement]:
    found = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            requirement = Requirement(line)
            assert canonicalize_name(requirement.name) not in found, f"{requirement.name} twice in {path.name}"
            found[canonicalize_name(requirement.name)] = requirement
    return found


def pinned_version(requirement: Requirement) -> str:
    (spec,) = requirement.specifier
    assert spec.operator == "==", str(requirement)
    return spec.version


def load_module(name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(f"packaging_{name}", ROOT / "packaging" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_build_lock_holds_every_tested_version():
    lock = requirements_in(LOCK_FILE)
    for path in (ROOT / "requirements.txt", ROOT / "packaging" / "requirements-app.txt"):
        for name, requirement in requirements_in(path).items():
            assert name in lock, f"{requirement.name} ({path.name}) is not in the lock"
            assert pinned_version(lock[name]) == pinned_version(requirement), f"{requirement.name}: {path.name} and the lock differ"
            assert str(lock[name].marker) == str(requirement.marker), f"{requirement.name}: the lock installs it on other systems"


def test_the_build_lock_leaves_no_dependency_to_pip_on_either_system():
    lock = requirements_in(LOCK_FILE)
    checked = 0
    for name, requirement in lock.items():
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue  # only an installed release says what it needs
        if dist.version != pinned_version(requirement):
            continue
        checked += 1
        for system, environment in SYSTEMS.items():
            if requirement.marker is not None and not requirement.marker.evaluate(environment):
                continue
            for line in dist.requires or []:
                needed = Requirement(line)
                if needed.marker is not None and not needed.marker.evaluate({**environment, "extra": ""}):
                    continue
                other = lock.get(canonicalize_name(needed.name))
                assert other is not None, f"{name} needs {needed} on {system}, which the lock lacks"
                assert other.marker is None or other.marker.evaluate(environment), f"the lock leaves out {needed.name} on {system}"
                assert needed.specifier.contains(pinned_version(other), prereleases=True), f"{name} needs {needed}"
    assert checked >= 30  # most of the lock is installed wherever the tests run


def test_the_build_names_each_way_the_environment_differs_from_the_lock(tmp_path, monkeypatch):
    build = load_module("build")
    numpy_version = metadata.version("numpy")
    lock = tmp_path / "lock.txt"
    lock.write_text(f"# a comment\nnumpy=={numpy_version}\nscipy==0.0.1\nnot-a-real-package==1.0\n"
                    'pystray==0.19.5 ; sys_platform == "nonexistent"\n', encoding="utf-8")
    monkeypatch.setattr(build, "LOCK", lock)
    differences = build.differences_from_lock()
    assert f"scipy {metadata.version('scipy')} is installed, the lock has 0.0.1" in differences
    assert "not-a-real-package 1.0 is in the lock but not installed" in differences
    assert f"fastapi {metadata.version('fastapi')} is installed but not in the lock" in differences
    assert not any(line.startswith(("numpy", "pystray", "pip ", "ue-assess")) for line in differences)


def test_the_notices_trace_collected_files_to_their_packages_and_describe_ffmpeg(tmp_path):
    import imageio_ffmpeg
    import numpy

    notices = load_module("notices")
    ffmpeg = next((Path(imageio_ffmpeg.__file__).parent / "binaries").glob("ffmpeg*"))
    out = tmp_path / "THIRD-PARTY-NOTICES.txt"
    problems = notices.write(out, [numpy.__file__, str(ffmpeg), str(ROOT / "src" / "ue_assess" / "config.py"), "", "/nowhere/libx.dylib"],
                             project=ROOT, version="0.0.0")
    text = out.read_text(encoding="utf-8")
    assert f"numpy {numpy.__version__}\n    License: {metadata.metadata('numpy')['License-Expression']}" in text
    assert f"imageio-ffmpeg {metadata.version('imageio-ffmpeg')}" in text
    # Neither the project itself nor a package none of the files came from.
    assert "\nue-assess " not in text and f"\nscipy {metadata.version('scipy')}\n" not in text
    assert "ffmpeg -L" in text and ffmpeg.name in text and "configuration:" in text
    assert "numpy-" in text and ".dist-info/licenses/LICENSE.txt]" in text  # numpy's license file, as shipped
    assert "Other libraries" not in text  # a missing file is not a library
    assert not any("declares no license" in problem for problem in problems)


def test_a_file_two_packages_install_is_credited_to_the_one_whose_copy_is_there():
    import cv2

    notices = load_module("notices")
    owners = notices._owners()
    folder = notices._norm(Path(cv2.__file__).parent)
    shared = [path for path, found in owners.items() if len(found) > 1 and path.startswith(folder)]
    if not shared:
        return  # only one OpenCV package is installed here
    # The two wheels' compiled modules differ, so the copy on disk shows which package put it there.
    binary = next(path for path in shared if path.endswith((".so", ".pyd")))
    (named,) = notices._owners_of(binary, owners)
    assert named.metadata["Name"] in ("opencv-python", "opencv-contrib-python")
    # A file both wheels hold byte for byte is credited to both.
    init = notices._norm(cv2.__file__)
    if len({value for _, value in owners[init]}) == 1:
        assert len(notices._owners_of(init, owners)) == 2
