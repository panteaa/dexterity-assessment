"""Build the installed app on this computer: python packaging/build.py [--out FOLDER]

    macOS (Apple silicon)  FOLDER/dist/Dexterity Assessment.app
                           FOLDER/dist/Dexterity-Assessment-Mac.dmg
    Windows                FOLDER/dist/Dexterity Assessment/   (the program folder)
                           FOLDER/dist/Dexterity-Assessment-Windows-Setup.exe   (needs Inno Setup 6)

FOLDER/dist also gets the third-party notices and the project's LICENSE, which the
release offers next to the downloads. FOLDER defaults to
packaging/. Run it with the Python of a virtual environment that holds exactly
packaging/requirements-lock.txt and this package (pip install -e . --no-deps); it
stops if any installed version differs from the lock. packaging/README.md has the
steps and how to sign.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "packaging"
APP_NAME = "Dexterity Assessment"
# The names under which the release offers the two downloads; the README links to them.
MAC_DMG = "Dexterity-Assessment-Mac.dmg"
WINDOWS_SETUP = "Dexterity-Assessment-Windows-Setup.exe"
NOTICES = {"darwin": "THIRD-PARTY-NOTICES-Mac.txt", "win32": "THIRD-PARTY-NOTICES-Windows.txt"}
LOCK = HERE / "requirements-lock.txt"
# Installed in every build environment but not part of the lock.
NOT_LOCKED = {"pip", "ue-assess"}
INNO_SETUP = (r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe", r"C:\Program Files\Inno Setup 6\ISCC.exe")


def version() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def run(command: list[str]) -> None:
    print("+", " ".join(f'"{part}"' if " " in part else part for part in command), flush=True)
    subprocess.run(command, check=True)


def differences_from_lock() -> list[str]:
    """How the packages installed in this environment differ from requirements-lock.txt; empty when they match."""
    from importlib import metadata

    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    locked = {}
    for line in LOCK.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            requirement = Requirement(line)
            if requirement.marker is None or requirement.marker.evaluate():
                (version,) = (spec.version for spec in requirement.specifier)
                locked[canonicalize_name(requirement.name)] = version
    installed = {canonicalize_name(dist.metadata["Name"]): dist.version for dist in metadata.distributions()}
    differences = [f"{name} {installed[name]} is installed, the lock has {version}" if name in installed else
                   f"{name} {version} is in the lock but not installed" for name, version in sorted(locked.items())
                   if installed.get(name) != version]
    differences += [f"{name} {installed[name]} is installed but not in the lock"
                    for name in sorted(set(installed) - set(locked) - NOT_LOCKED)]
    return differences


def pyinstaller(out: Path) -> None:
    import PyInstaller.__main__

    PyInstaller.__main__.run([str(HERE / "dexterity_assessment.spec"), "--noconfirm", "--clean",
                              "--distpath", str(out / "dist"), "--workpath", str(out / "build")])


def resources(out: Path) -> Path:
    """The folder of the built app that holds its data files, including the notices and LICENSE."""
    if sys.platform == "darwin":
        return out / "dist" / f"{APP_NAME}.app" / "Contents" / "Resources"
    return out / "dist" / APP_NAME / "_internal"


def release_texts(out: Path) -> list[Path]:
    """Copy the notices and LICENSE out of the built app for the release, and print anything the notices could not determine."""
    problems = out / "build" / "dexterity_assessment" / "notice-problems.txt"
    if problems.is_file() and problems.read_text(encoding="utf-8").strip():
        print("The third-party notices could not establish the following; check them before publishing:")
        for line in problems.read_text(encoding="utf-8").splitlines():
            print(f"  - {line}")
    made = []
    for name, target in (("THIRD-PARTY-NOTICES.txt", NOTICES.get(sys.platform, "THIRD-PARTY-NOTICES.txt")), ("LICENSE", "LICENSE")):
        source = resources(out) / name
        if not source.is_file():
            sys.exit(f"The built app lacks {name} ({source}).")
        shutil.copyfile(source, out / "dist" / target)
        made.append(out / "dist" / target)
    return made


def mac_disk_image(out: Path) -> Path:
    """Make a disk image with the app and a link to Applications, so the app is installed by dragging it onto the link."""
    app = out / "dist" / f"{APP_NAME}.app"
    run(["codesign", "--verify", "--deep", "--strict", "--verbose=1", str(app)])
    stage = out / "dmg"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    run(["ditto", str(app), str(stage / app.name)])
    (stage / "Applications").symlink_to("/Applications")
    image = out / "dist" / MAC_DMG
    image.unlink(missing_ok=True)
    create = ["hdiutil", "create", "-volname", APP_NAME, "-srcfolder", str(stage), "-fs", "HFS+", "-format", "UDZO", "-ov", str(image)]
    # hdiutil sometimes fails with "Resource busy" while the system is still indexing the
    # freshly built app. Retrying a few seconds later works.
    for attempt in range(3):
        try:
            run(create)
            break
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            time.sleep(10)
    shutil.rmtree(stage)
    identity = os.environ.get("UE_ASSESS_CODESIGN_IDENTITY")
    if identity:
        run(["codesign", "--sign", identity, "--timestamp", str(image)])
    run(["hdiutil", "verify", str(image)])
    return image


def windows_installer(out: Path) -> Path:
    iscc = os.environ.get("ISCC") or next((path for path in INNO_SETUP if Path(path).is_file()), None) or shutil.which("iscc")
    if not iscc:
        sys.exit("Inno Setup 6 was not found. Install it from https://jrsoftware.org/isinfo.php, or name ISCC.exe in ISCC.")
    run([iscc, f"/DAppVersion={version()}", f"/DSourceDir={out / 'dist' / APP_NAME}", f"/DOutputDir={out / 'dist'}",
         f"/DOutputName={Path(WINDOWS_SETUP).stem}", f"/DIconFile={HERE / 'icon.ico'}", str(HERE / "windows_installer.iss")])
    return out / "dist" / WINDOWS_SETUP


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=HERE, help="folder for build/ and dist/ (default: packaging/)")
    parser.add_argument("--skip-pyinstaller", action="store_true", help="only make the disk image or installer from dist/")
    parser.add_argument("--unlocked", action="store_true",
                        help="build even though the installed packages differ from requirements-lock.txt (not for a release)")
    args = parser.parse_args()
    out = args.out.resolve()
    if not args.skip_pyinstaller:
        differences = differences_from_lock()
        if differences:
            print("The installed packages differ from packaging/requirements-lock.txt:", *differences, sep="\n  ")
            if not args.unlocked:
                sys.exit("Install the lock into a fresh environment (packaging/README.md), or build anyway with --unlocked.")
        pyinstaller(out)
    texts = release_texts(out) if sys.platform in NOTICES else []
    if sys.platform == "darwin":
        made = mac_disk_image(out)
    elif sys.platform == "win32":
        made = windows_installer(out)
    else:
        print("Only the program folder is made on this system; there is no installer for it.")
        return 0
    for path in (made, *texts):
        print(f"{path}: {path.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
