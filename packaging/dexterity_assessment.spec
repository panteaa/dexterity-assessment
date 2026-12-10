# PyInstaller spec for the installed app. Run through packaging/build.py, which also
# makes the macOS disk image and the Windows installer.
#
# One folder, not one file: a one-file program unpacks its 500 MB into a temporary
# folder on every start. The program folder holds only the program; settings, results
# and model files go to the user's application-data folder (ue_assess.config).

import os
import sys
import tomllib
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).resolve().parent
HERE = ROOT / "packaging"
APP_NAME = "Dexterity Assessment"
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
# The identifier macOS knows the app by. The owner of the published app should set one
# under a domain they control, and keep it unchanged from one version to the next.
BUNDLE_ID = os.environ.get("UE_ASSESS_BUNDLE_ID", "local.ue-assess.dexterity-assessment")
MAC = sys.platform == "darwin"
WINDOWS = sys.platform == "win32"

datas = [
    (str(ROOT / "webapp"), "webapp"),
    # The tray icon on Windows (ue_assess.launcher.run_windows).
    (str(HERE / "icon.png"), "packaging"),
    # importlib.metadata reads the version from here (server/app.py).
    *copy_metadata("ue-assess"),
    # Data files of the hand models' code (mediapipe's label lists); its library is a binary, below.
    *collect_data_files("mediapipe", excludes=["**/*.dylib", "**/*.so", "**/*.dll"]),
]
# mediapipe loads its library by path with ctypes, which PyInstaller cannot follow.
binaries = collect_dynamic_libs("mediapipe")

hiddenimports = [
    # The tests' modules are loaded by name (ue_assess.tasks.MODULES).
    *collect_submodules("ue_assess"),
    # The server's protocol and event loop, chosen by name in ue_assess.launcher.
    "uvicorn.protocols.http.h11_impl", "uvicorn.lifespan.off", "uvicorn.loops.asyncio",
]

excludes = [
    "tkinter", "_tkinter", "pytest", "_pytest", "IPython",
    # Optional parts of the server and of the hand models' packages that are not used.
    "uvloop", "httptools", "watchfiles", "websockets", "wsproto", "sounddevice", "openvino", "torch", "tensorflow",
    "PyQt5", "PyQt6", "PySide2", "PySide6",
]
if MAC:
    excludes.append("pystray")  # the Mac front end uses AppKit directly

a = Analysis(
    [str(HERE / "entry.py")],
    pathex=[str(ROOT / "src")],
    datas=datas,
    binaries=binaries,
    hiddenimports=hiddenimports,
    excludes=excludes,
    noarchive=False,
)

# The project's license and the third-party notices, generated from the files collected
# above (packaging/notices.py). Both go at the top of the app's own files:
# Contents/Resources on macOS, _internal on Windows. build.py prints anything the
# notices could not determine.
sys.path.insert(0, str(HERE))
import notices

notices_file = Path(workpath) / notices.NOTICES
notice_problems = notices.write(notices_file, [src for toc in (a.scripts, a.pure, a.binaries, a.datas) for _, src, _ in toc],
                                project=ROOT, version=VERSION)
(Path(workpath) / "notice-problems.txt").write_text("".join(f"{line}\n" for line in notice_problems), encoding="utf-8")
a.datas += [(notices.NOTICES, str(notices_file), "DATA"), ("LICENSE", str(ROOT / "LICENSE"), "DATA")]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    # Text files are read and written as UTF-8 on Windows too, as on macOS.
    [("X utf8", None, "OPTION")],
    exclude_binaries=True,
    name=APP_NAME,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    upx=False,
    icon=str(HERE / ("icon.icns" if MAC else "icon.ico")),
    # With a Developer ID identity the program is signed for notarization (packaging/README.md).
    # Without one, PyInstaller signs it ad hoc, which Apple silicon requires.
    codesign_identity=os.environ.get("UE_ASSESS_CODESIGN_IDENTITY") or None,
    entitlements_file=str(HERE / "entitlements.plist") if MAC else None,
)

coll = COLLECT(exe, a.binaries, a.datas, name=APP_NAME, upx=False)


def minimum_macos(paths) -> str:
    """The oldest macOS every collected library runs on: the newest version any of them was built for."""
    from macholib.mach_o import LC_BUILD_VERSION, LC_VERSION_MIN_MACOSX
    from macholib.MachO import MachO

    newest = (11, 0)  # Apple silicon came with macOS 11
    for path in paths:
        try:
            headers = MachO(path).headers
        except Exception:  # not a Mach-O file
            continue
        for header in headers:
            for command, data, _ in header.commands:
                if command.cmd == LC_BUILD_VERSION:
                    version = data.minos
                elif command.cmd == LC_VERSION_MIN_MACOSX:
                    version = data.version
                else:
                    continue
                newest = max(newest, (version >> 16, (version >> 8) & 0xFF))
    return f"{newest[0]}.{newest[1]}"


if MAC:
    reason = f"{APP_NAME} reads the recordings in the folders chosen in its Settings and keeps results where you choose."
    app = BUNDLE(
        coll,
        name=f"{APP_NAME}.app",
        icon=str(HERE / "icon.icns"),
        bundle_identifier=BUNDLE_ID,
        version=VERSION,
        info_plist={
            "CFBundleName": APP_NAME,
            "CFBundleDisplayName": APP_NAME,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            # The oldest macOS the bundled libraries support. An older macOS then refuses
            # to open the app with a message instead of letting it crash.
            "LSMinimumSystemVersion": minimum_macos(src for _, src, _ in a.binaries),
            "LSArchitecturePriority": ["arm64"],
            # What macOS shows when it asks whether the app may read a folder.
            "NSDocumentsFolderUsageDescription": reason,
            "NSDesktopFolderUsageDescription": reason,
            "NSDownloadsFolderUsageDescription": reason,
            "NSRemovableVolumesUsageDescription": reason,
            "NSNetworkVolumesUsageDescription": reason,
        },
    )
