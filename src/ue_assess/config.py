"""Settings for one installation of the app.

Settings live in ``settings.json`` in the data folder of the installation (or
wherever the ``UE_ASSESS_SETTINGS`` environment variable points): at the top of the
project when the program runs from a clone of its repository, and in the user's
application-data folder when it runs as the installed app built in ``packaging/``.
Until settings are first saved from the app's Settings page the file does not exist
and every value is the default below; each change made on that page rewrites it.
Every value that depends on the room, the cameras or the clinic belongs in this file
rather than in the code.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import get_args, get_origin, get_type_hints

# onnxruntime, which runs the second hand model, sends reports on its use to Microsoft
# over the internet unless this is set before it is loaded (seen with the tested
# version on macOS). Every part of the program imports this module first, and the
# analysis's worker processes inherit the setting.
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

# The installed app's name, as the operating system shows it, and the name of its data folder.
APP_NAME = "Dexterity Assessment"

# PyInstaller, which builds the installed app (packaging/), sets sys.frozen in it; a
# clone run with Python does not have it.
INSTALLED = bool(getattr(sys, "frozen", False))


def app_data_folder(system: str = sys.platform, environ=os.environ, home: Path | None = None) -> Path:
    """Where the installed app keeps settings, results and model files: the user's own application-data folder.

    On Windows that is the local folder, not the roaming one: a roaming profile is
    copied to a server in many hospital networks, and results are patient data and
    large. Nothing is kept in the program's own folder, which an update replaces and
    uninstalling removes.
    """
    home = Path.home() if home is None else home
    if system == "darwin":
        return home / "Library" / "Application Support" / APP_NAME
    if system == "win32":
        return Path(environ.get("LOCALAPPDATA") or home / "AppData" / "Local") / APP_NAME
    return Path(environ.get("XDG_DATA_HOME") or home / ".local" / "share") / "dexterity-assessment"


def program_folder(executable: Path) -> Path:
    """The folder of the installed program, which an update replaces and uninstalling removes: the .app bundle on
    macOS, the folder the program was installed into on Windows."""
    return next((folder for folder in executable.parents if folder.suffix == ".app"), executable.parent)


def _clone_root(module: Path) -> Path:
    """The folder of the repository clone this package is run from.

    The program is used from a clone of its repository, installed with
    ``pip install -e .``: the web app, ``settings.json``, the results folder and the
    model files all live in that clone, next to ``src/``. A regular ``pip install``
    copies only the Python package into site-packages, where none of them would be
    found and results would be written into the Python installation, so such a copy
    refuses to load.
    """
    root = module.resolve().parents[2]
    if not (root / "pyproject.toml").is_file():
        raise ImportError(f"ue_assess at {module.parent} is not inside a clone of its repository. Clone the repository "
                          "and install it from there with 'pip install -e .'; a regular install lacks the web app and "
                          "a place for settings, results and model files.")
    return root


# PROJECT_ROOT holds the app's own files (webapp/); DATA_ROOT the settings file and the
# default results and models folders; PROJECT_LIBRARY is the default results folder.
if INSTALLED:
    # PyInstaller unpacks the app's own files here.
    PROJECT_ROOT = Path(sys._MEIPASS)
    PROGRAM_FOLDER = program_folder(Path(sys.executable).resolve())
    DATA_ROOT = app_data_folder()
    # The installed app keeps no results in its program folder at all.
    PROJECT_LIBRARY = DATA_ROOT / "results"
else:
    PROJECT_ROOT = _clone_root(Path(__file__))
    PROGRAM_FOLDER = DATA_ROOT = PROJECT_ROOT
    # Inside the clone, results may only be kept in this folder: it is the one that
    # .gitignore keeps out of the repository.
    PROJECT_LIBRARY = PROJECT_ROOT / "library"

# The largest frame stride at which the movement measures can still be computed. They need the hand's
# position at least measures.MIN_RATE_HZ (24) times a second; the cameras record
# about 60 frames a second, so every 2nd frame gives 30 a second and every 3rd only
# 20, at which every movement measure is unavailable.
MAX_FRAME_STRIDE = 2

# The other numeric settings, each with its bounds and the message shown for a value
# outside them. The bounds are this software's own conventions, there to catch typing
# errors: a printer that scales the page moves the 100 mm check line by only a few
# millimeters, and by their standard rules the Box and Blocks Test lasts 60 seconds
# and the Functional Dexterity Test may be continued for up to 120.
BOUNDS = {
    "marker_check_line_mm": (80.0, 120.0, "The check line on the printed marker board must measure from 80 to 120 mm."),
    "bbt_seconds": (10.0, 600.0, "The Box and Blocks Test must last from 10 to 600 seconds."),
    "fdt_time_limit_s": (10.0, 3600.0, "The Functional Dexterity Test must be stopped after 10 to 3600 seconds."),
}
# The most characters a reviewer's name may have; it is stored with every correction and note.
REVIEWER_CHARACTERS = 80
# The most characters a camera's name may have. It appears in sentences and on the
# labels drawn over the camera's video, where a short name such as "A" or "left" reads best.
CAMERA_NAME_CHARACTERS = 30


def settings_path() -> Path:
    return Path(os.environ.get("UE_ASSESS_SETTINGS", DATA_ROOT / "settings.json"))


@dataclass
class Settings:
    # Folders that contain one sub-folder per patient. Read-only for the app.
    data_folders: list[str] = field(default_factory=list)
    # Where analysis results, preview videos and clinician notes are stored.
    library_folder: str = str(PROJECT_LIBRARY)
    # Where downloaded model files are kept.
    models_folder: str = str(DATA_ROOT / "models")

    # Analyze every n-th color frame, at most MAX_FRAME_STRIDE. 1 keeps the full
    # camera rate; 2 halves the processing time but leaves fewer samples around
    # brief events. The movement measures work at 2 only for cameras that record 48
    # frames a second or more (twice measures.MIN_RATE_HZ), so a camera recording
    # fewer is analyzed frame by frame whatever is set here (pipeline.frame_stride).
    frame_stride: int = 1
    # Run the second, independent hand model as well. Its agreement with the first
    # is one of the inputs to the reliability shown in the app.
    use_second_hand_model: bool = True

    # The camera the analysis measures from, by serial number. Empty means the
    # default: the camera in the recording whose serial number sorts first. The
    # default is also used for a recording that does not include the camera set here.
    # The reference camera's table frame is the world frame (origin on the table
    # below it, x along its viewing direction) and its clock is the time base. Any
    # camera will do, because the camera positions are measured from each recording.
    # On the demo recordings, using the other camera changed no score by more than
    # 0.01 s, but it moved event times by a few milliseconds (one by 0.44 s) and some
    # movement measures by up to 8 percent of their value (docs/tests.md). Keep the
    # same one through a visit: a camera relation is borrowed from another recording
    # of the same visit only when both used the same reference. When a recording's
    # two cameras cannot be related, the analysis uses one camera alone: one whose
    # table the hand did not contradict, then the one that saw the hand longer, and
    # only then the reference (geometry.calibrate.keep_one_camera). Results analyzed
    # with a different reference than this setting selects are out of date from the
    # calibration step on (pipeline.older_than_settings).
    reference_camera: str = ""
    # Optional names of the cameras by serial number, such as "A" and "B" or "left"
    # and "right". A named camera is called "camera A" in sentences and "Camera A"
    # on its video; an unnamed one goes by its serial number. A name is a label
    # only: nothing in the analysis depends on it, and stored results never contain
    # it, so a new name shows at once on every recording (results.name_cameras).
    camera_names: dict[str, str] = field(default_factory=dict)

    # What the 100 mm check line on the printed marker board actually measures, in
    # millimeters. Only matters when the optional marker board is used; a printer
    # that scales the page would otherwise scale every distance with it.
    marker_check_line_mm: float = 100.0

    # Rules of the tests that protocols and clinics set differently: how long the
    # Box and Blocks Test runs, and after how long a Functional Dexterity Test is
    # stopped.
    bbt_seconds: float = 60.0
    fdt_time_limit_s: float = 120.0

    # Name of the clinician who reviews recordings on this computer; it is stored
    # with every correction and note they save.
    reviewer: str = ""

    # Optional local language model (through Ollama) for drafting report prose.
    # Leave the model name empty to use the built-in template only.
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = ""

    def data_roots(self) -> list[Path]:
        return [Path(p).expanduser() for p in self.data_folders]

    @property
    def library(self) -> Path:
        return Path(self.library_folder).expanduser()

    @property
    def models(self) -> Path:
        return Path(self.models_folder).expanduser()

    @property
    def test_rules(self) -> dict[str, float]:
        """The test rules above, as the detectors receive them."""
        return {"bbt_seconds": self.bbt_seconds, "fdt_time_limit_s": self.fdt_time_limit_s}


# The message for a setting of the wrong type, or one missing from what the
# Settings page sends.
SETTING_KINDS = {
    "data_folders": "The data folders must be a list of full paths.",
    "library_folder": "The results folder must be a full path.",
    "models_folder": "The models folder must be a full path.",
    "frame_stride": "The frame stride must be a whole number.",
    "use_second_hand_model": "Whether the second hand model is used must be true or false.",
    "reference_camera": "The reference camera must be given as its serial number, in text.",
    "camera_names": "The name of each camera must be text.",
    "marker_check_line_mm": "The length of the check line on the printed marker board must be a number.",
    "bbt_seconds": "The length of the Box and Blocks Test must be a number of seconds.",
    "fdt_time_limit_s": "The time limit of the Functional Dexterity Test must be a number of seconds.",
    "reviewer": "The reviewer's name must be text.",
    "ollama_url": "The address of the language model program must be text.",
    "ollama_model": "The name of the language model must be text.",
}


def _of_kind(value, kind) -> bool:
    """Whether a value read from JSON has the type declared in Settings."""
    if get_origin(kind) is list:
        return isinstance(value, list) and all(_of_kind(item, get_args(kind)[0]) for item in value)
    if get_origin(kind) is dict:
        key_kind, item_kind = get_args(kind)
        return isinstance(value, dict) and all(_of_kind(key, key_kind) and _of_kind(item, item_kind) for key, item in value.items())
    # In JSON true and false are not numbers, and a whole number is a number.
    if kind is bool or isinstance(value, bool):
        return kind is bool and isinstance(value, bool)
    return isinstance(value, int | float) if kind is float else isinstance(value, kind)


def settings_problems(settings: Settings) -> list[str]:
    """What is wrong with these settings, in sentences for the clinician; empty if nothing.

    The app refuses to save settings with a problem, and the command line refuses
    to run with them, since settings.json may also be edited by hand.
    """
    # A hand-edited file can hold a value of any type, such as a number in quotes.
    # Values are checked only once every one has the right type.
    wrong = [SETTING_KINDS[name] for name, kind in get_type_hints(Settings).items() if not _of_kind(getattr(settings, name), kind)]
    if wrong:
        return wrong
    problems = []
    # Each folder with an example of a full path for it.
    folders = {"The results folder": (settings.library, "/Volumes/Drive/results"),
               "The models folder": (settings.models, "/Volumes/Drive/models")}
    folders.update({f"The data folder {path}": (path, "/Volumes/Drive/recordings") for path in settings.data_roots()})
    # A relative path is resolved against the folder the program was started in, so
    # results and notes would seem to vanish when it is started from a different one.
    relative = [name for name, (path, _) in folders.items() if not path.is_absolute()]
    problems += [f"{name} must be a full path, such as {folders[name][1]}, not '{folders[name][0]}'." for name in relative]
    if not relative:
        library = settings.library.resolve()
        for data in (root.resolve() for root in settings.data_roots()):
            if library == data or library.is_relative_to(data) or data.is_relative_to(library):
                problems.append(f"The results folder cannot be the data folder {data}, be inside it or contain it: "
                                "the data folders are never written to.")
        if INSTALLED and library.is_relative_to(PROGRAM_FOLDER.resolve()):
            problems.append(f"The results folder cannot be inside the program's own folder {PROGRAM_FOLDER}: installing "
                            "a new version replaces that folder and uninstalling removes it.")
        elif not INSTALLED and library.is_relative_to(PROJECT_ROOT) and not library.is_relative_to(PROJECT_LIBRARY.resolve()):
            problems.append(f"Inside the program's own folder, results may only be kept in {PROJECT_LIBRARY}, "
                            "the one folder there that is kept out of the published code.")
    # A serial number with a space around it matches no camera, and the default would
    # quietly be used instead.
    if settings.reference_camera != settings.reference_camera.strip():
        problems.append(f"The reference camera must be a serial number without spaces around it, not '{settings.reference_camera}'.")
    problems += _name_problems(settings.camera_names)
    if not 1 <= settings.frame_stride <= MAX_FRAME_STRIDE:
        problems.append(f"The frame stride must be a whole number from 1 to {MAX_FRAME_STRIDE}: when fewer frames are analyzed, "
                        "the movement measures cannot be computed.")
    # NaN fails both comparisons, so it is reported as out of bounds.
    problems += [sentence for name, (low, high, sentence) in BOUNDS.items() if not low <= getattr(settings, name) <= high]
    if len(settings.reviewer) > REVIEWER_CHARACTERS:
        problems.append(f"The reviewer's name must be at most {REVIEWER_CHARACTERS} characters long.")
    return problems


def _name_problems(names: dict[str, str]) -> list[str]:
    """What is wrong with the names given to the cameras (Settings.camera_names).

    A name appears in sentences and on a one-line label, so it must be short and a
    single line. Two cameras with the same name could not be told apart. An empty
    name means no name.
    """
    problems = []
    for serial, name in names.items():
        if len(name) > CAMERA_NAME_CHARACTERS:
            problems.append(f"The name of camera {serial} must be at most {CAMERA_NAME_CHARACTERS} characters long.")
        if not name.isprintable():
            problems.append(f"The name of camera {serial} must be on one line, without tabs.")
    named: dict[str, list[str]] = {}
    for serial, name in names.items():
        if name.strip():
            named.setdefault(name.strip().casefold(), []).append(serial)
    problems += [f"Cameras {' and '.join(serials)} cannot have the same name, '{names[serials[0]].strip()}'."
                 for serials in named.values() if len(serials) > 1]
    return problems


def _stored_settings() -> dict:
    """What settings.json holds; empty when it is missing, cannot be read or holds no settings."""
    path = settings_path()
    try:
        stored = json.loads(path.read_text()) if path.is_file() else {}
    except (OSError, ValueError):
        return {}
    return stored if isinstance(stored, dict) else {}


def migrate_settings(stored: dict) -> tuple[dict, list[str]]:
    """Convert settings an earlier version may have written to this version's form. Returns the settings and the
    notices to show the user about the conversion.

    Versions before Dec 6, 2026 labeled each camera "front" or "side"
    (``camera_roles``), and the front camera was the reference. The camera labeled
    front becomes the reference camera. The labels are dropped rather than turned into
    names, because they implied a camera position the analysis never relied on. If
    two or more cameras are labeled front, the one whose serial number sorts first is
    used, not the first in the file, and the user is told. A file that sets the
    reference camera itself keeps it.
    """
    stored = dict(stored)
    roles = stored.pop("camera_roles", None)
    if "reference_camera" in stored or not isinstance(roles, dict):
        return stored, []
    fronts = sorted(serial for serial, role in roles.items() if isinstance(role, str) and role.strip().lower() == "front")
    if not fronts:
        return stored, []
    stored["reference_camera"] = fronts[0]
    if len(fronts) == 1:
        return stored, []
    return stored, [f"The settings file, written by an earlier version, labels {len(fronts)} cameras as the front camera "
                    f"({', '.join(fronts)}), which was the reference camera. Camera {fronts[0]}, whose serial number sorts first, "
                    "is used as the reference camera until another is chosen here and the settings are saved."]


def load_settings() -> Settings:
    """Read settings, falling back to defaults for anything missing or unknown.

    A file written by an earlier version is read as this version would have written
    it (``migrate_settings``), so that the app and the command line start with it.
    """
    known = {f.name for f in fields(Settings)}
    return Settings(**{k: v for k, v in migrate_settings(_stored_settings())[0].items() if k in known})


def settings_notes() -> list[str]:
    """What the user should be told about how settings.json was read, in sentences; empty when nothing.

    Shown on the Settings page until the settings are saved in this version's form.
    """
    return migrate_settings(_stored_settings())[1]


def save_settings(settings: Settings) -> None:
    """Write settings atomically so a crash mid-write cannot leave a broken file."""
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(asdict(settings), indent=2) + "\n")
    os.replace(tmp, path)
