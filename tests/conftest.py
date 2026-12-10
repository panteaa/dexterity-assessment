"""Keep every test away from the installation it runs in."""

import json

import pytest


def pytest_addoption(parser):
    parser.addoption("--browser", action="store_true", help="also run the web app in a headless Chrome or Chromium (tests/test_webapp.py)")


@pytest.fixture(autouse=True)
def own_settings(tmp_path, monkeypatch):
    """Give each test a settings file of its own.

    The project's settings.json names the real data and library folders. Without
    this fixture, code under test that loads settings would read patient data, and
    code that saves settings would overwrite the user's file.
    """
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({
        "data_folders": [],
        "library_folder": str(tmp_path / "library"),
        "models_folder": str(tmp_path / "models"),
    }))
    monkeypatch.setenv("UE_ASSESS_SETTINGS", str(path))


@pytest.fixture(scope="session")
def layout_recording(tmp_path_factory):
    """A synthetic recording, made once per session for each camera layout of ``synthetic.LAYOUTS``: an open adult hand
    moving in a figure of eight around the working area for 4.4 s at 30 frames a second, in view of both cameras
    throughout. Returns a function that takes a layout's name and returns the recording's ``Truth``."""
    from synthetic import LAYOUTS, OPEN, WORK_CENTER, Hand, sway, write_recording

    made = {}

    def recording(layout: str):
        if layout not in made:
            hand = Hand("right", sway(WORK_CENTER, (0.10, 0.09, 0.02), 3.0), **OPEN)
            made[layout] = write_recording(tmp_path_factory.mktemp("layout") / "rec", (hand,), frames=132, fps=30.0, layout=LAYOUTS[layout])
        return made[layout]
    return recording
