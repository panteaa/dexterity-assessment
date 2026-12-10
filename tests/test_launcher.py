"""The installed app's launcher and where the installed app keeps its files. No app is built and no browser is opened."""

import json
import multiprocessing
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PureWindowsPath

import pytest

from ue_assess import config, launcher
from ue_assess.config import APP_NAME, PROJECT_ROOT, Settings, app_data_folder, program_folder, settings_problems
from ue_assess.server import jobs as jobs_module
from ue_assess.server.jobs import JobQueue
from ue_assess.workspace import Workspace

SRC = PROJECT_ROOT / "src"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


# ---- where the installed app keeps settings, results and model files --------------------------


def test_the_application_data_folder_is_the_users_own_on_each_system(tmp_path):
    home = tmp_path / "home"
    assert app_data_folder("darwin", {}, home) == home / "Library" / "Application Support" / APP_NAME
    # The local folder, which a roaming profile does not copy to the network.
    local = r"C:\Users\clinic\AppData\Local"
    assert str(app_data_folder("win32", {"LOCALAPPDATA": local, "APPDATA": r"C:\Users\clinic\AppData\Roaming"}, home)) \
        == str(Path(local) / APP_NAME)
    assert app_data_folder("win32", {}, home) == home / "AppData" / "Local" / APP_NAME
    assert app_data_folder("linux", {}, home) == home / ".local" / "share" / "dexterity-assessment"
    assert app_data_folder("linux", {"XDG_DATA_HOME": str(tmp_path / "data")}, home) == tmp_path / "data" / "dexterity-assessment"


def test_the_program_folder_is_the_app_bundle_on_macos_and_the_install_folder_on_windows():
    mac = Path("/Applications/Dexterity Assessment.app/Contents/MacOS/Dexterity Assessment")
    assert program_folder(mac) == Path("/Applications/Dexterity Assessment.app")
    windows = PureWindowsPath(r"C:\Users\clinic\AppData\Local\Programs\Dexterity Assessment\Dexterity Assessment.exe")
    assert program_folder(windows) == PureWindowsPath(r"C:\Users\clinic\AppData\Local\Programs\Dexterity Assessment")


def test_the_installed_app_keeps_settings_results_and_models_in_the_application_data_folder(tmp_path):
    # As PyInstaller starts the built app: sys.frozen set, its own files unpacked in sys._MEIPASS.
    bundle = tmp_path / "Dexterity Assessment.app"
    files = bundle / "Contents" / "Frameworks"
    (files / "webapp").mkdir(parents=True)
    executable = bundle / "Contents" / "MacOS" / "Dexterity Assessment"
    code = (f"import sys; sys.frozen = True; sys._MEIPASS = {str(files)!r}; sys.executable = {str(executable)!r}; "
            f"sys.path.insert(0, {str(SRC)!r}); "
            "import json; from ue_assess import config as c; s = c.Settings(); "
            "print(json.dumps({'data': str(c.DATA_ROOT), 'expected': str(c.app_data_folder()), 'settings': str(c.settings_path()), "
            "'library': s.library_folder, 'models': s.models_folder, 'root': str(c.PROJECT_ROOT), 'program': str(c.PROGRAM_FOLDER), "
            "'problems': c.settings_problems(s), "
            "'inside': c.settings_problems(c.Settings(library_folder=str(c.PROGRAM_FOLDER / 'results')))}))")
    env = {key: value for key, value in os.environ.items() if key != "UE_ASSESS_SETTINGS"}
    env.update(HOME=str(tmp_path / "home"), LOCALAPPDATA=str(tmp_path / "local"), XDG_DATA_HOME=str(tmp_path / "xdg"))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=env)
    assert done.returncode == 0, done.stderr
    found = json.loads(done.stdout)
    data = Path(found["data"])
    assert data == Path(found["expected"]) and data.is_relative_to(tmp_path) and data.name in (APP_NAME, "dexterity-assessment")
    assert Path(found["settings"]) == data / "settings.json"
    assert Path(found["library"]) == data / "results" and Path(found["models"]) == data / "models"
    # The web app is read from the unpacked files; nothing is kept in the program folder, which an update replaces.
    assert Path(found["root"]) == files.resolve() or Path(found["root"]) == files
    assert Path(found["program"]) == bundle.resolve()
    assert found["problems"] == []
    assert len(found["inside"]) == 1 and "program's own folder" in found["inside"][0]


def test_onnxruntime_is_told_not_to_report_to_microsoft_before_anything_loads_it():
    code = (f"import os, sys; sys.path.insert(0, {str(SRC)!r}); import ue_assess.config, ue_assess.pipeline, ue_assess.server.app, "
            "ue_assess.launcher; print(os.environ.get('ORT_DISABLE_TELEMETRY'), 'onnxruntime' in sys.modules)")
    env = {key: value for key, value in os.environ.items() if key != "ORT_DISABLE_TELEMETRY"}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env=env)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["1", "False"]


def test_in_the_installed_app_results_may_not_go_into_the_program_folder(tmp_path, monkeypatch):
    program = tmp_path / "Dexterity Assessment.app"
    monkeypatch.setattr(config, "INSTALLED", True)
    monkeypatch.setattr(config, "PROGRAM_FOLDER", program)
    assert settings_problems(Settings(library_folder=str(program / "Contents" / "results")))
    assert settings_problems(Settings(library_folder=str(tmp_path / "results"))) == []
    # The rule of a clone, results only in its library folder, does not apply to the installed app.
    assert settings_problems(Settings(library_folder=str(PROJECT_ROOT / "results"))) == []


# ---- port, lock, the running copy -------------------------------------------------------------


def test_the_port_used_last_time_is_taken_again_when_free_and_another_when_not():
    port = free_port()
    sock = launcher.bind_loopback(port)
    try:
        assert sock.getsockname() == ("127.0.0.1", port)
        other = launcher.bind_loopback(port)
        try:
            assert other.getsockname()[0] == "127.0.0.1" and other.getsockname()[1] != port
        finally:
            other.close()
    finally:
        sock.close()
    unnamed = launcher.bind_loopback(None)
    assert unnamed.getsockname()[0] == "127.0.0.1"
    unnamed.close()


def test_only_one_start_holds_the_lock_until_it_lets_go(tmp_path):
    first, second = launcher.InstanceLock(tmp_path / "app.lock"), launcher.InstanceLock(tmp_path / "app.lock")
    assert first.acquire()
    assert not second.acquire()
    first.release()
    assert second.acquire()
    second.release()
    first.release()  # letting go twice is harmless


class StandIn(BaseHTTPRequestHandler):
    """Answers /api/app as the app does, with the process number the test gives it."""

    pid = 0

    def do_GET(self):
        body = json.dumps({"name": APP_NAME, "version": "0", "pid": self.pid}).encode()
        self.send_response(200 if self.path == "/api/app" else 404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def stand_in():
    server = ThreadingHTTPServer(("127.0.0.1", 0), StandIn)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_a_second_start_finds_the_running_copy_by_its_port_and_process(tmp_path, stand_in):
    port = stand_in.server_address[1]
    StandIn.pid = 4242
    launcher.write_state(tmp_path, port=port, pid=4242)
    assert launcher.running_copy(tmp_path, wait_s=2) == f"http://127.0.0.1:{port}/"
    # Another process on that port is not this app's running copy.
    launcher.write_state(tmp_path, pid=99)
    started = time.monotonic()
    assert launcher.running_copy(tmp_path, wait_s=0.5) is None
    assert time.monotonic() - started < 5
    assert launcher.read_state(tmp_path) == {"port": port, "pid": 99}


def test_a_second_start_waits_for_a_first_one_still_loading_but_not_for_one_that_began_long_ago(tmp_path):
    port = free_port()
    StandIn.pid = 4343
    # The first start began a moment ago and does not answer yet: it is still loading.
    launcher.write_state(tmp_path, port=port, pid=4343, started=time.time())
    found = {}
    seeker = threading.Thread(target=lambda: found.update(url=launcher.running_copy(tmp_path, wait_s=0.5, starting_s=60)))
    seeker.start()
    time.sleep(2)
    assert seeker.is_alive(), "the second start gave up on a first start that was still loading"
    server = ThreadingHTTPServer(("127.0.0.1", port), StandIn)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        seeker.join(20)
        assert found["url"] == f"http://127.0.0.1:{port}/"
    finally:
        server.shutdown()
        server.server_close()
    # One that began an hour ago and does not answer gets only wait_s.
    launcher.write_state(tmp_path, started=time.time() - 3600)
    begun = time.monotonic()
    assert launcher.running_copy(tmp_path, wait_s=0.5, starting_s=60) is None
    assert time.monotonic() - begun < 10


def test_a_damaged_state_file_is_read_as_empty(tmp_path):
    (tmp_path / launcher.STATE_FILE).write_text("not json")
    assert launcher.read_state(tmp_path) == {}
    assert launcher.running_copy(tmp_path, wait_s=0) is None


# ---- the launcher as the built app runs it ----------------------------------------------------


def start_launcher(folder: Path, port: int, settings: Path, *extra: str, before: str = "") -> subprocess.Popen:
    """The launcher in a process of its own, with its data folder in ``folder`` and its port seeded; ``before`` is
    run first (to change one of its constants)."""
    launcher.write_state(folder, port=port)
    code = (f"import sys; sys.path.insert(0, {str(SRC)!r}); from pathlib import Path; import ue_assess.launcher as l; "
            f"l.DATA_ROOT = Path({str(folder)!r}); {before + '; ' if before else ''}"
            f"sys.exit(l.main(['--headless', '--no-browser', *{list(extra)!r}]))")
    return subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env={**os.environ, "UE_ASSESS_SETTINGS": str(settings)})


def ended(process: subprocess.Popen, seconds: float) -> str:
    """What a launcher in a process of its own said once it ended; stopped if it runs longer than ``seconds``, so that
    a failing test leaves no server behind."""
    try:
        return process.communicate(timeout=seconds)[0]
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()


def get(url: str, data: bytes | None = None) -> tuple[int, bytes]:
    with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=10) as answer:
        return answer.status, answer.read()


def wait_for(url: str, process: subprocess.Popen, seconds: float = 90.0) -> None:
    deadline = time.monotonic() + seconds
    while True:
        assert process.poll() is None, process.communicate()[0]
        try:
            get(url)
            return
        except OSError:
            assert time.monotonic() < deadline, "the launcher's server never answered"
            time.sleep(0.2)


def test_the_launcher_serves_the_app_on_the_loopback_address_runs_once_and_quits_from_the_page(tmp_path):
    folder, settings = tmp_path / "data folder", tmp_path / "settings.json"
    folder.mkdir()
    settings.write_text(json.dumps({"data_folders": [], "library_folder": str(tmp_path / "results"),
                                    "models_folder": str(tmp_path / "models")}))
    port = free_port()
    url = f"http://127.0.0.1:{port}/"
    first = start_launcher(folder, port, settings)
    try:
        wait_for(url + "api/app", first)
        status, page = get(url)
        assert status == 200 and b"<title>Dexterity assessment</title>" in page
        system = json.loads(get(url + "api/system")[1])
        assert system["can_quit"] is True and system["models_missing"]
        assert json.loads(get(url + "api/app")[1])["pid"] == first.pid
        state = launcher.read_state(folder)
        assert (state["port"], state["pid"]) == (port, first.pid) and time.time() - 120 < state["started"] <= time.time()
        # A second start finds this one, opens nothing (no browser here) and ends without a server of its own.
        second = start_launcher(folder, port, settings)
        ended(second, 60)
        assert second.returncode == 0
        # The page's Quit button.
        assert json.loads(get(url + "api/quit", data=b"")[1]) == {"quitting": True}
        assert first.wait(30) == 0
    finally:
        if first.poll() is None:
            first.kill()
            first.wait()
    assert {key: launcher.read_state(folder)[key] for key in ("port", "pid")} == {"port": port, "pid": None}
    assert "Quitting." in (folder / launcher.LOG_FILE).read_text()
    # The lock was given up: the next start takes it, on the same port.
    again = launcher.InstanceLock(folder / launcher.LOCK_FILE)
    assert again.acquire()
    again.release()
    with pytest.raises(OSError):
        get(url + "api/app")


def test_as_the_installed_app_the_launcher_keeps_everything_in_the_application_data_folder_and_exits_cleanly(tmp_path):
    # As PyInstaller starts it: sys.frozen set, the app's own files (webapp/) in sys._MEIPASS, no settings file named.
    home = tmp_path / "home"
    env = {key: value for key, value in os.environ.items() if key != "UE_ASSESS_SETTINGS"}
    env.update(HOME=str(home), LOCALAPPDATA=str(home / "local"), XDG_DATA_HOME=str(home / "xdg"))
    folder = app_data_folder(sys.platform, env, home)
    folder.mkdir(parents=True)
    port = free_port()
    launcher.write_state(folder, port=port)
    executable = tmp_path / "Dexterity Assessment.app" / "Contents" / "MacOS" / "Dexterity Assessment"
    code = (f"import sys; sys.frozen = True; sys._MEIPASS = {str(PROJECT_ROOT)!r}; sys.executable = {str(executable)!r}; "
            f"sys.path.insert(0, {str(SRC)!r}); import ue_assess.launcher as l; sys.exit(l.main(['--headless', '--no-browser']))")
    process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    try:
        wait_for(f"http://127.0.0.1:{port}/api/app", process)
        settings = json.loads(get(f"http://127.0.0.1:{port}/api/settings")[1])
        assert Path(settings["library_folder"]) == folder / "results" and Path(settings["models_folder"]) == folder / "models"
        get(f"http://127.0.0.1:{port}/api/quit", data=b"")
        said, _ = process.communicate(timeout=30)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    # What Python would print goes into app.log; nothing is left to fail on the way out.
    assert process.returncode == 0 and said == ""
    log = (folder / launcher.LOG_FILE).read_text()
    assert "Serving" in log and "Quitting." in log
    assert {key: launcher.read_state(folder)[key] for key in ("port", "pid")} == {"port": port, "pid": None}


def test_a_second_start_that_finds_the_app_running_but_not_answering_says_so_and_ends_with_an_error(tmp_path):
    folder, settings = tmp_path / "data folder", tmp_path / "settings.json"
    folder.mkdir()
    settings.write_text(json.dumps({"library_folder": str(tmp_path / "results"), "models_folder": str(tmp_path / "models")}))
    # A copy holds the lock, began an hour ago and does not answer.
    held = launcher.InstanceLock(folder / launcher.LOCK_FILE)
    assert held.acquire()
    try:
        port = free_port()
        launcher.write_state(folder, pid=4242, started=time.time() - 3600)
        process = start_launcher(folder, port, settings, before="l.FIND_RUNNING_S = 1.0")
        said = ended(process, 60)
    finally:
        held.release()
    assert process.returncode == 1 and "already running but does not answer" in said
    assert not (folder / launcher.LOG_FILE).exists()  # the running copy's log is left alone


def test_a_start_made_while_the_running_copy_quits_runs_the_app_itself(tmp_path):
    # The app opened again right after Quit, while the copy that ran was still stopping its analysis.
    folder, settings = tmp_path / "data folder", tmp_path / "settings.json"
    folder.mkdir()
    settings.write_text(json.dumps({"library_folder": str(tmp_path / "results"), "models_folder": str(tmp_path / "models")}))
    held = launcher.InstanceLock(folder / launcher.LOCK_FILE)
    assert held.acquire()
    launcher.write_state(folder, pid=4242, started=time.time())
    port = free_port()
    url = f"http://127.0.0.1:{port}/"
    process = start_launcher(folder, port, settings)
    try:
        time.sleep(2)
        assert process.poll() is None, "the second start ended while the copy that ran was still stopping"
        held.release()
        wait_for(url + "api/app", process)
        assert json.loads(get(url + "api/app")[1])["pid"] == process.pid
        get(url + "api/quit", data=b"")
        ended(process, 30)
    finally:
        held.release()
        if process.poll() is None:
            process.kill()
            process.wait()
    assert process.returncode == 0


def test_quitting_gives_up_the_lock_and_records_that_the_app_stopped(tmp_path):
    lock = launcher.InstanceLock(tmp_path / launcher.LOCK_FILE)
    assert lock.acquire()
    sock = launcher.bind_loopback(None)
    try:
        app = launcher.Launcher(sock, lock, tmp_path, open_browser=False, interactive=False)
        launcher.write_state(tmp_path, port=app.port, pid=os.getpid(), started=time.time())
        app.shutdown()
        app.shutdown()  # harmless twice
    finally:
        sock.close()
    other = launcher.InstanceLock(tmp_path / launcher.LOCK_FILE)
    assert other.acquire()
    other.release()
    assert launcher.read_state(tmp_path)["pid"] is None


def test_as_the_installed_app_what_python_prints_goes_into_app_log_and_is_written_out_when_quitting(tmp_path):
    folder = tmp_path / "data folder"
    folder.mkdir()
    # As PyInstaller starts it; it then ends with os._exit, which writes out nothing itself.
    code = (f"import os, sys; sys.frozen = True; sys._MEIPASS = {str(PROJECT_ROOT)!r}; sys.path.insert(0, {str(SRC)!r}); "
            f"from pathlib import Path; import ue_assess.launcher as l; folder = Path({str(folder)!r}); l._start_log(folder); "
            "print('printed by Python'); lock = l.InstanceLock(folder / l.LOCK_FILE); lock.acquire(); "
            "l.stop_workers = lambda: print('printed while quitting'); "
            "l.Launcher(l.bind_loopback(None), lock, folder, open_browser=False, interactive=False).shutdown(); os._exit(0)")
    env = {key: value for key, value in os.environ.items() if key != "UE_ASSESS_SETTINGS"}
    env.update(HOME=str(tmp_path / "home"), LOCALAPPDATA=str(tmp_path / "local"), XDG_DATA_HOME=str(tmp_path / "xdg"))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=env)
    assert done.returncode == 0 and done.stdout == "", done.stderr
    log = (folder / launcher.LOG_FILE).read_text()
    assert "printed by Python" in log and "printed while quitting" in log


def test_settings_that_cannot_be_used_stop_the_launcher_with_the_reason(tmp_path):
    folder, settings = tmp_path / "data folder", tmp_path / "settings.json"
    folder.mkdir()
    settings.write_text(json.dumps({"library_folder": "results", "frame_stride": 4}))
    process = start_launcher(folder, free_port(), settings)
    said = ended(process, 60)
    assert process.returncode == 1
    assert "cannot be used" in said and "must be a full path" in said and "frame stride" in said


# ---- quitting while a recording is analyzed ---------------------------------------------------


def test_quitting_stops_the_workers_keeps_finished_steps_and_drops_waiting_recordings(tmp_path, monkeypatch):
    library = tmp_path / "library"
    started = threading.Event()

    def analysis(entry, settings, force_from=None, progress=None, only=None, on_reopen=None):
        # As the hands step does: a worker process per camera, and the step marked failed when a worker dies.
        ws = Workspace.for_recording(library, entry.patient, entry.id)
        ws.mark("video", "done", "2 preview videos")
        ws.mark("hands", "running", progress=0.2)
        worker = multiprocessing.get_context("spawn").Process(target=time.sleep, args=(120,))
        worker.start()
        started.set()
        worker.join()
        ws.mark("hands", "failed", "BrokenProcessPool: a worker was stopped")
        raise jobs_module.StepFailed("a worker was stopped")

    monkeypatch.setattr(jobs_module, "process_recording", analysis)

    class Entry:
        def __init__(self, patient, recording):
            self.patient, self.id = patient, recording

    queue = JobQueue(lambda: Settings(library_folder=str(library)))
    queue.add(Entry("P1", "first"))
    queue.add(Entry("P1", "second"))
    assert started.wait(60)
    launcher.stop_analysis(queue, library, wait_s=30)
    assert multiprocessing.active_children() == []
    assert queue.snapshot()["running"] is None and queue.snapshot()["queued"] == []
    first = Workspace.for_recording(library, "P1", "first")
    assert first.step_state("video") == "done" and first.step_state("hands") == "waiting"
    assert not Workspace.for_recording(library, "P1", "second").status_path.exists()


def test_a_quit_asked_for_by_the_page_skips_the_question_and_one_asked_otherwise_asks_only_while_busy():
    class Jobs:
        state = {"running": None, "queued": []}

        def snapshot(self):
            return self.state

    class App:
        class state:
            jobs = Jobs()

    sock = launcher.bind_loopback(None)
    try:
        app = launcher.Launcher(sock, launcher.InstanceLock(Path(os.devnull)), Path("."), open_browser=False, interactive=False)
        asked = []

        def no(question, detail):
            asked.append(question)
            return False

        assert app.may_quit(no)  # no server yet: nothing to lose
        app.app = App()
        assert app.may_quit(no) and asked == []
        Jobs.state = {"running": {"patient": "P1", "recording": "r"}, "queued": []}
        assert not app.may_quit(no) and len(asked) == 1
        woken = []
        app.wake_quit = lambda: woken.append(True)
        app.request_quit()
        assert woken == [True] and app.may_quit(no) and len(asked) == 1
    finally:
        sock.close()


# ---- the build ----------------------------------------------------------------------------------


def test_the_build_tools_are_pinned_within_their_published_bounds():
    import tomllib

    from packaging.requirements import Requirement

    declared = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]["app"]
    pinned = {}
    for line in (PROJECT_ROOT / "packaging" / "requirements-app.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            requirement = Requirement(line)
            (version,) = (spec.version for spec in requirement.specifier if spec.operator == "==")
            pinned[requirement.name.lower()] = (version, requirement.marker)
    for line in declared:
        requirement = Requirement(line)
        version, marker = pinned[requirement.name.lower()]
        assert requirement.specifier.contains(version), f"{requirement.name} {version}"
        assert str(marker) == str(requirement.marker) or (marker is None and requirement.marker is None), requirement.name
