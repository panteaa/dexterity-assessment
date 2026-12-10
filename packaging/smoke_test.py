"""Start the built app as a fresh installation, check what it serves, and quit it from the page.

    python packaging/smoke_test.py PROGRAM [--download | --models FOLDER] [--keep] [--port PORT]

PROGRAM is the built app: "Dexterity Assessment.app" on macOS, "Dexterity Assessment.exe"
(or its folder) on Windows. The app runs without a browser and without its Dock or tray
icon, with an application-data folder of its own in a temporary folder (HOME on macOS,
LOCALAPPDATA on Windows point there), on a free port chosen by the system. Checked: the app
contains LICENSE and the third-party notices; the page and the API answer on the loopback
address only; settings, results and model files default to the application-data
folder; the model files can be fetched from their publishers (--download, which uses
the internet) or copied from a folder (--models); a second start finds the first and
ends; the page's Quit stops the app, which then releases its lock and port. Exits 0
when every check passes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

APP_NAME = "Dexterity Assessment"
# A frozen app's first start reads hundreds of files, which a virus scanner may check one by one.
START_S = 300.0
DOWNLOAD_S = 600.0


def program_of(path: Path) -> Path:
    if path.suffix == ".app":
        return path / "Contents" / "MacOS" / APP_NAME
    if path.is_dir():
        return path / f"{APP_NAME}.exe"
    return path


def resources_of(program: Path) -> Path:
    """The folder of the built app that holds its data files (dexterity_assessment.spec)."""
    if sys.platform == "darwin":
        return program.parent.parent / "Resources"
    return program.parent / "_internal"


def data_folder(home: Path) -> tuple[dict, Path]:
    """An environment that puts the app's application-data folder inside ``home``, and that folder."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("UE_ASSESS_")}
    if sys.platform == "win32":
        env["LOCALAPPDATA"] = str(home / "AppData" / "Local")
        return env, home / "AppData" / "Local" / APP_NAME
    env["HOME"] = str(home)
    if sys.platform == "darwin":
        return env, home / "Library" / "Application Support" / APP_NAME
    env["XDG_DATA_HOME"] = str(home / ".local" / "share")
    return env, home / ".local" / "share" / "dexterity-assessment"


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def network_address() -> str:
    """This computer's address on its network, from the route to a documentation address (nothing is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("192.0.2.1", 9))
            return probe.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def call(url: str, body: dict | None = None, timeout: float = 30.0) -> tuple[int, object]:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as answer:
            raw = answer.read()
            status = answer.status
    except urllib.error.HTTPError as refused:
        raw, status = refused.read(), refused.code
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, raw.decode("utf-8", "replace")


def check(condition: bool, what: str) -> None:
    print(("ok    " if condition else "FAILED") + "  " + what, flush=True)
    if not condition:
        raise SystemExit(1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("program", type=Path)
    parser.add_argument("--download", action="store_true", help="fetch the model files from their publishers (uses the internet)")
    parser.add_argument("--models", type=Path, help="copy the model files from this folder")
    parser.add_argument("--keep", action="store_true", help="keep the temporary application-data folder")
    parser.add_argument("--port", type=int, help="the port to serve on (default: one the system finds free)")
    args = parser.parse_args()
    program = program_of(args.program.resolve())
    check(program.is_file(), f"the program is there: {program}")
    notices = resources_of(program) / "THIRD-PARTY-NOTICES.txt"
    check((resources_of(program) / "LICENSE").is_file() and "MIT License" in (resources_of(program) / "LICENSE").read_text(encoding="utf-8"),
          "the app holds the project's LICENSE")
    check(notices.is_file() and all(part in notices.read_text(encoding="utf-8") for part in ("numpy", "2. The ffmpeg program", "ffmpeg -L")),
          "the app holds the third-party notices, the ffmpeg program's among them")

    home = Path(tempfile.mkdtemp(prefix="ue-assess-smoke-"))
    env, folder = data_folder(home)
    folder.mkdir(parents=True)
    port = args.port or free_port()
    # The app reuses the port it had last time, which is stored here.
    (folder / "launcher.json").write_text(json.dumps({"port": port}), encoding="utf-8")
    url = f"http://127.0.0.1:{port}/"
    log = home / "program output.txt"
    started = time.monotonic()
    with open(log, "w") as output:
        app = subprocess.Popen([str(program), "--headless", "--no-browser"], env=env, stdout=output, stderr=output)
    try:
        while True:
            if app.poll() is not None:
                print(log.read_text(errors="replace"))
                print((folder / "app.log").read_text(errors="replace") if (folder / "app.log").exists() else "(no app.log)")
                check(False, f"the app kept running (it ended with {app.returncode})")
            try:
                status, identity = call(url + "api/app", timeout=2)
                if status == 200:
                    break
            except OSError:
                pass
            if time.monotonic() - started > START_S:
                check(False, f"the app answered within {START_S:.0f} s")
            time.sleep(0.5)
        print(f"        answered after {time.monotonic() - started:.1f} s on {url}")
        check(identity == {"name": APP_NAME, "version": identity.get("version"), "pid": app.pid}, "it says it is this app")

        status, page = call(url)
        check(status == 200 and "<title>Dexterity assessment</title>" in page, "the web app's page is served")
        status, system = call(url + "api/system")
        check(status == 200 and system["can_quit"] is True, "the page is offered a Quit button")
        status, settings = call(url + "api/settings")
        check(Path(settings["library_folder"]) == folder / "results" and Path(settings["models_folder"]) == folder / "models",
              "results and model files default to the application-data folder")
        # A page from another site cannot call the app through the browser.
        request = urllib.request.Request(url + "api/settings", headers={"Origin": "http://elsewhere.example"})
        try:
            urllib.request.urlopen(request, timeout=10)
            refused = False
        except urllib.error.HTTPError as answer:
            refused = answer.code == 403
        check(refused, "a request from another site's page is refused")
        address = network_address()
        if address.startswith("127."):
            print("        (no network address of this computer to try the port on)")
        else:
            try:
                socket.create_connection((address, port), timeout=2).close()
                reachable = True
            except OSError:
                reachable = False
            check(not reachable, f"the app cannot be reached at this computer's network address {address}")

        status, models = call(url + "api/models")
        check(status == 200 and len(models["missing"]) == 3, f"a fresh installation lacks the model files: {models['missing']}")
        if args.download:
            status, models = call(url + "api/models/download", {})
            check(status == 200, "the download starts")
            deadline = time.monotonic() + DOWNLOAD_S
            while models["download"]["state"] == "running" and time.monotonic() < deadline:
                time.sleep(1)
                models = call(url + "api/models")[1]
            check(models["download"]["state"] == "done" and models["missing"] == [],
                  f"the model files were downloaded and checked: {models['download']}")
        elif args.models:
            status, models = call(url + "api/models/copy", {"folder": str(args.models.resolve())})
            check(status == 200 and models["missing"] == [], f"the model files were copied and checked: {models}")
        if args.download or args.models:
            check(call(url + "api/system")[1]["models_missing"] == [], "the app no longer asks for model files")

        second = subprocess.run([str(program), "--headless", "--no-browser"], env=env, capture_output=True, timeout=120)
        check(second.returncode == 0 and app.poll() is None, "a second start finds the running app and ends")

        status, answer = call(url + "api/quit", {})
        check(status == 200 and answer == {"quitting": True}, "the page's Quit is accepted")
        try:
            code = app.wait(60)
        except subprocess.TimeoutExpired:
            code = None
        check(code == 0, f"the app quit by itself (exit code {code})")
        state = json.loads((folder / "launcher.json").read_text(encoding="utf-8"))
        check(state.get("port") == port and state.get("pid", 0) is None, "it recorded that it stopped")
        check("Quitting." in (folder / "app.log").read_text(encoding="utf-8"), "app.log says so")
        try:
            call(url + "api/app", timeout=2)
            still = True
        except OSError:
            still = False
        check(not still, "nothing answers on its port any more")
        print(f"        {sum(1 for _ in folder.rglob('*'))} files in {folder}")
    finally:
        if app.poll() is None:
            app.kill()
            app.wait()
        if args.keep:
            print(f"Kept {home}")
        else:
            shutil.rmtree(home, ignore_errors=True)
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
