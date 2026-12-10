"""Command line entry point: ``python -m ue_assess <command>``.

    list                      show patients and their recordings
    process [patient ...]     analyze recordings (everything, or the named patients)
    serve                     start the web app
    download-models           fetch the hand model files (the only step that uses the internet)
    marker-board <file.svg>   write the optional printable marker board for camera calibration
"""

from __future__ import annotations

import argparse
import sys

from ue_assess.config import load_settings, settings_path, settings_problems
from ue_assess.io.data_folders import RecordingEntry, scan_data_folders
from ue_assess.pipeline import StepFailed, older_than_settings, process_recording
from ue_assess.workspace import STEPS, Workspace


def _list(args) -> int:
    settings = load_settings()
    if not settings.data_folders:
        print(f"No data folders are set. Add one on the app's Settings page, which saves it in {settings_path()}.")
        return 1
    for patient in scan_data_folders(settings.data_roots()):
        print(f"{patient.id}  ({len(patient.recordings)} recordings)")
        for r in patient.recordings:
            ws = Workspace.for_recording(settings.library, r.patient, r.id)
            # As in the app, a step computed with a different reference camera than
            # the one in Settings is out of date, and so is every step after it.
            moved = older_than_settings(ws, settings)
            stale = STEPS[STEPS.index(moved):] if moved else ()
            states = " ".join(f"{step}:{'outdated' if step in stale and ws.step_state(step) == 'done' else ws.step_state(step)}"
                              for step in STEPS)
            when = r.started_at.strftime("%Y-%m-%d %H:%M") if r.started_at else "unknown time"
            print(f"   {when}  {r.task_hint or '?':5} {r.duration_s or 0:6.1f}s  {r.id}   [{states}]")
    return 0


def _process(args) -> int:
    settings = load_settings()
    only = tuple(args.only) if args.only else None

    def chosen(r: RecordingEntry) -> bool:
        return (not args.patients or r.patient in args.patients) and (not args.recording or args.recording in r.id)

    batch = [r for patient in scan_data_folders(settings.data_roots()) for r in patient.recordings if chosen(r)]
    failures, force_from = 0, args.redo
    while batch:
        # A finished calibration can send other recordings of the same visit back to
        # calibration (pipeline.reopen_borrowers). They are analyzed again in a pass
        # of their own, so that the visit's calibrations do not depend on the order
        # in which its recordings were processed.
        reopened: list[RecordingEntry] = []
        for r in batch:
            failures += not _process_one(r, settings, force_from, only, reopened.append)
        force_from = None
        reopened = list({r.id: r for r in reopened}.values())
        for r in reopened:
            if not chosen(r):
                print(f"{r.patient} / {r.id} was sent back to calibration and is left for a later run.")
        batch = [r for r in reopened if chosen(r)]
    return 1 if failures else 0


def _process_one(r: RecordingEntry, settings, force_from: str | None, only: tuple[str, ...] | None, on_reopen) -> bool:
    """Analyze one recording, printing each step's progress on its own line and the reason when a changed review
    or reference camera makes a step run again. Returns False if a step failed."""
    print(f"{r.patient} / {r.id}")
    last = {"step": None}

    def show(step: str, fraction: float) -> None:
        if last["step"] not in (None, step):
            finished()
        last["step"] = step
        print(f"\r   {step}: {100 * fraction:3.0f}%", end="", flush=True)

    def finished() -> None:
        # A step reports its progress only now and then, so its line is completed
        # here once the next step has begun or the run has ended without a failure.
        print(f"\r   {last['step']}: 100%")

    try:
        ws = process_recording(r, settings, force_from=force_from, progress=show, only=only, on_reopen=on_reopen,
                               notice=lambda text: print(f"   {text}"))
    except StepFailed as exc:
        print(f"\n   FAILED: {exc}")
        return False
    if last["step"]:
        finished()
    for step, entry in ws.status().items():
        print(f"   {step:12} {entry['state']:8} {entry.get('message', '')}")
    return True


def _download_models(args) -> int:
    from ue_assess.pose.download import download_models

    return 1 if download_models(load_settings().models) else 0


def _marker_board(args) -> int:
    from pathlib import Path

    from ue_assess.geometry.markers import board_svg

    Path(args.file).write_text(board_svg())
    print(f"Wrote {args.file}. Print it at 100% (\"actual size\") and check the 100 mm line with a ruler.")
    return 0


def _serve(args) -> int:
    import uvicorn

    from ue_assess.server.app import create_app

    app = create_app()
    print(f"Open http://127.0.0.1:{args.port} in a browser. Press Ctrl+C here to stop.")
    # Loopback only: the app shows patient recordings and has no login, and its
    # check of where a request comes from stops browsers, not other programs.
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ue_assess", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list").set_defaults(run=_list)
    p = sub.add_parser("process")
    p.add_argument("patients", nargs="*", help="patient folder names; all patients when omitted")
    p.add_argument("--recording", help="only recordings whose id contains this text")
    p.add_argument("--redo", choices=STEPS, help="re-run this step and all later ones")
    p.add_argument("--only", nargs="+", choices=STEPS, help="run just these steps")
    p.set_defaults(run=_process)
    sub.add_parser("download-models").set_defaults(run=_download_models)
    p = sub.add_parser("marker-board")
    p.add_argument("file", help="where to write the printable board, e.g. marker_board.svg")
    p.set_defaults(run=_marker_board)
    p = sub.add_parser("serve")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(run=_serve)
    args = parser.parse_args(argv)
    if args.command != "marker-board":
        # The app refuses to save such settings, but settings.json may be edited by hand.
        problems = settings_problems(load_settings())
        if problems:
            print(f"The settings in {settings_path()} cannot be used. Correct them there, or delete the file to start "
                  "again from the defaults:", *problems, sep="\n   ", file=sys.stderr)
            return 1
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
