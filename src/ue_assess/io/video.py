"""Turn a camera's color frames into an MP4 the browser can play.

The raw recording is thousands of JPEG files. Browsers cannot scrub through those
smoothly, so each camera gets one H.264 preview video. The video holds exactly one
picture per distinct color frame, in order, at a fixed nominal rate; the real
capture time of every picture is saved alongside it. The app converts between "time
in the recording" and "position in this video" with that table, which keeps the two
cameras' videos lined up even though they started at different moments and dropped
different frames.
"""

from __future__ import annotations

import contextlib
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from ue_assess.io.recording import Camera, complete_jpeg
from ue_assess.workspace import write_json

# Nominal playback rate written into the file. The true timing comes from the
# frame-time table, so this only needs to be a rate every browser handles well.
NOMINAL_FPS = 60


def unreadable_frames_issue(count: int, total: int, when: str) -> str:
    """The remark shown in the app when ``count`` of ``total`` color images of a camera could not be read and the video
    repeats a neighbor in their place; ``when`` says when those images were taken, if not over the whole recording
    (" taken during the timed part")."""
    return (f"{count} of the camera's {total} color images{when} could not be read; the video repeats a neighboring image in "
            f"{'its' if count == 1 else 'their'} place")


def no_readable_image(table: dict) -> bool:
    """Whether a timing table written by ``write_preview_video`` says that none of the camera's color images could be read."""
    return len(table.get("stand_ins", [])) == table.get("frames")


def write_preview_video(camera: Camera, out_path: Path) -> dict:
    """Encode all distinct color frames of ``camera`` into ``out_path``.

    Returns the timing table that is also written next to the video as
    ``<name>.json``: nominal fps, frame count, picture width and height, each
    frame's time in seconds on the recording timeline, and under ``stand_ins`` the
    frames whose image could not be read (see ``unreadable_frames_issue``). A
    camera with no readable color image gets no video, and its table lists every
    frame under ``stand_ins`` (``no_readable_image``).
    """
    width, height = camera.calibration.color.width, camera.calibration.color.height
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".partial.mp4")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
        # The JPEG files are passed through untouched; ffmpeg decodes them itself.
        # Passing decoded pixels instead makes the video 2 to 3 gray levels darker
        # than the images.
        "-f", "image2pipe", "-c:v", "mjpeg", "-framerate", str(NOMINAL_FPS), "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        # A keyframe every quarter second, so stepping to any frame is quick.
        "-g", str(NOMINAL_FPS // 4), "-movflags", "+faststart", str(tmp),
    ]
    # On Windows a console program opens a console window of its own unless told not
    # to; the installed app has none, and the window would flash up for every camera.
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    # The video must hold exactly one picture per color frame, because everything
    # drawn over it is looked up by frame number. A frame whose image cannot be read
    # is shown as the nearest readable one: the one before it, or for unreadable
    # frames at the very start, the first readable one. An empty or cut-off JPEG
    # file would give ffmpeg no picture of its own, so every file is decoded here
    # first, as the hand detectors decode it.
    last_good, owed, stand_ins = None, 0, []
    try:
        for i in range(camera.n_color):
            data = _readable_jpeg(camera, i, width, height)
            if data is None:
                stand_ins.append(i)
            else:
                last_good = data
            if last_good is None:
                owed += 1
                continue
            for _ in range(owed + 1):
                process.stdin.write(last_good)
            owed = 0
        process.stdin.close()
        error = process.stderr.read().decode(errors="ignore")
        # Given no picture at all, ffmpeg has nothing to encode and says so.
        if process.wait() != 0 and last_good is not None:
            raise RuntimeError(f"ffmpeg could not encode {out_path.name}: {error.strip()[:300]}")
    except BrokenPipeError as exc:
        error = process.stderr.read().decode(errors="ignore")
        raise RuntimeError(f"ffmpeg stopped while encoding {out_path.name}: {error.strip()[:300]}") from exc
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        process.stderr.close()
        # After a broken pipe the writer still holds unsent bytes; flushing them into
        # the dead pipe would raise again and hide ffmpeg's message.
        with contextlib.suppress(BrokenPipeError):
            process.stdin.close()
    if last_good is None:
        # No video, and none left from an earlier run in its place.
        tmp.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)
    else:
        pictures = _pictures_in(tmp)
        if pictures != camera.n_color:
            raise RuntimeError(f"the preview video of camera {camera.serial} holds {pictures} pictures for {camera.n_color} color frames")
        tmp.replace(out_path)

    table = {
        "fps": NOMINAL_FPS,
        "frames": camera.n_color,
        "width": width,
        "height": height,
        "times": [round(float(t), 4) for t in camera.color_time],
        "stand_ins": stand_ins,
    }
    write_json(out_path.with_suffix(".json"), table)
    return table


def _readable_jpeg(camera: Camera, i: int, width: int, height: int) -> bytes | None:
    """The JPEG file of color frame ``i``, or None if it is missing, empty, cut off (``complete_jpeg``) or of another size."""
    try:
        data = camera.color_path(i).read_bytes()
    except OSError:
        return None
    picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if complete_jpeg(data) else None
    return data if picture is not None and picture.shape[:2] == (height, width) else None


def _pictures_in(path: Path) -> int:
    """Number of pictures in an MP4, from its index."""
    video = cv2.VideoCapture(str(path))
    try:
        return int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        video.release()
