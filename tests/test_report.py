"""The clinician's note and the question box, on made-up results and a stand-in for the language model."""

import json
import re
import threading
import urllib.error
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from ue_assess import compare, report
from ue_assess.config import Settings
from ue_assess.model import ESTIMATED, MEASURED, UNAVAILABLE, UNRELIABLE

WITH_MODEL = Settings(ollama_model="qwen3:8b")
REAL_CALL = report._call  # before any test puts a stand-in in its place
# The function that talks to the language model program, before the tests put stand-ins in its place.
REAL_CALL = report._call
PEGS = "9 placed, 9 taken out"
NO_SIGNAL = "The start is taken from the first reach toward the board."
HIDDEN = "The last peg was hidden while it was put back."
# What tasks.fdt._counts says of the total with penalties until penalties are entered.
NO_PENALTIES = "No penalties have been entered; this is the time without any."
# Why measures.py calls the time per peg and the opening of the hand estimated in the demo recording of the test.
LOOSE = "The moment of each event is known only to within about 0.3 s either way, because the peg or block was hidden while it happened."
TIP_HIDDEN = ("At most of the moments used, one of the two fingertips was hidden from one of the cameras, behind the hand or the apparatus, "
              "and that camera could only guess where it was.")
NOT_REWORDED = "The facts found stand as the software wrote them: sentences of this kind are never given to the language model to reword."


# ---------------------------------------------------------------------------
# Made-up results
# ---------------------------------------------------------------------------


def value(number, unit="s", status=MEASURED, *reasons):
    return {"value": number, "unit": unit, "status": status, "reasons": list(reasons)}


def measure(label, shown, n=None, spread=None, headline=True):
    return {"key": label.lower().replace(" ", "_"), "label": label, "group": "Movement", "value": shown, "definition": "",
            "n": n, "spread": spread, "headline": headline}


def quality_item(label, status, text, affects_score=True):
    return {"key": label.lower(), "label": label, "status": status, "text": text, "affects_score": affects_score}


def recording(started, test="9HPT", hand="right", score=None, *, label="Time to complete", ended="completed", progress=PEGS, counts=None,
              measures=(), checks=(), review=None, source="detected", attempts=()):
    """A result.json with the fields the note reads. ``test`` None makes a recording in which no test was recognized."""
    name = "recording_" + started.replace("-", "").replace(":", "").replace("T", "_")
    task = {"task": None, "selection": {"source": "none"}}
    if test:
        task = {"task": test, "outcome_label": label, "outcome": score, "counts": counts or {}, "attempts": list(attempts),
                "trial": {"status": ended, "progress": progress, "start": 2.5, "end": 24.25, "start_source": "auto", "end_source": "auto"},
                "selection": {"source": source}}
    return {"recording": {"id": name + "-0a1b2c", "patient": "Jamie Doe", "name": name, "started_at": started},
            "tested_hand": {"index": 0, "side": hand, "source": "detected"}, "task": task, "measures": list(measures),
            "quality": {"overall": MEASURED, "items": list(checks)}, "review": review or {}}


def fdt():
    """A Functional Dexterity Test as its detector and the measures give it, before any penalties are entered: an
    estimated time, the counts beside it, the headline measures and a quality remark."""
    return recording(
        "2026-11-24T12:35:55", "FDT", "right", value(21.75, "s", ESTIMATED, NO_SIGNAL, HIDDEN), label="Time to turn all pegs",
        progress="16 of 16 pegs turned",
        # Without penalties the total is the time itself, and the rate is worked out from it (tasks.fdt._counts).
        counts={"pegs_turned": value(16.0, "pegs"), "peg_places": value(16.0, "pegs"),
                "total_with_penalties_s": value(21.75, "s", ESTIMATED, NO_SIGNAL, HIDDEN, NO_PENALTIES),
                "pegs_per_second": value(0.736, "pegs/s", ESTIMATED, NO_SIGNAL, HIDDEN, NO_PENALTIES)},
        # The hand stays over the board in this test, so the measures of movements are unavailable and not headline ones.
        measures=[
            measure("Time per peg turned", value(1.3, "s", ESTIMATED, LOOSE), n=15, spread=[1.2, 1.433]),
            measure("Widest thumb-to-index opening", value(49.2, "mm", ESTIMATED, TIP_HIDDEN), n=14, spread=[45.5, 53.1]),
        ],
        checks=[quality_item("Cameras", MEASURED, "Both cameras agree on where the hand is."),
                quality_item("Hand tracking", ESTIMATED, "The tested hand was tracked to within 15 mm for 85% of the timed part (60% by both cameras). "
                                                         "Movement measures cover only the tracked part.", affects_score=False)])


def unfinished_fdt():
    """The test of ``fdt()`` in a recording that ends after 12 pegs: there is no time, nor anything worked out from it
    (tasks.fdt._outcome and _counts)."""
    result = fdt()
    why = "Only 12 of 16 pegs were seen turned, so there is no time for the whole board."
    result["task"].update(outcome=value(None, "s", UNAVAILABLE, why), counts={
        "pegs_turned": value(12.0, "pegs"), "peg_places": value(16.0, "pegs"),
        "total_with_penalties_s": value(None, "s", UNAVAILABLE, "There is no time to add penalties to."),
        "pegs_per_second": value(None, "pegs/s", UNAVAILABLE, why)})
    result["task"]["trial"].update(status="recording ended", progress="12 of 16 pegs turned", end=None)
    return result


def blocks():
    """A Box and Blocks recording with the counts its detector reports beside the score."""
    reach = "The start is taken from the first reach into the compartment holding the blocks."
    return recording(
        "2026-11-24T12:33:01", "BBT", "right", value(47.0, "blocks", ESTIMATED, reach), label="Blocks in 60 s",
        progress="47 blocks carried in the 60 seconds",
        counts={"transfers_in_recording": value(48.0, "blocks"), "blocks_not_counted": value(0.0, "blocks"),
                "single_channel": value(0.0, "blocks")})


def three_visits():
    """The same test and hand on three days, given out of order."""
    def moving(seconds, handling):
        return [measure("Movement time", value(seconds), n=30, spread=[seconds - 0.04, seconds + 0.06]),
                measure("Share of time spent handling", value(handling, "%"), n=29),
                measure("Smoothness (SPARC)", value(-1.5 - seconds, ""), n=30, headline=False)]
    return [
        recording("2026-03-15T09:58:03", score=value(27.5), measures=moving(0.49, 30.2)),
        recording("2026-03-01T10:00:12", score=value(30.0), measures=moving(0.52, 31.0)),
        recording("2026-03-08T10:02:40", score=value(24.0, "s", ESTIMATED, NO_SIGNAL), measures=moving(0.47, 28.5)),
    ]


def troubled_series():
    """Five recordings of one test and hand, of which only two have a score that can be compared and are not excluded."""
    return [
        recording("2026-05-04T14:00:00", hand="left", score=value(52.3, "s", UNRELIABLE, "The last peg was hidden for 3.1 s.")),
        recording("2026-05-11T14:03:00", hand="left", score=value(47.8)),
        recording("2026-05-18T14:01:00", hand="left", score=value(None, "s", UNAVAILABLE, "The test was not completed: 6 placed, 0 taken out."),
                  ended="stopped early", progress="6 placed, 0 taken out"),
        recording("2026-05-25T14:02:00", hand="left", score=value(44.1), review={"excluded": True}),
        recording("2026-06-01T14:00:00", hand="left", score=value(43.0)),
    ]


def mixed_tests():
    blocks = dict(label="Blocks in 60 s", hand="left")
    return [
        recording("2026-04-02T09:00:10", score=value(28.4)),
        recording("2026-04-02T09:06:05", "BBT", score=value(23.0, "blocks"), progress="23 blocks carried in the 60 seconds", **blocks),
        recording("2026-04-09T09:08:44", "BBT", score=value(35.0, "blocks"), progress="35 blocks carried in the 60 seconds", **blocks),
        recording("2026-04-09T09:12:20", None),
    ]


def texts(note, section=None):
    return [s["text"] for s in note["sentences"] if section in (None, s["section"])]


def table(note, title):
    return next(t for t in note["tables"] if t["title"] == title)


# ---------------------------------------------------------------------------
# A stand-in for the language model
# ---------------------------------------------------------------------------


class Ollama:
    """Answers like the language model program: one installed model, and a rewording of each draft line.

    ``reply`` maps line ids to sentences. Left out, every line comes back as it was
    sent, which is a rewording that passes the check. A string is sent back as it is.
    """

    def __init__(self, reply=None, *, installed=({"name": "qwen3:8b"},), thinking=None, **counts):
        self.reply, self.installed, self.thinking, self.requests = reply, installed, thinking, []
        self.counts = {"done_reason": "stop", "prompt_eval_count": 600, "eval_count": 120, **counts}

    def __call__(self, url, timeout, body=None):
        self.requests.append((url, body))
        if body is None:
            return {"models": self.installed}
        reply = self.reply
        if reply is None:
            reply = dict(line.split(": ", 1) for line in body["messages"][1]["content"].split("\n")[1:])
        message = {"role": "assistant", "content": reply if isinstance(reply, str) else json.dumps(reply)}
        if self.thinking:
            message["thinking"] = self.thinking
        return {"message": message, **self.counts}

    @property
    def sent(self):
        """Everything that went to the model, as one text."""
        return json.dumps([body for _, body in self.requests if body], ensure_ascii=False)


@pytest.fixture(autouse=True)
def no_language_model(monkeypatch):
    """No test may reach a real language model; those that need one put a stand-in in its place."""
    def refuse(url, timeout, body=None):
        raise AssertionError(f"unexpected request to {url}")
    monkeypatch.setattr(report, "_call", refuse)


@pytest.fixture
def ollama(monkeypatch):
    def install(*args, **kwargs):
        stand_in = Ollama(*args, **kwargs)
        monkeypatch.setattr(report, "_call", stand_in)
        return stand_in
    return install


# ---------------------------------------------------------------------------
# The note written by code
# ---------------------------------------------------------------------------


def test_one_recording_is_described_sentence_by_sentence():
    note = report.build([fdt()], Settings())
    it = "the recording of Nov 24, 2026, 12:35 PM"
    assert [(s["section"], s["text"]) for s in note["sentences"]] == [
        ("Recordings", "The recording of Nov 24, 2026, 12:35 PM shows the Functional Dexterity Test done with the right hand."),
        ("Recordings", f"The test in {it} was completed (16 of 16 pegs turned)."),
        ("Scores", f"Time to turn all pegs in {it}: 21.75 s (estimated)."),
        ("Scores", f"Pegs turned in {it}: 16 pegs."),
        ("Scores", f"Peg places on the board in {it}: 16 pegs."),
        ("Scores", f"Total with penalties in {it}: 21.75 s (estimated)."),
        ("Scores", f"Pegs per second in {it}: 0.736 pegs/s (estimated)."),
        # Why the time and the values derived from it are not plainly measured; a reason they share is listed once.
        ("Scores", f"Time to turn all pegs, total with penalties and pegs per second in {it} (estimated): {NO_SIGNAL}"),
        ("Scores", f"Time to turn all pegs, total with penalties and pegs per second in {it} (estimated): {HIDDEN}"),
        ("Scores", f"Total with penalties and pegs per second in {it} (estimated): {NO_PENALTIES}"),
        ("Movement measures", f"Time per peg turned in {it}: 1.3 s (estimated; median, n = 15; interquartile range 1.2 to 1.433 s)."),
        ("Movement measures", f"Widest thumb-to-index opening in {it}: 49.2 mm (estimated; median, n = 14; interquartile range 45.5 to 53.1 mm)."),
        ("What limits trust", f"The quality checks raised nothing that bears on the score in {it}."),
        # Why the movement measures are not plainly measured.
        ("What limits trust", f"Time per peg turned in {it} (estimated): {LOOSE}"),
        ("What limits trust", f"Widest thumb-to-index opening in {it} (estimated): {TIP_HIDDEN}"),
        # A check that does not bear on the score, without a status the score would seem to share.
        ("Also noted", f"Hand tracking in {it}: The tested hand was tracked to within 15 mm for 85% of the timed part (60% by both cameras). "
                       "Movement measures cover only the tracked part."),
    ]
    assert [s["id"] for s in note["sentences"]] == [f"s{k}" for k in range(1, 17)]
    # One recording has nothing to be compared with, so there is no table.
    assert note["tables"] == []
    assert all(s["recordings"] == [note["recordings"][0]["id"]] for s in note["sentences"])


def test_under_its_recordings_heading_a_sentence_does_not_name_the_recording_again():
    result = fdt()
    result["review"] = {"note": "Dropped one peg", "marks": [{"t": 12.4, "label": "regrasp"}], "reviewer": "RN", "excluded": True}
    note = report.build([result], Settings())
    short = [s["short"] for s in note["sentences"]]
    assert not any("the recording of" in text.lower() for text in short)
    assert short[:3] == ["This recording shows the Functional Dexterity Test done with the right hand.",
                         "The test was completed (16 of 16 pegs turned).",
                         "This recording is marked as excluded by the clinician and is left out of the comparisons."]
    for text in ("Time to turn all pegs: 21.75 s (estimated).",
                 f"Time to turn all pegs, total with penalties and pegs per second (estimated): {NO_SIGNAL}",
                 "Clinician's note by RN: Dropped one peg.", "Clinician's mark by RN at 12.40 s: regrasp."):
        assert text in short

    # A sentence about two recordings has to name them, whatever heading it is under.
    change = next(s for s in report.build(three_visits(), Settings())["sentences"] if s["section"] == "Change over time")
    assert change["short"] == change["text"] and len(change["recordings"]) == 2


def test_the_note_names_the_patient_the_recordings_and_what_the_tool_is():
    note = report.build(three_visits(), Settings())
    assert note["patient"] == "Jamie Doe"
    assert (datetime.now() - datetime.fromisoformat(note["generated"])).total_seconds() < 60
    assert note["recordings"] == [
        {"id": f"recording_{stamp}-0a1b2c", "name": f"recording_{stamp}", "started_at": started, "when": when, "task": "9HPT", "hand": "right"}
        for stamp, started, when in (("20260301_100012", "2026-03-01T10:00:12", "Mar 1, 2026, 10:00 AM"),
                                     ("20260308_100240", "2026-03-08T10:02:40", "Mar 8, 2026, 10:02 AM"),
                                     ("20260315_095803", "2026-03-15T09:58:03", "Mar 15, 2026, 9:58 AM"))]
    assert note["prose"] is None
    assert note["notice"] == ("Research measurement tool, not a medical device. Results must be checked by a clinician against the "
                              "recordings. Reference values for these measures in children with cerebral palsy do not exist.")


def test_times_of_day_are_on_the_twelve_hour_clock_as_everywhere_in_the_app_and_seconds_tell_two_of_one_minute_apart():
    times = report.recording_times([{"name": "a", "started_at": "2026-11-24T12:35:04"}, {"name": "b", "started_at": "2026-11-24T00:05:00"},
                                    {"name": "c", "started_at": "2026-11-25T17:30:59"}, {"name": "d", "started_at": None}])
    assert times == ["Nov 24, 2026, 12:35 PM", "Nov 24, 2026, 12:05 AM", "Nov 25, 2026, 5:30 PM", "unknown date (d)"]
    assert report.recording_times([{"name": "a", "started_at": "2026-11-24T09:05:04"}, {"name": "b", "started_at": "2026-11-24T09:05:40"}]) == [
        "Nov 24, 2026, 9:05:04 AM", "Nov 24, 2026, 9:05:40 AM"]
    # A question may state the time either way.
    note = report._Note([recording("2026-04-09T17:30:00", score=value(30.0)), recording("2026-04-09T09:12:00", score=value(31.0))])
    assert report.recordings_asked("What was the score at 17:30?", note) == report.recordings_asked("What was the score at 5:30 PM?", note) == {1}


@pytest.mark.parametrize("progress, told", [("done", "was completed."), ("Completed.", "was completed."), ("", "was completed."),
                                            (PEGS, f"was completed ({PEGS}).")])
def test_how_a_test_ended_has_no_parenthesis_that_only_says_it_again(progress, told):
    note = report.build([recording("2026-02-03T11:00:00", score=value(30.0), progress=progress)], Settings(), form="narrative")
    assert texts(note, "Recordings")[1] == f"The test in the recording of Feb 3, 2026, 11:00 AM {told}"
    written = [s["text"] for section in note["sections"] for s in section["sentences"]]
    assert f"The test {told}" in written and not any("()" in text or "(done)" in text for text in written)


def test_recordings_of_one_test_and_hand_are_compared_with_the_first():
    note = report.build(three_visits(), Settings())
    first, second, third = "Mar 1, 2026, 10:00 AM", "Mar 8, 2026, 10:02 AM", "Mar 15, 2026, 9:58 AM"
    assert texts(note, "Change over time") == [
        f"Nine-Hole Peg Test, right hand, time to complete: 30 s in the recording of {first} and 24 s (estimated) in the recording of "
        f"{second}, 6 s faster (-20%).",
        f"Nine-Hole Peg Test, right hand, time to complete: 30 s in the recording of {first} and 27.5 s in the recording of {third}, "
        "2.5 s faster (-8.3%).",
        compare.MEASUREMENT_ERROR_NOTES["9HPT"],
    ]
    assert table(note, "Nine-Hole Peg Test, right hand: change from the first recording that can be compared") == {
        "title": "Nine-Hole Peg Test, right hand: change from the first recording that can be compared",
        "columns": ["Result", "From", "First value", "To", "Later value", "Change", "Change in percent"],
        "rows": [["Time to complete", first, "30 s", second, "24 s (estimated)", "-6 s", "-20%"],
                 ["Time to complete", first, "30 s", third, "27.5 s", "-2.5 s", "-8.3%"],
                 ["Movement time", first, "0.52 s", second, "0.47 s", "-0.05 s", "-9.6%"],
                 ["Movement time", first, "0.52 s", third, "0.49 s", "-0.03 s", "-5.8%"],
                 ["Share of time spent handling", first, "31%", second, "28.5%", "-2.5 percentage points", "-8.1%"],
                 ["Share of time spent handling", first, "31%", third, "30.2%", "-0.8 percentage points", "-2.6%"]],
    }
    # Each recording is still described on its own, in the order they were made.
    assert texts(note, "Scores") == [
        f"Time to complete in the recording of {first}: 30 s.",
        f"Time to complete in the recording of {second}: 24 s (estimated).",
        f"Time to complete in the recording of {second} (estimated): {NO_SIGNAL}",
        f"Time to complete in the recording of {third}: 27.5 s.",
    ]


@pytest.mark.parametrize("unit, before, after, described", [
    ("s", 30.0, 34.5, "4.5 s slower (+15%)"),
    ("s", 30.0, 30.0, "no change"),
    ("blocks", 23.0, 35.0, "12 more blocks (+52.2%)"),
    ("blocks", 23.0, 22.0, "1 fewer block (-4.3%)"),
    ("blocks", 0.0, 5.0, "5 more blocks"),  # no percentage of nothing
])
def test_a_change_in_score_is_told_in_the_tests_own_terms(unit, before, after, described):
    test, label = ("9HPT", "Time to complete") if unit == "s" else ("BBT", "Blocks in 60 s")
    note = report.build([recording("2026-02-03T11:00:00", test, score=value(before, unit), label=label),
                         recording("2026-03-03T11:00:00", test, score=value(after, unit), label=label)], Settings())
    assert texts(note, "Change over time")[0].endswith(f", {described}.")


def test_different_tests_and_hands_are_never_compared_with_each_other():
    note = report.build(mixed_tests(), Settings())
    assert texts(note, "Recordings") == [
        "The recording of Apr 2, 2026, 9:00 AM shows the Nine-Hole Peg Test done with the right hand.",
        f"The test in the recording of Apr 2, 2026, 9:00 AM was completed ({PEGS}).",
        "The recording of Apr 2, 2026, 9:06 AM shows the Box and Blocks Test done with the left hand.",
        "The test in the recording of Apr 2, 2026, 9:06 AM was completed (23 blocks carried in the 60 seconds).",
        "The recording of Apr 9, 2026, 9:08 AM shows the Box and Blocks Test done with the left hand.",
        "The test in the recording of Apr 9, 2026, 9:08 AM was completed (35 blocks carried in the 60 seconds).",
        "No test was recognized in the recording of Apr 9, 2026, 9:12 AM.",
        "The right hand was tracked in the recording of Apr 9, 2026, 9:12 AM.",
    ]
    assert texts(note, "Change over time") == [
        "Box and Blocks Test, left hand, blocks in 60 s: 23 blocks in the recording of Apr 2, 2026, 9:06 AM and 35 blocks in the "
        "recording of Apr 9, 2026, 9:08 AM, 12 more blocks (+52.2%).",
        compare.MEASUREMENT_ERROR_NOTES["BBT"],
    ]
    assert [t["title"] for t in note["tables"]] == ["Box and Blocks Test, left hand: change from the first recording that can be compared"]


@pytest.mark.parametrize("ended, progress, told", [
    ("stopped early", "5 placed, 0 taken out", "was stopped early (5 placed, 0 taken out)"),
    ("recording ended", "6 placed, 0 taken out when the recording ended",
     "was still under way when the recording ended (6 placed, 0 taken out when the recording ended)"),
])
def test_a_test_that_was_not_finished_is_reported_with_how_far_it_got(ended, progress, told):
    why = f"The test was not completed: {progress}."
    note = report.build([recording("2026-02-03T11:00:00", score=value(None, "s", UNAVAILABLE, why), ended=ended, progress=progress)], Settings())
    assert texts(note, "Recordings") == ["The recording of Feb 3, 2026, 11:00 AM shows the Nine-Hole Peg Test done with the right hand.",
                                         f"The test in the recording of Feb 3, 2026, 11:00 AM {told}."]
    assert texts(note, "Scores") == [
        "Time to complete in the recording of Feb 3, 2026, 11:00 AM: unavailable.",
        f"Time to complete in the recording of Feb 3, 2026, 11:00 AM (unavailable): {why}",
    ]


def test_equipment_on_the_table_without_an_attempt_is_not_reported_as_a_test_done():
    why = "No peg was seen in the board."
    seen = "no peg was seen in the board"
    note = report.build([recording("2026-02-03T11:00:00", score=value(None, "s", UNAVAILABLE, why), ended="not found", progress=seen)], Settings())
    assert texts(note, "Recordings") == [
        "The equipment for the Nine-Hole Peg Test was seen in the recording of Feb 3, 2026, 11:00 AM.",
        "No attempt at the test was found in the recording of Feb 3, 2026, 11:00 AM (no peg was seen in the board).",
        "The right hand was tracked in the recording of Feb 3, 2026, 11:00 AM.",
    ]
    assert texts(note, "Scores") == [
        "Time to complete in the recording of Feb 3, 2026, 11:00 AM: unavailable.",
        f"Time to complete in the recording of Feb 3, 2026, 11:00 AM (unavailable): {why}",
    ]


def test_unreliable_and_unavailable_scores_are_reported_but_never_compared():
    note = report.build(troubled_series(), Settings())
    assert texts(note, "Scores") == [
        "Time to complete in the recording of May 4, 2026, 2:00 PM: 52.3 s (unreliable).",
        "Time to complete in the recording of May 4, 2026, 2:00 PM (unreliable): The last peg was hidden for 3.1 s.",
        "Time to complete in the recording of May 11, 2026, 2:03 PM: 47.8 s.",
        "Time to complete in the recording of May 18, 2026, 2:01 PM: unavailable.",
        "Time to complete in the recording of May 18, 2026, 2:01 PM (unavailable): The test was not completed: 6 placed, 0 taken out.",
        "Time to complete in the recording of May 25, 2026, 2:02 PM: 44.1 s.",
        "Time to complete in the recording of Jun 1, 2026, 2:00 PM: 43 s.",
    ]
    # The second recording is the first whose score can be compared, so the last is compared with it.
    assert texts(note, "Change over time") == [
        "Time to complete in the recording of May 4, 2026, 2:00 PM: unreliable, not compared.",
        "Time to complete in the recording of May 18, 2026, 2:01 PM: unavailable, not compared.",
        "Nine-Hole Peg Test, left hand, time to complete: 47.8 s in the recording of May 11, 2026, 2:03 PM and 43 s in the recording of "
        "Jun 1, 2026, 2:00 PM, 4.8 s faster (-10%).",
        compare.MEASUREMENT_ERROR_NOTES["9HPT"],
    ]
    assert table(note, "Nine-Hole Peg Test, left hand: change from the first recording that can be compared")["rows"] == [
        ["Time to complete", "May 11, 2026, 2:03 PM", "47.8 s", "Jun 1, 2026, 2:00 PM", "43 s", "-4.8 s", "-10%"]]


def test_an_excluded_recording_is_listed_as_excluded_and_left_out_of_comparisons():
    note = report.build(troubled_series(), Settings())
    excluded = "the recording of May 25, 2026, 2:02 PM"
    assert f"{report._capital(excluded)} is marked as excluded by the clinician and is left out of the comparisons." in texts(note, "Recordings")
    assert sum("is marked as excluded" in text for text in texts(note, "Recordings")) == 1
    assert not any(excluded in text for text in texts(note, "Change over time"))

    # Excluded as the earliest of three, it is not what the others are compared with.
    third, first, second = three_visits()
    first["review"] = {"excluded": True}
    note = report.build([first, second, third], Settings())
    assert texts(note, "Change over time")[0] == (
        "Nine-Hole Peg Test, right hand, time to complete: 24 s (estimated) in the recording of Mar 8, 2026, 10:02 AM and 27.5 s in the "
        "recording of Mar 15, 2026, 9:58 AM, 3.5 s slower (+14.6%).")
    # With one of two excluded there is nothing left to compare.
    note = report.build([first, second], Settings())
    assert texts(note, "Change over time") == []


def test_the_clinicians_own_score_stands_beside_the_automatic_one():
    result = fdt()
    result["review"] = {"clinician_score": {"value": 21.3, "unit": "s", "method": "stopwatch"}}
    note = report.build([result], Settings())
    it = "the recording of Nov 24, 2026, 12:35 PM"
    assert texts(note, "Scores")[:3] == [
        f"Time to turn all pegs in {it}: 21.75 s (estimated).",
        f"Clinician's own score in {it}: 21.3 s (stopwatch).",
        f"Pegs turned in {it}: 16 pegs.",
    ]

    # Entered for a recording in which no test was recognized, it is still reported.
    unread = recording("2026-11-24T12:33:01", None, review={"clinician_score": {"value": 31.0, "unit": "blocks", "method": ""}})
    assert texts(report.build([unread], Settings()), "Scores") == ["Clinician's own score in the recording of Nov 24, 2026, 12:33 PM: 31 blocks."]


def test_what_the_clinician_entered_and_corrected_is_reported_as_theirs():
    result = recording("2026-11-24T12:35:55", score=value(21.3), source="clinician", review={
        "note": "Used the other hand\nto steady the board", "reviewer": "RN",
        "marks": [{"t": 12.4, "label": "dropped a peg"}, {"t": 18.057, "label": "looked away."}, {"t": 20.0, "label": ""}]})
    result["tested_hand"]["source"] = "clinician"
    result["task"]["trial"].update(start_source="clinician", end_source="clinician")
    note = report.build([result], Settings())
    it = "the recording of Nov 24, 2026, 12:35 PM"
    assert texts(note, "Recordings")[2:] == [f"The test in {it} was chosen by the clinician.", f"The hand in {it} was set by the clinician."]
    assert texts(note, "Scores")[-1] == f"The start and the end of the timed trial in {it} were set by the clinician."
    # Moments on the recording are written as the app writes them under the videos, to the hundredth of a second.
    assert texts(note, "Clinician's notes") == [
        f"Clinician's note by RN on {it}: Used the other hand to steady the board.",
        f"Clinician's mark by RN in {it} at 12.40 s: dropped a peg.",
        f"Clinician's mark by RN in {it} at 18.06 s: looked away.",
        f"Clinician's mark by RN in {it} at 20.00 s.",
    ]

    result["task"]["trial"]["end_source"] = "auto"
    result["task"]["selection"]["source"] = "folder name"
    note = report.build([result], Settings())
    assert f"The test in {it} was taken from the name of its folder; the video alone did not settle it." in texts(note, "Recordings")
    assert texts(note, "Scores")[-1] == f"The start of the timed trial in {it} was set by the clinician."


def test_a_recording_with_several_attempts_says_which_one_was_scored():
    attempts = [{"start": 1.0, "end": 9.0, "status": "completed", "progress": PEGS, "by": "another person"},
                {"start": 12.5, "end": 34.25, "status": "completed", "progress": PEGS, "by": "patient"}]
    note = report.build([recording("2026-11-24T12:35:55", score=value(21.75), attempts=attempts)], Settings())
    assert texts(note, "Recordings")[2] == ("The recording of Nov 24, 2026, 12:35 PM holds 2 attempts at the test; the one reported here runs "
                                            "from 2.50 s to 24.25 s on the recording.")

    # The scored attempt has no end when the recording stopped during it.
    unfinished = recording("2026-11-24T12:35:55", score=value(None, "s", UNAVAILABLE), ended="recording ended", attempts=attempts)
    unfinished["task"]["trial"]["end"] = None
    assert texts(report.build([unfinished], Settings()), "Recordings")[2] == "The recording of Nov 24, 2026, 12:35 PM holds 2 attempts at the test."


def test_every_recording_gets_a_line_on_what_limits_trust():
    clean = recording("2026-11-24T12:33:01", score=value(30.0),
                      checks=[quality_item("Cameras", MEASURED, "Both cameras agree on where the hand is.")])
    doubtful = recording("2026-11-24T12:35:55", score=value(28.0), checks=[
        quality_item("Cameras", UNRELIABLE, "The two cameras could not be related to each other in this recording"),
        quality_item("Hand tracking", MEASURED, "The tested hand was tracked to within 15 mm for 98% of the timed part (95% by both cameras).")])
    assert texts(report.build([doubtful, clean], Settings()), "What limits trust") == [
        "The quality checks raised nothing that bears on the score in the recording of Nov 24, 2026, 12:33 PM.",
        "Cameras in the recording of Nov 24, 2026, 12:35 PM (unreliable): The two cameras could not be related to each other in this recording.",
    ]


def test_what_does_not_bear_on_the_score_is_noted_apart_without_a_status():
    remark = "The recording holds 2 attempts at the test; attempt 2 is the one reported."
    dropped = "12 of the camera's 1572 color images could not be read; the video repeats a neighboring image in their place"
    result = recording("2026-11-24T12:35:55", score=value(24.05, "s", ESTIMATED, NO_SIGNAL), checks=[
        quality_item("Cameras", MEASURED, "Both cameras agree on where the hand is."),
        quality_item("Side camera", ESTIMATED, dropped[:1].upper() + dropped[1:] + ".", affects_score=False),
        quality_item("Test", ESTIMATED, "The board was moved during the recording, by up to 14 mm."),
        quality_item("Test", ESTIMATED, remark, affects_score=False)])
    note = report.build([result], Settings())
    it = "the recording of Nov 24, 2026, 12:35 PM"
    assert texts(note, "What limits trust") == [f"Test in {it} (estimated): The board was moved during the recording, by up to 14 mm."]
    assert texts(note, "Also noted") == [f"Side camera in {it}: 12 of the camera's 1572 color images could not be read; the video repeats a "
                                         "neighboring image in their place.", f"Test in {it}: {remark}"]
    # Under the recording's heading, as the note page shows it.
    assert [s["short"] for s in note["sentences"] if s["section"] == "Also noted"][1] == f"Test: {remark}"
    # A question about them gets them.
    assert facts("Were there any remarks?", [result]) == texts(note, "Also noted")
    # With only remarks, nothing affects the score.
    result["quality"]["items"] = [item for item in result["quality"]["items"] if not item["affects_score"]]
    assert texts(report.build([result], Settings()), "What limits trust") == [
        f"The quality checks raised nothing that bears on the score in {it}."]


def test_a_request_of_the_quality_panel_is_told_as_a_fact_and_a_note_keeps_no_instructions():
    def asking(key, label, status, text, affects_score=True):
        return {**quality_item(label, status, text, affects_score), "key": key, "asks": True}
    result = recording("2026-11-24T12:35:55", score=value(24.05, "s", ESTIMATED, NO_SIGNAL), checks=[
        asking("task_check", "Test", ESTIMATED, "The hand at the pegs was recognized as the left one at 3 events and as the right one at "
                                                "5 events. Please check whether both hands were used."),
        asking("task_check", "Test", ESTIMATED, "Either two hands took part or the tracking mixed them up; please check in the video."),
        asking("task_check", "Test", ESTIMATED, "Please check that the test had begun at 3.1 s."),
        asking("cameras", "Cameras", UNRELIABLE, "The two cameras could not be related to each other in this recording, so only one is used "
                                                 "for 3D. Check that both cameras see the whole working area."),
        asking("side", "Left or right", ESTIMATED, "Whether this is a left or a right hand could not be told. Please choose the hand.",
               affects_score=False),
        asking("other_hands", "Other hands", ESTIMATED, "2 events in the timed part were made by another person's hand and are not "
                                                        "counted. Please check in the video whether another hand helped with the test.",
               affects_score=False)])
    note = report.build([result], Settings())
    it = "the recording of Nov 24, 2026, 12:35 PM"
    assert texts(note, "What limits trust")[:4] == [
        f"Test in {it} (estimated): The hand at the pegs was recognized as the left one at 3 events and as the right one at 5 events. "
        "The software asked for a check of whether both hands were used.",
        f"Test in {it} (estimated): Either two hands took part or the tracking mixed them up; the software asked for a check in the video.",
        f"Test in {it} (estimated): The software asked for a check that the test had begun at 3.1 s.",
        f"Cameras in {it} (unreliable): The two cameras could not be related to each other in this recording, so only one is used for 3D. "
        "The software asked for a check that both cameras see the whole working area."]
    assert texts(note, "Also noted") == [
        f"Left or right in {it}: Whether this is a left or a right hand could not be told.",
        f"Other hands in {it}: 2 events in the timed part were made by another person's hand and are not counted. The software asked for "
        "a check in the video of whether another hand helped with the test."]
    assert not any(re.search(r"\b(?:please|choose)\b|(?:^|[.;:] )check\b", s["text"], re.IGNORECASE) for s in note["sentences"])


def test_recordings_are_told_apart_by_the_second_or_by_name_when_they_must_be():
    same_minute = [recording("2026-11-24T12:35:04.933948", score=value(30.0)), recording("2026-11-24T12:35:55.538440", "FDT", score=value(21.75))]
    note = report.build(same_minute, Settings())
    assert [r["when"] for r in note["recordings"]] == ["Nov 24, 2026, 12:35:04 PM", "Nov 24, 2026, 12:35:55 PM"]

    undated = recording("2026-11-24T12:35:04", score=value(30.0))
    undated["recording"].update(started_at=None, name="visit 3 left")
    note = report.build([undated, recording("2026-11-24T12:35:55", score=value(28.0))], Settings())
    assert [r["when"] for r in note["recordings"]] == ["unknown date (visit 3 left)", "Nov 24, 2026, 12:35 PM"]

    # Two copies of one recording start in the same second.
    original = recording("2026-11-24T12:35:04", score=value(30.0))
    copy = recording("2026-11-24T12:35:04", score=value(30.0))
    copy["recording"].update(id="copy-9f8e7d", name="copy of 123504")
    note = report.build([original, copy], Settings())
    assert [r["when"] for r in note["recordings"]] == ["Nov 24, 2026, 12:35:04 PM (recording_20261124_123504)",
                                                       "Nov 24, 2026, 12:35:04 PM (copy of 123504)"]


def test_no_hand_and_a_test_this_code_has_no_name_for_still_give_a_note():
    result = recording("2026-11-24T12:35:55", "ARAT", hand=None, score=value(41.0, "points"), label="Score", ended="paused", progress="")
    note = report.build([result], Settings())
    assert texts(note, "Recordings") == ["The recording of Nov 24, 2026, 12:35 PM shows the ARAT.",
                                         "The test in the recording of Nov 24, 2026, 12:35 PM ended as: paused."]
    assert texts(note, "Scores") == ["Score in the recording of Nov 24, 2026, 12:35 PM: 41 points."]


@pytest.mark.parametrize("number, printed", [(47.0, "47"), (1.3, "1.3"), (29.9996, "30"), (0.0625, "0.063"), (-1.7445, "-1.744"), (-0.0004, "0")])
def test_numbers_are_rounded_as_the_app_rounds_them(number, printed):
    # webapp/js/format.js prints Math.round(number * 1000) / 1000: three decimals at most, a half going up.
    assert report._number(number) == printed


# ---------------------------------------------------------------------------
# Agreement with the comparison view, and the wording
# ---------------------------------------------------------------------------


def later_blocks():
    """A second Box and Blocks recording, a week after ``blocks()``, with more carries outside the test and more seen one way only."""
    result = blocks()
    result["recording"].update(id="recording_20261201_123301-3d4e5f", name="recording_20261201_123301", started_at="2026-12-01T12:33:01")
    result["task"]["outcome"] = value(45.0, "blocks", ESTIMATED, *result["task"]["outcome"]["reasons"])
    result["task"]["counts"].update(transfers_in_recording=value(95.0, "blocks"), single_channel=value(9.0, "blocks"))
    return result


@pytest.mark.parametrize("results", [three_visits(), troubled_series(), mixed_tests(), [fdt()], [blocks(), later_blocks()]],
                         ids=["visits", "troubled", "mixed", "one", "blocks"])
def test_every_change_in_the_note_is_the_one_the_comparison_gives(results):
    note = report.build(results, Settings())
    groups = compare.compare(results)["groups"]

    # The tables hold one row for each change the comparison reports in a score, a count of the patient's performance or a headline measure.
    given = [(row["label"], change) for group in groups for row in group["rows"]
             if (row["group"] == "Test score" and not row["diagnostic"]) or row["headline"] for change in row["change"] if change]
    stated = [row for t in note["tables"] if ": change from" in t["title"] for row in t["rows"]]
    assert [row[0] for row in stated] == [label for label, _ in given]
    for row, (_, change) in zip(stated, given):
        assert float(row[5].split()[0]) == change["absolute"]
        assert (float(row[6].rstrip("%")) if row[6] else None) == change["percent"]  # no percent of nothing
        # The two values the row names are the two the change lies between.
        assert float(row[4].split()[0].rstrip("%")) - float(row[2].split()[0].rstrip("%")) == pytest.approx(change["absolute"])

    # The sentences state each change in a score, and only those, between the same two values.
    scores = [change for group in groups for change in group["rows"][0]["change"] if change]
    told = [s.text for s in report._Note(results).sentences if s.section == "Change over time" and s.subjects and len(s.about) == 2]
    assert len(told) == len(scores)
    for text, change in zip(told, scores):
        first, later, size, percent = map(float, re.search(r": ([\d.]+) .* and ([\d.]+) .*, ([\d.]+) .* \(([-+][\d.]+)%\)\.$", text).groups())
        assert (later - first, size, percent) == (pytest.approx(change["absolute"]), abs(change["absolute"]), change["percent"])


def test_counts_that_describe_the_recording_are_told_but_left_out_of_the_tables_of_change():
    note = report.build([blocks(), later_blocks()], Settings())
    # The carries in the whole recording and those seen one way only describe the session and the evidence, not the patient.
    (changes,) = note["tables"]
    assert [row[0] for row in changes["rows"]] == ["Blocks in 60 s", "Blocks not counted"]
    assert "Carries in the whole recording in the recording of Dec 1, 2026, 12:33 PM: 95 blocks." in texts(note, "Scores")


def test_a_check_that_bears_on_the_score_is_told_with_it_and_keeps_it_out_of_the_comparison():
    table = quality_item("Table", UNRELIABLE, "The flat surface taken for the table is not one the hand worked on, so it may be a wall or "
                                              "the floor. Heights above the table, and with them the reading of the test, may be wrong.")
    results = [recording("2026-11-24T12:35:04", score=value(24.05)), recording("2026-12-24T12:35:04", score=value(20.0), checks=[table])]
    later = "the recording of Dec 24, 2026, 12:35 PM"
    note = report.build(results, Settings())
    summary = [s.text for s in report._Note(results).sentences if s.summary]
    # The detector's own reading was plainly measured; the check says it may be wrong, and the summary repeats that and why.
    assert f"Time to complete in {later}: 20 s (unreliable)." in summary
    assert f"Table in {later} (unreliable): {table['text']}" in summary
    # The note says why once, under what limits trust; and a question about the score gets it.
    assert texts(note, "Scores")[1:] == [f"Time to complete in {later}: 20 s (unreliable)."]
    assert facts("Why is the time to complete unreliable?", results) == [f"Time to complete in {later}: 20 s (unreliable).",
                                                                         f"Table in {later} (unreliable): {table['text']}",
                                                                         f"Time to complete in {later}: unreliable, not compared."]
    assert texts(note, "Change over time") == [f"Time to complete in {later}: unreliable, not compared."]
    assert note["tables"] == []


def test_a_reason_of_the_score_that_a_check_says_again_is_given_once():
    why = "Two people's hands worked at the board; the larger was taken as the patient's."
    who = {**quality_item("Test", ESTIMATED, f"{why} Please check who did the test."), "key": "task_check", "asks": True}
    one_view = {**quality_item("Test", ESTIMATED, "Only one camera saw the board, so no peg event could be confirmed by a second view."),
                "key": "task_note"}
    result = recording("2026-11-24T12:35:55", score=value(24.0, "s", ESTIMATED, NO_SIGNAL, why), checks=[who, one_view],
                       counts={"pegs_placed": value(9.0, "pegs", ESTIMATED, why)})
    note = report.build([result], Settings())
    it = "the recording of Nov 24, 2026, 12:35 PM"
    # The score keeps the reason that no check repeats; the check and the note appear under what limits trust, each once.
    assert texts(note, "Scores") == [f"Time to complete in {it}: 24 s (estimated).", f"Pegs placed in {it}: 9 pegs (estimated).",
                                     f"Time to complete in {it} (estimated): {NO_SIGNAL}"]
    checked = f"Test in {it} (estimated): {why} The software asked for a check of who did the test."
    assert texts(note, "What limits trust") == [checked, f"Test in {it} (estimated): {one_view['text']}"]
    assert sum(why in text for text in texts(note)) == 1
    # A question about a count that shares its reason with a check gets the check, not the note that only affects the score.
    assert facts("Why are the pegs placed estimated?", [result]) == [f"Pegs placed in {it}: 9 pegs (estimated).", checked]
    # Where the test has no score, the summary leaves out the check: it limits nothing the summary reports.
    unscored = recording("2026-11-24T12:35:55", score=value(None, "s", UNAVAILABLE, "The test was not completed."), checks=[who])
    assert [s.text for s in report._Note([unscored]).sentences if s.summary and why in s.text] == []


def test_with_one_camera_what_it_costs_is_told_once_by_the_cameras_item():
    alone = quality_item("Cameras", ESTIMATED, "Only one camera was recorded. Hand positions come from its depth sensor alone and are less exact.")
    at_dish = "Only one camera saw the hand at the dish when the test started and ended, so that could not be checked against a second view."
    on_board = "Only one camera saw the board, so no peg event could be confirmed by a second view."
    result = recording("2026-11-24T12:35:55", score=value(24.0, "s", ESTIMATED, NO_SIGNAL, at_dish), checks=[alone],
                       counts={"pegs_placed": value(9.0, "pegs", ESTIMATED, on_board)})
    result["cameras"] = [{"serial": "900000000001", "used_for_3d": True}]
    note = report.build([result], Settings())
    it = "the recording of Nov 24, 2026, 12:35 PM"
    cameras = f"Cameras in {it} (estimated): {alone['text']}"
    assert texts(note, "Scores") == [f"Time to complete in {it}: 24 s (estimated).", f"Pegs placed in {it}: 9 pegs (estimated).",
                                     f"Time to complete in {it} (estimated): {NO_SIGNAL}"]
    assert texts(note, "What limits trust") == [cameras] and sum("one camera" in text for text in texts(note)) == 1
    # The count whose reason it was is one of the values the cameras item is about; another check is not.
    result["quality"]["items"].append(quality_item("Test", ESTIMATED, "The board was moved at 12 s."))
    assert facts("Why are the pegs placed estimated?", [result]) == [f"Pegs placed in {it}: 9 pegs (estimated).", cameras]


def test_with_two_cameras_what_one_of_them_alone_saw_stays_with_the_score():
    rough = quality_item("Cameras", ESTIMATED, "The two cameras agree only roughly on where the hand is. Positions are usable but less exact than usual.")
    last_peg = "Only one camera saw the last peg turned."
    result = recording("2026-11-24T12:35:55", "FDT", score=value(21.75, "s", ESTIMATED, NO_SIGNAL, last_peg), label="Time to turn all pegs",
                       checks=[rough])
    result["cameras"] = [{"serial": "900000000001", "used_for_3d": True}, {"serial": "900000000002", "used_for_3d": True}]
    it = "the recording of Nov 24, 2026, 12:35 PM"
    assert f"Time to turn all pegs in {it} (estimated): {last_peg}" in texts(report.build([result], Settings()), "Scores")


def test_box_and_blocks_scores_counted_over_different_lengths_of_time_are_not_compared():
    def counted(started, blocks, seconds):
        return recording(started, "BBT", score=value(blocks, "blocks"), label=f"Blocks in {seconds} s", progress=f"{blocks:g} blocks carried")
    note = report.build([counted("2026-11-24T12:33:01", 47.0, 60), counted("2026-12-01T12:33:01", 26.0, 30),
                         counted("2026-12-08T12:33:01", 50.0, 60)], Settings())
    # Each score goes by its own name.
    assert texts(note, "Scores") == ["Blocks in 60 s in the recording of Nov 24, 2026, 12:33 PM: 47 blocks.",
                                     "Blocks in 30 s in the recording of Dec 1, 2026, 12:33 PM: 26 blocks.",
                                     "Blocks in 60 s in the recording of Dec 8, 2026, 12:33 PM: 50 blocks."]
    assert texts(note, "Change over time") == [
        "Box and Blocks Test, right hand: blocks in 60 s and blocks in 30 s are different scores, so recordings scored one way are not "
        "compared with those scored another.",
        "Box and Blocks Test, right hand, blocks in 60 s: 47 blocks in the recording of Nov 24, 2026, 12:33 PM and 50 blocks in the "
        "recording of Dec 8, 2026, 12:33 PM, 3 more blocks (+6.4%).",
        compare.MEASUREMENT_ERROR_NOTES["BBT"],
    ]
    assert [t["title"] for t in note["tables"]] == [
        "Box and Blocks Test, right hand, blocks in 60 s: change from the first recording that can be compared"]


def test_a_headline_measure_taken_from_another_point_of_the_hand_is_not_compared_and_the_note_says_why():
    def moving(seconds, point):
        taken = measure("Movement time", value(seconds, "s", MEASURED if point == "wrist" else ESTIMATED), n=30)
        return [{**taken, "point": point}]
    results = [recording("2026-03-01T10:00:12", score=value(30.0), measures=moving(0.483, "wrist")),
               recording("2026-03-08T10:02:40", score=value(28.0), measures=moving(0.517, "center of the palm"))]
    note = report.build(results, Settings())
    assert [row[0] for t in note["tables"] for row in t["rows"]] == ["Time to complete"]
    assert ("Movement time in the recording of Mar 8, 2026, 10:02 AM came from the center of the palm, and in the recording of "
            "Mar 1, 2026, 10:00 AM from the wrist; values taken from different points of the hand are not compared.") in texts(note, "Change over time")


def test_the_penalties_the_clinician_entered_are_part_of_the_change_and_the_summary():
    def turned(started, seconds, total, *reasons, review=None):
        counts = {"total_with_penalties_s": value(total, "s", ESTIMATED if review is None else MEASURED, *reasons)}
        return recording(started, "FDT", score=value(seconds), label="Time to turn all pegs", progress="16 of 16 pegs turned", counts=counts,
                         review=review)
    first = turned("2026-11-24T12:35:55", 23.01, 23.01, "No penalties have been entered; this is the time without any.")
    # With penalties entered, the total has the time's status and reasons (tasks.fdt._counts).
    second = turned("2026-12-01T12:35:55", 21.0, 36.0, review={"penalties": {"supination": 0, "board_touch": 3, "drop": 0}})
    a, b = "the recording of Nov 24, 2026, 12:35 PM", "the recording of Dec 1, 2026, 12:35 PM"
    note = report.build([first, second], Settings())
    # The time got shorter; the score the test is read by, the time with penalties, got longer.
    changes = [f"Functional Dexterity Test, right hand, time to turn all pegs: 23.01 s in {a} and 21 s in {b}, 2.01 s faster (-8.7%).",
               f"Functional Dexterity Test, right hand, total with penalties: 23.01 s (estimated) in {a} and 36 s in {b}, 12.99 s slower (+56.5%)."]
    assert texts(note, "Change over time")[:2] == changes
    summary = [s.text for s in report._Note([first, second]).sentences if s.summary]
    assert f"Total with penalties in {b}: 36 s." in summary and all(change in summary for change in changes)
    # Where the total is the time itself, it is not repeated.
    assert f"Total with penalties in {a}: 23.01 s (estimated)." not in summary
    same = [turned("2026-11-24T12:35:55", 23.01, 23.01), turned("2026-12-01T12:35:55", 21.0, 21.0)]
    assert not any("total with penalties" in text for text in texts(report.build(same, Settings()), "Change over time"))


def test_the_clinicians_own_scores_are_compared_and_a_change_the_other_way_is_pointed_out():
    results = [recording("2026-11-24T12:35:04", score=value(24.05), review={"clinician_score": {"value": 22.0, "unit": "s", "method": "stopwatch"}}),
               recording("2026-12-24T12:35:04", score=value(21.0), review={"clinician_score": {"value": 27.5, "unit": "s", "method": "stopwatch"}})]
    a, b = "the recording of Nov 24, 2026, 12:35 PM", "the recording of Dec 24, 2026, 12:35 PM"
    note = report.build(results, Settings())
    told = [f"Nine-Hole Peg Test, right hand, time to complete: 24.05 s in {a} and 21 s in {b}, 3.05 s faster (-12.7%).",
            f"Nine-Hole Peg Test, right hand, clinician's own score: 22 s in {a} and 27.5 s in {b}, 5.5 s slower (+25%).",
            f"Nine-Hole Peg Test, right hand: from {a} to {b}, the software's score and the clinician's own score changed in opposite directions.",
            compare.MEASUREMENT_ERROR_NOTES["9HPT"]]
    assert texts(note, "Change over time") == told
    assert all(text in [s.text for s in report._Note(results).sentences if s.summary] for text in told)
    assert [row[0] for row in note["tables"][0]["rows"]] == ["Time to complete", "Clinician's own score"]
    # Each own score is still reported once, next to the software's, with how it was taken.
    assert texts(note, "Scores") == [f"Time to complete in {a}: 24.05 s.", f"Clinician's own score in {a}: 22 s (stopwatch).",
                                     f"Time to complete in {b}: 21 s.", f"Clinician's own score in {b}: 27.5 s (stopwatch)."]
    for text in texts(note):
        assert not report.BANNED.search(text.lower()), text


def test_scores_and_counts_are_the_rows_of_the_comparison_in_its_order():
    note = report.build([fdt()], Settings())
    rows = [row for row in compare.compare([fdt()])["groups"][0]["rows"] if row["group"] == "Test score"]
    # The values come first, one sentence each; the reasons behind them follow.
    stated = [text.split(" in the recording")[0] for text in texts(note, "Scores")[:len(rows)]]
    assert stated == [row["label"] for row in rows]


def test_the_note_passes_no_verdict_and_gives_no_diagnosis_cause_or_advice():
    for results in (three_visits(), troubled_series(), mixed_tests(), [fdt()]):
        for text in texts(report.build(results, Settings())):
            # A reason is quoted after its status as the detector, the measures or a quality check wrote it, and may say
            # why a value is less exact ("because the peg or block was hidden"): that is about the recording, not the patient.
            written = re.sub(r" \((?:estimated|unreliable|unavailable)\): .*$", "", text)
            assert not report.BANNED.search(written.lower()), text


# ---------------------------------------------------------------------------
# The summary paragraph: rewording and the check on it
# ---------------------------------------------------------------------------

DRAFT = ("The recording of Nov 24, 2026, 12:35 PM shows the Functional Dexterity Test done with the right hand. "
         "The test in the recording of Nov 24, 2026, 12:35 PM was completed (16 of 16 pegs turned). "
         "Time to turn all pegs in the recording of Nov 24, 2026, 12:35 PM: 21.75 s (estimated).")
FAITHFUL = ("In recording A, the Functional Dexterity Test was done with the right hand and was completed (16 of 16 pegs turned); "
            "the time to turn all pegs was 21.75 s (estimated).")
# Why the score is not plainly measured. The summary states it as the note does: it is never reworded.
WHY_ESTIMATED = (f" Time to turn all pegs, total with penalties and pegs per second in the recording of Nov 24, 2026, 12:35 PM (estimated): {NO_SIGNAL}"
                 f" Time to turn all pegs, total with penalties and pegs per second in the recording of Nov 24, 2026, 12:35 PM (estimated): {HIDDEN}")


def test_no_summary_is_asked_for_unless_wanted(ollama):
    program = ollama()
    assert report.build([fdt()], WITH_MODEL)["prose"] is None
    assert program.requests == []


def test_a_faithful_rewording_is_kept_and_gets_its_dates_back(ollama):
    ollama({"s1": FAITHFUL})
    prose = report.build([fdt()], WITH_MODEL, with_prose=True)["prose"]
    assert prose == {
        "text": "In the recording of Nov 24, 2026, 12:35 PM, the Functional Dexterity Test was done with the right hand and was completed "
                "(16 of 16 pegs turned); the time to turn all pegs was 21.75 s (estimated)." + WHY_ESTIMATED,
        "model": "qwen3:8b", "sentences_kept": 1, "sentences_replaced": 0, "status": "checked",
        "detail": "Every sentence of the language model passed the check.",
    }


def test_a_rewording_keeps_every_number_of_the_summary_and_never_sees_what_is_only_noted(ollama):
    program = ollama()  # every line comes back as it was sent, which passes the check
    remark = "The recording holds 2 attempts at the test; attempt 2 is the one reported."
    result = fdt()
    result["quality"]["items"] += [quality_item("Test", ESTIMATED, "The board was pushed at about 3.5 s, by about 9 mm."),
                                   quality_item("Test", ESTIMATED, remark, affects_score=False)]
    prose = report.build([result], WITH_MODEL, with_prose=True)["prose"]
    summary = " ".join(s.text for s in report._Note([result]).sentences if s.summary)
    assert prose["status"] == "checked" and prose["sentences_replaced"] == 0
    assert Counter(report._NUMBER.findall(prose["text"])) == Counter(report._NUMBER.findall(summary))
    assert "attempts" not in program.sent and "85%" not in program.sent and "9 mm" not in program.sent


def test_a_recording_gets_its_date_back_with_a_capital_only_where_a_sentence_begins(ollama):
    test, time = "the Functional Dexterity Test was done with the right hand", "the time to turn all pegs was 21.75 s (estimated)"
    ollama({"s1": f"For Recording A, {test}. recording A was completed (16 of 16 pegs turned) and {time}."})
    assert report.build([fdt()], WITH_MODEL, with_prose=True)["prose"]["text"] == (
        f"For the recording of Nov 24, 2026, 12:35 PM, {test}. "
        f"The recording of Nov 24, 2026, 12:35 PM was completed (16 of 16 pegs turned) and {time}." + WHY_ESTIMATED)


@pytest.mark.parametrize("returned", [
    FAITHFUL.replace("16 of 16", "Sixteen of sixteen"),  # numbers spelled out are the same numbers
    FAITHFUL.replace("In recording A, the", "The").replace("was done", "was done in recording A"),
    FAITHFUL.replace("21.75 s", "21.75\N{NO-BREAK SPACE}s"),  # a space that does not break is a space
    "Recording A showed the Functional Dexterity Test, done with the right hand; it was completed (16 of 16 pegs turned) "
    "and the time to turn all pegs was 21.75 s (estimated).",
    "In recording A the Functional Dexterity Test was done with the right hand. The test was completed (16 of 16 pegs turned). "
    "The time to turn all pegs was 21.75 s (estimated).",
])
def test_other_faithful_wordings_pass_too(ollama, returned):
    ollama({"s1": returned})
    assert report.build([fdt()], WITH_MODEL, with_prose=True)["prose"]["sentences_kept"] == 1


@pytest.mark.parametrize("returned, fault", [
    (FAITHFUL.replace("21.75", "21.57"), "a number in it differed"),
    (FAITHFUL.replace("21.75 s", "21.75"), 'it changed or dropped "21.75 s (estimated)"'),
    (FAITHFUL.replace("21.75 s", "21.75 seconds"), 'it changed or dropped "21.75 s (estimated)"'),
    (FAITHFUL.replace("16 of 16 pegs turned", "16 of 16 pegs turned over"), 'it added the word "over"'),
    (FAITHFUL.replace("16 of 16 pegs turned", "16 of 16 pegsturned"), 'it changed or dropped "16 of 16 pegs turned"'),
    (FAITHFUL.replace(" (estimated)", ""), 'it changed or dropped "21.75 s (estimated)"'),
    (FAITHFUL.replace("(16 of", "(an estimated 16 of"), 'it added or dropped the word "estimated"'),
    (FAITHFUL.replace("the time to turn", "a good time to turn"), 'it used "good"'),
    (FAITHFUL.replace("and was completed", "and was not completed"), 'it added or dropped the word "not"'),
    (FAITHFUL.replace("right hand", "left hand"), 'it changed or dropped "right hand"'),
    (FAITHFUL.replace("the time to turn all pegs was", "the result was"), 'it added the word "result"'),
    # Every word and number is there, but the value does not directly follow the name of what was timed.
    (FAITHFUL.replace("the time to turn all pegs was 21.75 s (estimated)", "all pegs turned in time, the test was 21.75 s (estimated)"),
     'it did not keep "Time to turn all pegs" next to its value'),
    (FAITHFUL.replace("was completed", "was completed quickly"), 'it added the word "quickly"'),
    (FAITHFUL.replace("and was completed", "but was completed"), 'it added the word "but"'),
    (FAITHFUL.replace("was completed", "was completed (хорошо)"), 'it added the word "хорошо"'),  # "well", in another script
    # Signs say things too: less than, about, a negative number written with a dash, a question.
    (FAITHFUL.replace("was 21.75 s", "was <21.75 s"), 'it added the sign "<"'),
    (FAITHFUL.replace("was 21.75 s", "was ~21.75 s"), 'it added the sign "~"'),
    (FAITHFUL.replace("was 21.75 s", "was \N{EN DASH}21.75 s"), 'it added the sign "\N{EN DASH}"'),
    (FAITHFUL.replace("(estimated).", "(estimated)?"), 'it added the sign "?"'),
    (FAITHFUL.replace("time to turn", "time_to_turn"), 'it added the sign "_"'),
    (FAITHFUL.replace("recording A", "recording B"), "it did not name the recording as given"),
    (FAITHFUL.replace("In recording A, the", "The"), "it did not name the recording as given"),
    ("The child has improved fine motor control.", "it did not name the recording as given"),  # invented outright
    ("", "it did not name the recording as given"),
])
def test_an_unfaithful_rewording_is_replaced_by_the_sentences_it_was_given(ollama, returned, fault):
    ollama({"s1": returned})
    prose = report.build([fdt()], WITH_MODEL, with_prose=True)["prose"]
    assert prose == {"text": DRAFT + WHY_ESTIMATED, "model": "qwen3:8b", "sentences_kept": 0, "sentences_replaced": 1, "status": "checked",
                     "detail": f"Replaced by the software's own wording: 1 of the language model's 1 sentences ({fault})."}


def test_a_value_is_kept_only_as_it_was_written():
    score = report.Sentence("s7", "Scores", "Time to complete in the recording of Mar 1, 2026, 10:00 AM: 30 s.", (0,), ("Time to complete",), ("30 s",))
    draft = "Time to complete in recording A: 30 s."
    assert report.check("In recording A, the time to complete was 30 s.", [score], draft) is None
    assert report.check("In recording A, the time to complete was 30 seconds.", [score], draft) == 'it changed or dropped "30 s"'
    assert report.check("In recording A, the time to complete was 30.0 s.", [score], draft) == 'it changed or dropped "30 s"'
    assert report.check("In recording A, the time to complete was 130 s.", [score], draft) == "a number in it differed"
    # A sentence invented beside a faithful one brings words, and usually numbers, that were not given.
    assert report.check("In recording A, the time to complete was 30 s. This is 5 s above the average.", [score], draft) == "a number in it differed"
    assert report.check("In recording A, the time to complete was 30 s, which is slow.", [score], draft) == 'it added the word "slow"'


def test_a_value_stands_straight_after_the_name_of_what_it_is_the_value_of():
    count = report.Sentence("s4", "Scores", "Pegs turned in the recording of Mar 1, 2026, 10:00 AM: 16 pegs.", (0,), ("Pegs turned",), ("16 pegs",))
    draft = "Pegs turned in recording A: 16 pegs."
    for faithful in (draft, "In recording A, the pegs turned were 16 pegs.", "Recording A had pegs turned of 16 pegs."):
        assert report.check(faithful, [count], draft) is None
    # Each of these has every word and number of the line. The first says something else; the second leaves open what the 16 pegs are.
    for garbled in ("In recording A, pegs were turned and 16 pegs.", "In recording A, 16 pegs: pegs turned."):
        assert report.check(garbled, [count], draft) == 'it did not keep "Pegs turned" next to its value'


def test_a_value_whose_name_reads_as_a_statement_is_never_given_to_the_model(ollama):
    # A count named "Fingertips did not cross: 0 blocks" came back from a model as "fingertips did not cross and were 0 blocks".
    program = ollama()
    reply = report.answer("Which blocks were not counted?", [blocks()], WITH_MODEL)
    assert reply == {"answer": "", "facts": ["Blocks not counted in the recording of Nov 24, 2026, 12:33 PM: 0 blocks."],
                     "status": "unavailable", "detail": NOT_REWORDED}
    assert program.requests == []
    # Among the other counts it is kept as written, and they are reworded around it.
    program = ollama()
    note = report._Note([blocks()])
    wording = report._reword([s for s in note.sentences if s.section == "Scores"], note.labels, WITH_MODEL)
    assert wording.status == "checked" and "Blocks not counted in the recording of Nov 24, 2026, 12:33 PM: 0 blocks." in wording.text
    assert "Carries in the whole recording in recording A: 48 blocks." in program.sent and "not counted" not in program.sent


def test_words_count_as_the_same_whatever_their_ending_but_not_and_note_stay_apart():
    assert {report._stem(word) for word in ("end", "ends", "ended", "ending")} == {"end"}
    assert report._stem("hand") == report._stem("hands")
    assert report._stem("place") == report._stem("placed") == report._stem("placing")
    assert report._stem("penalty") == report._stem("penalties") and report._stem("carry") == report._stem("carried")
    assert {report._stem(word) for word in ("note", "notes", "noted")} == {"note"} and report._stem("not") == "not"


def test_the_paragraph_keeps_the_order_of_the_note_whatever_is_replaced(ollama):
    results = three_visits()
    results[2]["review"] = {"clinician_score": {"value": 24.6, "unit": "s", "method": "stopwatch"}, "excluded": False}
    line = "In recording {}, the Nine-Hole Peg Test was done with the right hand and was completed ({}); the time to complete was {}."
    program = ollama({"s1": line.format("A", PEGS, "30 s"), "s3": line.format("B", PEGS, "25 s (estimated)"), "s5": line.format("C", PEGS, "27.5 s")})
    note = report.build(results, WITH_MODEL, with_prose=True)
    first, second, third = "the recording of Mar 1, 2026, 10:00 AM", "the recording of Mar 8, 2026, 10:02 AM", "the recording of Mar 15, 2026, 9:58 AM"
    assert note["prose"]["text"] == " ".join([
        f"In {first}, the Nine-Hole Peg Test was done with the right hand and was completed ({PEGS}); the time to complete was 30 s.",
        # The second line came back with another number, so its own three sentences are kept.
        "The recording of Mar 8, 2026, 10:02 AM shows the Nine-Hole Peg Test done with the right hand.",
        f"The test in {second} was completed ({PEGS}).",
        f"Time to complete in {second}: 24 s (estimated).",
        # What the model is never given stays where it belongs: the stopwatch score after the automatic one, then why the
        # automatic one is an estimate, and the changes at the end.
        f"Clinician's own score in {second}: 24.6 s (stopwatch).",
        f"Time to complete in {second} (estimated): {NO_SIGNAL}",
        f"In {third}, the Nine-Hole Peg Test was done with the right hand and was completed ({PEGS}); the time to complete was 27.5 s.",
        *texts(note, "Change over time"),
    ])
    assert (note["prose"]["sentences_kept"], note["prose"]["sentences_replaced"]) == (2, 1)
    # One line for each recording went out, each with what the note says of that recording.
    assert program.requests[1][1]["messages"][1]["content"].split("\n") == [
        "DRAFT",
        f"s1: Recording A shows the Nine-Hole Peg Test done with the right hand. The test in recording A was completed ({PEGS}). "
        "Time to complete in recording A: 30 s.",
        f"s3: Recording B shows the Nine-Hole Peg Test done with the right hand. The test in recording B was completed ({PEGS}). "
        "Time to complete in recording B: 24 s (estimated).",
        f"s5: Recording C shows the Nine-Hole Peg Test done with the right hand. The test in recording C was completed ({PEGS}). "
        "Time to complete in recording C: 27.5 s.",
    ]


def test_a_line_for_the_model_never_holds_two_recordings_or_two_values():
    note = report._Note([fdt(), blocks(), *mixed_tests()])
    lines = report._lines(report._by_recording(note.sentences))
    assert lines and all(len({s.about for s in line}) == 1 and sum(bool(s.subjects) for s in line) <= 1 for line in lines)
    # Sentences that compare, explain or quote are in no line, and neither is a value whose name has a negation in it.
    assert not any(s.section in ("Change over time", "What limits trust", "Also noted", "Clinician's notes") for line in lines for s in line)
    assert not any("not" in subject for line in lines for s in line for subject in s.subjects)


def test_the_request_follows_the_settings_that_keep_a_small_model_faithful(ollama):
    program = ollama()
    report.build([fdt()], WITH_MODEL, with_prose=True)
    (listing, nothing), (url, body) = program.requests
    assert listing == "http://localhost:11434/api/tags" and nothing is None
    assert url == "http://localhost:11434/api/chat"
    assert body["model"] == "qwen3:8b" and body["stream"] is False and body["think"] is False
    assert body["options"] == {"temperature": 0, "seed": 7, "num_ctx": 4096, "num_predict": 800}
    assert body["format"] == {"type": "object", "properties": {"s1": {"type": "string"}}, "required": ["s1"]}
    assert [message["role"] for message in body["messages"]] == ["system", "user"]


def test_nothing_that_identifies_the_patient_or_was_typed_by_the_clinician_reaches_the_model(ollama):
    results = three_visits()
    results[0]["review"] = {"note": "Mom says Jamie slept badly.", "reviewer": "Dr. Okafor", "marks": [{"t": 3.0, "label": "sneezed"}],
                            "clinician_score": {"value": 26.9, "unit": "s", "method": "stopwatch by Sam"}}
    undated = recording("2026-03-20T10:00:00", score=value(26.0))
    undated["recording"].update(started_at=None, name="Jamie_Doe_final_visit")
    program = ollama()
    note = report.build([*results, undated], WITH_MODEL, with_prose=True)
    assert note["prose"]["status"] == "checked" and "Dr. Okafor" in " ".join(texts(note))
    for private in ("Jamie", "Doe", "recording_2026", "0a1b2c", "2026", "Mar ", "10:0", "slept", "Okafor", "sneezed", "Sam", "26.9"):
        assert private not in program.sent, private

    program = ollama()
    reply = report.answer("What was Jamie's time to complete on 8 March?", results, WITH_MODEL)
    assert reply["status"] == "checked"
    for private in ("Jamie", "March", "8 Mar", "2026"):
        assert private not in program.sent, private


@pytest.mark.parametrize("address", ["http://192.168.1.20:11434", "http://example.org:11434", "https://ollama.example.org",
                                     "http://localhost.example.org:11434", "http://127.0.0.1@example.org:11434", "localhost:11434",
                                     "ftp://localhost:11434", "file://localhost/tmp/model", ""])
def test_a_language_model_on_another_computer_is_refused_without_a_request(ollama, address):
    program = ollama()
    prose = report.build([fdt()], Settings(ollama_model="qwen3:8b", ollama_url=address), with_prose=True)["prose"]
    assert (prose["status"], prose["text"]) == ("unavailable", "")
    assert prose["detail"] == ("The address of the language model in Settings is not on this computer (it should read like "
                               "http://localhost:11434). Nothing from a recording is sent to another computer, so the model was not asked.")
    assert program.requests == []


@pytest.mark.parametrize("address", ["http://localhost:11434", "http://127.0.0.1:11434/", "http://[::1]:11434"])
def test_a_language_model_on_this_computer_is_asked_at_its_address(ollama, address):
    program = ollama()
    assert report.build([fdt()], Settings(ollama_model="qwen3:8b", ollama_url=address), with_prose=True)["prose"]["status"] == "checked"
    assert [url for url, _ in program.requests] == [address.rstrip("/") + "/api/tags", address.rstrip("/") + "/api/chat"]


@pytest.fixture
def program_on_this_computer():
    """A small web server on this computer that answers a few addresses as the language model program might."""
    class Answers(BaseHTTPRequestHandler):
        def do_GET(self):
            sent = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            code, reply = 200, {"path": self.path, "sent": sent.decode()}
            if self.path == "/list":
                reply = ["not", "an", "object"]
            elif self.path == "/refused":
                code, reply = 500, {"error": "model requires more system memory than is available"}
            elif self.path == "/moved":
                code, reply = 307, "moved"
            reply = json.dumps(reply).encode()
            self.send_response(code)
            if code == 307:
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/api/tags")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)
        do_POST = do_GET

        def log_message(self, *args):
            pass

    try:
        server = HTTPServer(("127.0.0.1", 0), Answers)
    except OSError:
        pytest.skip("no server can be started on this computer")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_requests_go_straight_to_the_program_and_nowhere_else(program_on_this_computer, monkeypatch):
    # A proxy named in the environment would be another computer. Nothing listens at this one, so a request sent to it fails.
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    assert REAL_CALL(program_on_this_computer + "/api/tags", 5) == {"path": "/api/tags", "sent": ""}
    assert REAL_CALL(program_on_this_computer + "/api/chat", 5, {"draft": "s1"}) == {"path": "/api/chat", "sent": '{"draft": "s1"}'}
    with pytest.raises(ValueError):
        REAL_CALL(program_on_this_computer + "/list", 5)
    # An error comes back with what the program said, or with its number when it said nothing that can be read.
    with pytest.raises(report._Refused, match="^model requires more system memory than is available$"):
        REAL_CALL(program_on_this_computer + "/refused", 5, {"draft": "s1"})
    # A reply that points to another address is not followed. Followed, this one would end in an answer instead of an error.
    for body in (None, {"draft": "s1"}):
        with pytest.raises(report._Refused, match="^error 307$"):
            REAL_CALL(program_on_this_computer + "/moved", 5, body)


def test_a_model_name_without_a_tag_means_the_latest(ollama):
    ollama(installed=[{"name": "qwen3:latest"}])
    assert report.build([fdt()], Settings(ollama_model="qwen3"), with_prose=True)["prose"]["status"] == "checked"


def not_running(url, timeout, body=None):
    """No language model program at the address."""
    raise urllib.error.URLError(ConnectionRefusedError(61, "Connection refused"))


def broken(error):
    """A language model program whose rewording request ends in ``error``."""
    def call(url, timeout, body=None):
        if body is None:
            return {"models": [{"name": "qwen3:8b"}]}
        raise error
    return call


NOT_RUNNING = "The language model program (Ollama) is not running on this computer."
NOT_READ = "The language model did not read the whole draft."
NOT_IN_FORM = "The reply of the language model was not in the form it was asked for."


@pytest.mark.parametrize("settings, program, status, detail", [
    (Settings(), Ollama(), "unavailable", "No language model has been chosen in Settings."),
    (WITH_MODEL, not_running, "unavailable", NOT_RUNNING),
    (WITH_MODEL, Ollama(installed=None), "unavailable", NOT_RUNNING),  # something else answers at the address
    (WITH_MODEL, Ollama(installed=[{"name": "llama3.1:8b"}]), "unavailable", "The language model qwen3:8b is not installed on this computer."),
    (WITH_MODEL, Ollama(installed=[{"name": "qwen3:8b", "remote_model": "qwen3:8b", "remote_host": "https://ollama.com"}]), "unavailable",
     "The language model qwen3:8b does not run on this computer. Nothing from a recording is sent to another computer, so the model was not asked."),
    (Settings(ollama_model="gpt-oss:120b-cloud"), Ollama(installed=[{"name": "gpt-oss:120b-cloud"}]), "unavailable",
     "The language model gpt-oss:120b-cloud does not run on this computer. Nothing from a recording is sent to another computer, "
     "so the model was not asked."),
    (WITH_MODEL, Ollama(""), "failed", "The language model returned nothing."),
    (WITH_MODEL, Ollama("  \n"), "failed", "The language model returned nothing."),
    (WITH_MODEL, Ollama(prompt_eval_count=40), "failed", NOT_READ),
    (WITH_MODEL, Ollama(prompt_eval_count=3900, eval_count=196), "failed", NOT_READ),
    (WITH_MODEL, Ollama(prompt_eval_count=None), "failed", NOT_READ),  # a reply that does not say how much was read
    (WITH_MODEL, Ollama(done_reason="length"), "failed", "The reply of the language model was cut off before its end."),
    (WITH_MODEL, Ollama(thinking="Okay, the user wants the lines polished.", done_reason="length"), "failed",
     "The language model qwen3:8b reasons before it answers and this could not be switched off. Choose another model in Settings."),
    (WITH_MODEL, Ollama('{"s1": "In recording A'), "failed", NOT_IN_FORM),
    (WITH_MODEL, Ollama(["In recording A, ..."]), "failed", NOT_IN_FORM),
    (WITH_MODEL, Ollama({"s2": FAITHFUL}), "failed", NOT_IN_FORM),
    (WITH_MODEL, Ollama({"s1": {"text": FAITHFUL}}), "failed", NOT_IN_FORM),
    (WITH_MODEL, broken(report._Refused("model requires more system memory than is available")), "failed",
     "The language model program reported a problem: model requires more system memory than is available."),
    (WITH_MODEL, broken(TimeoutError("timed out")), "failed", "The language model did not finish within 60 seconds."),
    (WITH_MODEL, broken(urllib.error.URLError(TimeoutError("timed out"))), "failed", "The language model did not finish within 60 seconds."),
    (WITH_MODEL, broken(ConnectionResetError()), "failed", "The connection to the language model program was lost."),
    (WITH_MODEL, broken(json.JSONDecodeError("Expecting value", "", 0)), "failed", "The reply of the language model program could not be read."),
])
def test_whatever_goes_wrong_with_the_model_the_note_is_still_whole(monkeypatch, settings, program, status, detail):
    monkeypatch.setattr(report, "_call", program)
    note = report.build([fdt()], settings, with_prose=True)
    assert note["prose"] == {"text": "", "model": settings.ollama_model, "sentences_kept": 0, "sentences_replaced": 0,
                             "status": status, "detail": detail}
    plain = report.build([fdt()], Settings())
    assert (note["sentences"], note["tables"], note["notice"]) == (plain["sentences"], plain["tables"], plain["notice"])


def test_a_selection_too_long_to_reword_is_not_sent(ollama):
    program = ollama()
    many = [recording(f"2026-03-{day:02d}T10:00:00", score=value(30.0 - day)) for day in range(1, 16)]
    prose = report.build(many, WITH_MODEL, with_prose=True)["prose"]
    assert (prose["status"], prose["detail"]) == ("unavailable", "This is more than the language model is given to reword at once. "
                                                  "Select fewer recordings, or ask about one test, one hand or one date.")
    assert program.requests == []


# ---------------------------------------------------------------------------
# The question box
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("question", [
    "Is this normal for her age?",
    "Is 24 seconds a good time?",
    "What percentile is that?",
    "Does he have cerebral palsy?",
    "What is the diagnosis?",
    "Will she get faster by the summer?",
    "What is the prognosis for the left hand?",
    "Why is the left hand slower?",
    "What caused the slow time on 8 March?",
    "What therapy would help?",
    "What should I do next?",
    "Do you recommend a splint?",
])
def test_questions_about_diagnosis_prognosis_cause_or_treatment_are_refused_in_code(ollama, question):
    program = ollama()
    assert report.answer(question, three_visits(), WITH_MODEL) == {"answer": "", "facts": [], "status": "unavailable", "detail": report.REFUSAL}
    assert program.requests == []


@pytest.mark.parametrize("question", [
    "What was the grip strength?",
    "Hello?",
    # A test, a hand, a day and a time that none of the three recordings has.
    "What about the box and blocks test?",
    "What was the score for the left hand?",
    "What was the score on 4 March?",
    "What was the score at 17:30?",
])
def test_a_question_the_results_cannot_answer_says_so_without_the_model(ollama, question):
    program = ollama()
    assert report.answer(question, three_visits(), WITH_MODEL) == {
        "answer": "", "facts": [], "status": "unavailable", "detail": "The results of the selected recordings hold no information on this."}
    assert program.requests == []


def facts(question, results):
    return report.answer(question, results, Settings())["facts"]


def test_a_question_gets_the_sentences_about_what_it_names():
    it = "the recording of Nov 24, 2026, 12:35 PM"
    # A measure by its full name; "Pegs turned" shares words with the score's name but is not what was asked for.
    assert facts("Why is the time to turn all pegs estimated?", [fdt()]) == [
        f"Time to turn all pegs in {it}: 21.75 s (estimated).",
        f"Time to turn all pegs, total with penalties and pegs per second in {it} (estimated): {NO_SIGNAL}",
        f"Time to turn all pegs, total with penalties and pegs per second in {it} (estimated): {HIDDEN}",
    ]
    assert facts("How many pegs were turned?", [fdt()]) == [f"Pegs turned in {it}: 16 pegs."]
    # Part of a name.
    assert facts("What about the opening?", [fdt()]) == [
        f"Widest thumb-to-index opening in {it}: 49.2 mm (estimated; median, n = 14; interquartile range 45.5 to 53.1 mm).",
        f"Widest thumb-to-index opening in {it} (estimated): {TIP_HIDDEN}",
    ]
    # A section of the note, and a reliability word on its own: here the time and all that is worked out from it, in a
    # recording that ended before the last pegs were turned.
    assert facts("What limits trust here?", [fdt()]) == texts(report.build([fdt()], Settings()), "What limits trust")
    no_time = "Only 12 of 16 pegs were seen turned, so there is no time for the whole board."
    assert facts("What is unavailable?", [unfinished_fdt()]) == [
        f"Time to turn all pegs in {it}: unavailable.",
        f"Total with penalties in {it}: unavailable.",
        f"Pegs per second in {it}: unavailable.",
        f"Time to turn all pegs and pegs per second in {it} (unavailable): {no_time}",
        f"Total with penalties in {it} (unavailable): There is no time to add penalties to.",
    ]
    assert facts("Which one was excluded?", troubled_series()) == [
        "The recording of May 25, 2026, 2:02 PM is marked as excluded by the clinician and is left out of the comparisons."]


def test_a_question_can_narrow_to_a_test_a_hand_a_date_or_the_first_and_last():
    results = mixed_tests()
    assert facts("What were the scores on the box and blocks test?", results) == [
        "Blocks in 60 s in the recording of Apr 2, 2026, 9:06 AM: 23 blocks.",
        "Blocks in 60 s in the recording of Apr 9, 2026, 9:08 AM: 35 blocks.",
    ]
    assert facts("What was the score for the right hand?", results) == ["Time to complete in the recording of Apr 2, 2026, 9:00 AM: 28.4 s."]
    assert facts("What was the score on April 9?", results) == ["Blocks in 60 s in the recording of Apr 9, 2026, 9:08 AM: 35 blocks."]
    assert facts("And the score in the first recording?", results) == ["Time to complete in the recording of Apr 2, 2026, 9:00 AM: 28.4 s."]
    assert facts("What was the last BBT score?", results) == ["Blocks in 60 s in the recording of Apr 9, 2026, 9:08 AM: 35 blocks."]
    # Recordings named and nothing else: what the summary says of them.
    assert facts("What happened at 09:12?", results) == ["No test was recognized in the recording of Apr 9, 2026, 9:12 AM.",
                                                         "The right hand was tracked in the recording of Apr 9, 2026, 9:12 AM."]
    assert facts("Did the left hand change?", results) == texts(report.build(results, Settings()), "Change over time")


def test_a_general_question_about_scores_gets_the_scores_and_a_count_is_asked_for_by_name():
    it = "the recording of Nov 24, 2026, 12:35 PM"
    score = [f"Time to turn all pegs in {it}: 21.75 s (estimated).",
             f"Time to turn all pegs, total with penalties and pegs per second in {it} (estimated): {NO_SIGNAL}",
             f"Time to turn all pegs, total with penalties and pegs per second in {it} (estimated): {HIDDEN}"]
    assert facts("What were the scores?", [fdt()]) == score
    assert facts("How long did it take?", [fdt()]) == score

    result = fdt()
    # Once penalties are entered, the total has the time's status and reasons, and so has the rate (tasks.fdt._counts).
    result["review"]["penalties"] = {"supination": 1, "board_touch": 0, "drop": 2}
    counts = result["task"]["counts"]
    result["task"]["counts"] = {
        "pegs_turned": counts["pegs_turned"], "peg_places": counts["peg_places"], "penalty_supination": value(1.0, "times"),
        "penalty_board_touch": value(0.0, "times"), "penalty_drop": value(2.0, "times"),
        "total_with_penalties_s": value(46.75, "s", ESTIMATED, NO_SIGNAL, HIDDEN), "pegs_per_second": value(0.342, "pegs/s", ESTIMATED, NO_SIGNAL, HIDDEN)}
    # Every count with the word in its name, not only the ones with the shortest names.
    assert facts("What penalties were entered?", [result]) == [
        f"Penalties for turning the palm up in {it}: 1 time.",
        f"Penalties for touching the board in {it}: 0 times.",
        f"Penalties for dropping a peg in {it}: 2 times.",
        f"Total with penalties in {it}: 46.75 s (estimated).",
        f"Time to turn all pegs, total with penalties and pegs per second in {it} (estimated): {NO_SIGNAL}",
        f"Time to turn all pegs, total with penalties and pegs per second in {it} (estimated): {HIDDEN}",
    ]


def test_the_word_recording_in_a_question_does_not_ask_for_a_count_with_that_word_in_its_name():
    results = [fdt(), blocks()]
    first = "the recording of Nov 24, 2026, 12:33 PM"
    assert facts("What about the first recording?", results) == [
        "The recording of Nov 24, 2026, 12:33 PM shows the Box and Blocks Test done with the right hand.",
        f"The test in {first} was completed (47 blocks carried in the 60 seconds).",
        f"Blocks in 60 s in {first}: 47 blocks (estimated).",
        f"Blocks in 60 s in {first} (estimated): The start is taken from the first reach into the compartment holding the blocks.",
    ]
    assert facts("How many carries in the whole recording?", results) == [f"Carries in the whole recording in {first}: 48 blocks."]
    assert facts("What limits trust in these recordings?", results) == texts(report.build(results, Settings()), "What limits trust")


def test_a_question_with_not_in_it_is_not_taken_to_ask_for_the_clinicians_notes():
    results = troubled_series()
    results[0]["review"] = {"note": "Wore a splint."}
    note = report.build(results, Settings())
    # The question names two sections, the scores and the comparison, and gets both in the order of the paragraph.
    assert sorted(facts("Which scores were not compared?", results)) == sorted(texts(note, "Scores") + texts(note, "Change over time"))
    assert facts("What did I note?", results) == ["Clinician's note on the recording of May 4, 2026, 2:00 PM: Wore a splint."]


def test_an_answer_is_the_models_rewording_of_those_sentences(ollama):
    program = ollama({"s7": "In recording A, the time to complete was 30 s.", "s8": "In recording B, the time to complete came to 24 s (estimated).",
                      "s10": "In recording C, the time to complete was 27.5 s."})
    reply = report.answer("What was the time to complete?", three_visits(), WITH_MODEL)
    assert reply["facts"] == [
        "Time to complete in the recording of Mar 1, 2026, 10:00 AM: 30 s.",
        "Time to complete in the recording of Mar 8, 2026, 10:02 AM: 24 s (estimated).",
        f"Time to complete in the recording of Mar 8, 2026, 10:02 AM (estimated): {NO_SIGNAL}",
        "Time to complete in the recording of Mar 15, 2026, 9:58 AM: 27.5 s.",
        *texts(report.build(three_visits(), Settings()), "Change over time")[:2],
    ]
    assert reply["status"] == "checked"
    assert reply["answer"] == " ".join([
        "In the recording of Mar 1, 2026, 10:00 AM, the time to complete was 30 s.",
        reply["facts"][1],  # "came to" is not in the note, so the note's own sentence is kept
        reply["facts"][2],
        "In the recording of Mar 15, 2026, 9:58 AM, the time to complete was 27.5 s.",
        *reply["facts"][4:],
    ])
    assert reply["detail"] == 'Replaced by the software\'s own wording: 1 of the language model\'s 3 sentences (it added the word "came").'
    assert "What was" not in program.sent  # the question stays here


def test_recordings_beyond_the_twenty_sixth_keep_their_own_names(ollama):
    program = ollama()
    month = [recording(f"2026-03-{day:02d}T10:00:00", score=value(60.0 - day)) for day in range(1, 31)]
    reply = report.answer("What was the score in the last recording?", month, WITH_MODEL)
    assert "Time to complete in recording AD: 30 s." in program.sent
    assert (reply["status"], reply["answer"]) == ("checked", "Time to complete in the recording of Mar 30, 2026, 10:00 AM: 30 s.")


def test_an_answer_of_which_no_sentence_passes_is_not_shown(ollama):
    ollama({"s4": "In recording A, 16 pegs were counted."})
    reply = report.answer("How many pegs were turned?", [fdt()], WITH_MODEL)
    assert reply == {"answer": "", "facts": ["Pegs turned in the recording of Nov 24, 2026, 12:35 PM: 16 pegs."], "status": "failed",
                     "detail": "No sentence of the language model passed the check, so none of its wording is shown: "
                               'it added the word "counted".'}


def test_without_a_usable_model_the_facts_are_still_given(ollama, monkeypatch):
    found = ["Pegs turned in the recording of Nov 24, 2026, 12:35 PM: 16 pegs."]
    assert report.answer("How many pegs were turned?", [fdt()], Settings()) == {
        "answer": "", "facts": found, "status": "unavailable", "detail": "No language model has been chosen in Settings."}
    monkeypatch.setattr(report, "_call", broken(TimeoutError()))
    assert report.answer("How many pegs were turned?", [fdt()], WITH_MODEL) == {
        "answer": "", "facts": found, "status": "failed", "detail": "The language model did not finish within 60 seconds."}
    # Comparisons are never reworded, so there is nothing to ask the model for.
    program = ollama()
    reply = report.answer("Did he get faster?", three_visits(), WITH_MODEL)
    assert reply["facts"] == texts(report.build(three_visits(), Settings()), "Change over time")
    assert (reply["answer"], reply["status"]) == ("", "unavailable")
    assert reply["detail"] == NOT_REWORDED
    assert program.requests == []


def test_the_settings_page_is_offered_only_models_that_run_on_this_computer(ollama):
    program = ollama(installed=({"name": "qwen3:8b"}, {"name": "big:cloud"}, {"name": "hosted", "remote_host": "https://example.org"},
                                {"name": "llama3.1:8b"}, "not an entry"))
    status = report.model_status(Settings(ollama_model="qwen3:8b"))
    assert status == {"configured": "qwen3:8b", "reachable": True, "available": ["llama3.1:8b", "qwen3:8b"]}
    assert [url for url, _ in program.requests] == ["http://localhost:11434/api/tags"]


def test_a_language_model_address_on_another_computer_is_never_asked():
    # The stand-in that refuses every request is in place: asking would fail the test.
    status = report.model_status(Settings(ollama_url="http://192.168.1.20:11434", ollama_model="qwen3:8b"))
    assert status["reachable"] is False and status["available"] == [] and "not on this computer" in status["note"]


def test_a_language_model_program_that_is_not_running_is_reported_as_unreachable(monkeypatch):
    def nobody_home(url, timeout, body=None):
        raise ConnectionRefusedError
    monkeypatch.setattr(report, "_call", nobody_home)
    assert report.model_status(Settings()) == {"configured": "", "reachable": False, "available": []}


# ---------------------------------------------------------------------------
# The report: formats, where sentences point, range of motion
# ---------------------------------------------------------------------------


class Replies:
    """Answers like the language model program, with one reply after the other to the requests it is sent."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def __call__(self, url, timeout, body=None):
        self.requests.append((url, body))
        if body is None:
            return {"models": [{"name": "qwen3:8b"}]}
        return {"message": {"role": "assistant", "content": json.dumps(self.replies.pop(0))}, "done_reason": "stop",
                "prompt_eval_count": 900, "eval_count": 120}

    @property
    def sent(self):
        return json.dumps([body for _, body in self.requests if body], ensure_ascii=False)

    @property
    def asked(self):
        """What the model was asked each time: the text after its instructions."""
        return [body["messages"][1]["content"] for _, body in self.requests if body]


@pytest.fixture
def replies(monkeypatch):
    def install(*given):
        stand_in = Replies(*given)
        monkeypatch.setattr(report, "_call", stand_in)
        return stand_in
    return install


def with_rom(result, *joints):
    """A result with the range of motion of some joints, as the measures give it."""
    result["rom"] = {"joints": [{"key": key, "label": label, "definition": "", "unit": "deg", "min": low, "max": high,
                                 "range": None, "typical": None, "n": 120, "status": status, "reasons": list(reasons),
                                 "series": key} for key, label, low, high, status, reasons in joints], "notes": []}
    return result


def section(note, key):
    return next(part for part in note["sections"] if part["key"] == key)


def said(note, key):
    return [sentence["text"] for sentence in section(note, key)["sentences"]]


@pytest.mark.parametrize("form, keys, titles", [
    ("soap", ["s", "o", "a", "p"], ["Subjective", "Objective", "Assessment", "Plan"]),
    ("dap", ["d", "a", "p"], ["Data", "Assessment", "Plan"]),
    ("narrative", ["findings", "interpretation"], ["Findings", "Interpretation"]),
    ("bullets", ["findings", "assessment", "next_steps"], ["Findings", "Assessment", "Next steps"]),
])
def test_each_format_holds_the_same_findings_and_the_same_end_under_its_own_headings(form, keys, titles):
    result = fdt()
    result["review"] = {"note": "Dropped one peg", "reviewer": "RN"}
    note = report.build([result], Settings(), form=form)
    assert note["format"] == form and [part["key"] for part in note["sections"]] == keys
    assert [part["title"] for part in note["sections"]] == titles
    assert all(part["source"] == "software" for part in note["sections"]) and note["model"] is None
    assert note["check"] == {"removed": 0, "status": "skipped", "items": ["The assessment and the plan are the software's own wording; the language model "
                                                           "was not asked."]}
    # The recording is named once, in the line that leads; after it one short sentence per fact.
    findings = ["Recording of Nov 24, 2026, 12:35 PM: Functional Dexterity Test, right hand.",
                "The test was completed (16 of 16 pegs turned).",
                "Time to turn all pegs: 21.75 s (estimated).",
                "Time per peg turned: 1.3 s (estimated).",
                "Widest thumb-to-index opening: 49.2 mm (estimated)."]
    typed = ["Clinician's note by RN: Dropped one peg."]
    main = section(note, keys[0] if form != "soap" else "o")["sentences"]
    assert [sentence["text"] for sentence in main] == findings + ([] if form == "soap" else typed)
    if form == "soap":
        assert said(note, "s") == typed
    assert [sentence.get("role") for sentence in main[:2]] == ["lead", None]
    # What a line leaves out is its detail: the reasons of an estimated value, how many it summarizes and their spread.
    assert [sentence["detail"] for sentence in main[:5]] == [
        "", "", f"Estimated: {NO_SIGNAL} {HIDDEN}",
        "Median, n = 15; interquartile range 1.2 to 1.433 s. Estimated: " + " ".join(result["measures"][0]["value"]["reasons"]),
        "Median, n = 14; interquartile range 45.5 to 53.1 mm. Estimated: " + " ".join(result["measures"][1]["value"]["reasons"])]
    end = ["Functional Dexterity Test, right hand: time to turn all pegs was 21.75 s (estimated).",
           "Record the Functional Dexterity Test with the right hand again at a later visit: the selection holds one recording of it.",
           "Look at the timed trial, from 2.50 s to 24.25 s: the score, time to turn all pegs, is estimated."]
    assert [text for key in keys[-2 if form != "narrative" else -1:] for text in said(note, key)] == end
    assert sum(len(text.split()) for key in keys for text in said(note, key)) < 200
    # What the note page of earlier versions reads is all still there.
    plain = report.build([result], Settings())
    assert plain["format"] == "narrative" and {key: note[key] for key in ("sentences", "tables", "prose", "notice", "recordings")} == {
        key: plain[key] for key in ("sentences", "tables", "prose", "notice", "recordings")}


def test_a_report_without_anything_typed_says_so_under_subjective():
    assert said(report.build([fdt()], Settings(), form="soap"), "s") == ["The clinician has entered no note or mark for this recording."]
    assert said(report.build(three_visits(), Settings(), form="soap"), "s") == ["The clinician has entered no note or mark for these recordings."]


def test_each_sentence_of_a_report_says_where_it_points():
    results = three_visits()
    results[1]["review"] = {"marks": [{"t": 12.4, "label": "regrasp"}, {"t": 14.0, "t_end": 16.5, "label": "", "kind": "rest"}]}
    results[1]["quality"]["items"] = [quality_item("Test", ESTIMATED, "The board was pushed at about 3.5 s, by about 9 mm.")]
    note = report.build(results, Settings(), form="dap")
    first, second, third = (f"recording_{stamp}-0a1b2c" for stamp in ("20260301_100012", "20260308_100240", "20260315_095803"))
    one, two = "the recording of Mar 1, 2026, 10:00 AM", "the recording of Mar 8, 2026, 10:02 AM"
    data = [(sentence["text"], sentence["refs"]) for sentence in section(note, "d")["sentences"]]
    # Of several recordings, what changed comes first, in sentences that name both recordings; a change is about two recordings.
    assert [text.split(":")[0] for text, _ in data[:3]] == ["Nine-Hole Peg Test, right hand, time to complete"] * 2 + [
        compare.MEASUREMENT_ERROR_NOTES['9HPT'].split(':')[0]]
    assert data[0][1] == [{"recording": first, "measure": "score"}, {"recording": second, "measure": "score"}]
    # Then each recording under the line that names it. Which recording; the start of the timed trial for what the trial
    # came to; the measure by its key in the comparison; a remark of the checks by the moment it names. The check
    # that affects the score makes it estimated, and is listed with it.
    leads = [k for k, sentence in enumerate(section(note, "d")["sentences"]) if sentence.get("role") == "lead"]
    assert leads == [3, 9, 14] and data[leads[0]:leads[1]] == [
        ("Recording of Mar 1, 2026, 10:00 AM: Nine-Hole Peg Test, right hand.", [{"recording": first}]),
        (f"The test was completed ({PEGS}).", [{"recording": first, "t": 2.5}]),
        ("Time to complete: 30 s (estimated).", [{"recording": first, "t": 2.5, "measure": "score"}]),
        ("Movement time: 0.52 s.", [{"recording": first, "measure": "movement_time"}]),
        ("Share of time spent handling: 31%.", [{"recording": first, "measure": "share_of_time_spent_handling"}]),
        ("Test (estimated): The board was pushed at about 3.5 s, by about 9 mm.", [{"recording": first, "t": 3.5, "measure": "score"}])]
    assert data[leads[2]][1] == [{"recording": third}] and [text for text, _ in data[leads[1]:leads[2]]] == [
        "Recording of Mar 8, 2026, 10:02 AM: Nine-Hole Peg Test, right hand.", f"The test was completed ({PEGS}).",
        "Time to complete: 24 s (estimated).", "Movement time: 0.47 s.", "Share of time spent handling: 28.5%."]
    # How many a value summarizes, their spread and the reasons of an estimated value are in the detail, not in the text.
    details = {sentence["text"]: sentence["detail"] for sentence in section(note, "d")["sentences"][leads[1]:leads[2]]}
    assert details["Time to complete: 24 s (estimated)."] == f"Estimated: {NO_SIGNAL}"
    assert details["Movement time: 0.47 s."] == "Median, n = 30; interquartile range 0.43 to 0.53 s."
    assert details["Share of time spent handling: 28.5%."] == "n = 29."
    # What the clinician typed is not under a recording's line, and names its recording; a mark points at its moment.
    assert data[-2:] == [(f"Clinician's mark in {one} at 12.40 s: regrasp.", [{"recording": first, "t": 12.4}]),
                         (f"Clinician's mark in {one} from 14.00 s to 16.50 s (rest).", [{"recording": first, "t": 14.0}])]
    assert section(note, "p")["sentences"][1] == {
        "text": f"Look at the timed trial in {two}, from 2.50 s to 24.25 s: the score, time to complete, is estimated.",
        "refs": [{"recording": second, "t": 2.5, "measure": "score"}], "detail": ""}
    # Every number of the findings is one the note's own sentences state for that recording.
    told = " ".join(s.text for s in report._Note(results).sentences)
    assert all(number in told for text, _ in data for number in report._NUMBER.findall(text))


def test_the_reasons_of_a_score_that_is_unreliable_or_missing_stay_in_the_text():
    note = report.build(troubled_series(), Settings(), form="bullets")
    findings = said(note, "findings")
    assert findings[:2] == ["Time to complete in the recording of May 4, 2026, 2:00 PM: unreliable, not compared.",
                            "Time to complete in the recording of May 18, 2026, 2:01 PM: unavailable, not compared."]
    assert findings[4:8] == ["Recording of May 4, 2026, 2:00 PM: Nine-Hole Peg Test, left hand.", f"The test was completed ({PEGS}).",
                             "Time to complete: 52.3 s (unreliable).", "Time to complete (unreliable): The last peg was hidden for 3.1 s."]
    assert findings[11:15] == ["Recording of May 18, 2026, 2:01 PM: Nine-Hole Peg Test, left hand.", "The test was stopped early (6 placed, 0 taken out).",
                               "Time to complete: unavailable.", "Time to complete (unavailable): The test was not completed: 6 placed, 0 taken out."]
    assert "This recording is marked as excluded by the clinician and is left out of the comparisons." in findings
    # A recording in which nothing was done still has a line that names it.
    assert said(report.build([mixed_tests()[3]], Settings(), form="narrative"), "findings")[0] == (
        "Recording of Apr 9, 2026, 9:12 AM: no test was recognized.")


def test_the_softwares_own_end_says_where_each_score_stands_and_what_to_look_at():
    results = three_visits()
    results[2]["task"]["events"] = [
        {"kind": "insert", "time": 4.0, "confidence": "confirmed", "flags": []},
        {"kind": "insert", "time": 9.25, "confidence": "inferred", "flags": ["not seen happening"]},
        {"kind": "insert", "time": 11.0, "confidence": "single", "flags": ["the hand stayed at the hole"]},
        {"kind": "remove", "time": 1.0, "confidence": "inferred", "flags": [], "evidence": {"counted": False, "why_not_counted": "before the start"}}]
    results[2]["quality"]["items"] = [{**quality_item("Test", ESTIMATED, "Two hands were at the board. Please check who did the test."), "asks": True}]
    note = report.build([*results, *mixed_tests()[1:2]], Settings(), form="soap")
    first, second, third = (f"the recording of {when}" for when in ("Mar 1, 2026, 10:00 AM", "Mar 8, 2026, 10:02 AM", "Mar 15, 2026, 9:58 AM"))
    assert said(note, "a") == [
        # The latest score that can be compared, against the first.
        f"Nine-Hole Peg Test, right hand: time to complete was 30 s in {first} and 27.5 s in {third}, 2.5 s faster (-8.3%).",
        "Box and Blocks Test, left hand: blocks in 60 s in the recording of Apr 2, 2026, 9:06 AM was 23 blocks."]
    assert said(note, "p") == [
        "Record the Box and Blocks Test with the left hand again at a later visit: the selection holds one recording of it.",
        f"Look at the timed trial in {second}, from 2.50 s to 24.25 s: the score, time to complete, is estimated.",
        # An event outside the score is not among them.
        f"Look at the 2 counted events in {second} that were not seen happening or carry a remark, the first at 9.25 s.",
        f"Check in {second}: Two hands were at the board. The software asked for a check of who did the test."]
    assert section(note, "p")["sentences"][2]["refs"] == [{"recording": "recording_20260308_100240-0a1b2c", "t": 9.25}]

    # Scores that cannot be compared, and a recording in which no test was recognized.
    note = report.build([*troubled_series()[:1], *troubled_series()[2:3], mixed_tests()[3]], Settings(), form="soap")
    assert said(note, "a") == [
        "Nine-Hole Peg Test, left hand: time to complete in the recording of May 4, 2026, 2:00 PM was 52.3 s (unreliable).",
        "Nine-Hole Peg Test, left hand: time to complete in the recording of May 18, 2026, 2:01 PM is unavailable.",
        "No test was recognized in the recording of Apr 9, 2026, 9:12 AM."]
    assert said(note, "p")[0] == ("Record the Nine-Hole Peg Test with the left hand again at a later visit: the selection holds no two "
                                  "recordings of it with scores that can be compared.")
    assert said(report.build([recording("2026-02-03T11:00:00", score=value(30.0)), recording("2026-02-10T11:00:00", score=value(28.0))],
                             Settings(), form="soap"), "p") == ["Nothing in these recordings was marked by the software for another look."]


def test_the_softwares_own_end_passes_no_verdict_either():
    for results in (three_visits(), troubled_series(), mixed_tests(), [fdt()], [blocks()]):
        note = report.build(results, Settings(), form="soap")
        for text in said(note, "a") + said(note, "p"):
            assert not report.BANNED.search(text.lower()), text
            assert not any(pattern.search(text.lower()) for pattern in report._GUARD.values()), text


# What the model receives for one Functional Dexterity Test, and an end it may write from it.
GOOD_END = {"assessment": "Recording A shows the Functional Dexterity Test done with the right hand. In recording A, the time to turn all pegs "
                          "was 21.75 s (estimated).",
            "plan": ["Look at the timed trial in recording A, from 2.50 s to 24.25 s.", "Record the Functional Dexterity Test again at a later visit."]}


def test_the_model_writes_only_the_end_of_a_report_and_what_it_writes_is_checked(replies):
    program = replies(GOOD_END)
    note = report.build([fdt()], WITH_MODEL, with_prose=True, form="soap")
    it = "the recording of Nov 24, 2026, 12:35 PM"
    assert [(part["key"], part["source"]) for part in note["sections"]] == [("s", "software"), ("o", "software"), ("a", "model"), ("p", "model")]
    assert section(note, "o") == section(report.build([fdt()], Settings(), form="soap"), "o")
    # Split into sentences, with the dates back, each pointing where code finds it to point.
    assert section(note, "a")["sentences"] == [
        {"text": "The recording of Nov 24, 2026, 12:35 PM shows the Functional Dexterity Test done with the right hand.",
         "refs": [{"recording": "recording_20261124_123555-0a1b2c"}], "detail": ""},
        {"text": f"In {it}, the time to turn all pegs was 21.75 s (estimated).",
         "refs": [{"recording": "recording_20261124_123555-0a1b2c", "t": 2.5, "measure": "score"}], "detail": ""}]
    assert section(note, "p")["sentences"] == [
        {"text": f"Look at the timed trial in {it}, from 2.50 s to 24.25 s.", "refs": [{"recording": "recording_20261124_123555-0a1b2c", "t": 2.5}],
         "detail": ""},
        {"text": "Record the Functional Dexterity Test again at a later visit.", "refs": [], "detail": ""}]
    assert note["model"] == "qwen3:8b" and note["prose"] is None
    assert note["check"] == {"removed": 0, "status": "passed", "items": [
        "The assessment and the plan were written by the language model qwen3:8b on this computer from the findings.", report.CHECKED_FOR]}
    # One request, in the settings that keep a small model to its task, holding the findings and the software's own end.
    (listing, _), (url, body) = program.requests
    assert listing.endswith("/api/tags") and url.endswith("/api/chat") and body["think"] is False
    assert body["options"] == {"temperature": 0, "seed": 7, "num_ctx": 4096, "num_predict": 400}
    assert body["format"]["required"] == ["assessment", "plan"]
    assert "- Time to turn all pegs in recording A: 21.75 s (estimated)." in program.asked[0]
    assert "Plan:\n- Record the Functional Dexterity Test with the right hand again at a later visit" in program.asked[0]


def test_the_end_of_a_report_is_asked_for_once_more_and_then_written_by_the_software(replies):
    wrong = {**GOOD_END, "assessment": "In recording A, the time to turn all pegs was 21.75 s (estimated), which is slow."}
    program = replies(wrong, GOOD_END)
    note = report.build([fdt()], WITH_MODEL, with_prose=True, form="narrative")
    assert section(note, "interpretation")["source"] == "model" and len(section(note, "interpretation")["sentences"]) == 4
    assert note["check"]["status"] == "passed" and note["check"]["items"][0].endswith(
        'Its first reply was not used (it used "slow", which is wording of a judgment); this is its second.')
    assert program.asked[1].endswith('Your last reply was not used: it used "slow", which is wording of a judgment. Write it again without that.')

    program = replies(wrong, {**GOOD_END, "plan": ["Start hand therapy twice a week."]})
    note = report.build([fdt()], WITH_MODEL, with_prose=True, form="soap")
    plain = report.build([fdt()], Settings(), form="soap")
    assert note["sections"] == plain["sections"] and note["model"] is None
    assert note["check"] == {"removed": 0, "status": "flags", "items": [
        "The assessment and the plan are the software's own wording: the language model qwen3:8b was asked twice and neither reply passed the check.",
        'First reply: it used "slow", which is wording of a judgment.',
        'Second reply: a plan item did not begin with what to look at, check or record ("Start hand therapy twice ...").']}
    assert len(program.asked) == 2


@pytest.mark.parametrize("settings, program, status, said_why", [
    (Settings(), Ollama(), "skipped", "No language model has been chosen in Settings."),
    (Settings(ollama_model="qwen3:8b", ollama_url="http://192.168.1.20:11434"), Ollama(), "skipped", "is not on this computer"),
    (WITH_MODEL, not_running, "skipped", NOT_RUNNING),
    (Settings(ollama_model="gpt-oss:120b-cloud"), Ollama(installed=[{"name": "gpt-oss:120b-cloud"}]), "skipped", "does not run on this computer"),
    (WITH_MODEL, broken(TimeoutError("timed out")), "flags", "The language model did not finish within 60 seconds."),
    (WITH_MODEL, Ollama(GOOD_END, done_reason="length"), "flags", "The reply of the language model was cut off before its end."),
    (WITH_MODEL, Ollama("not json"), "flags", NOT_IN_FORM),
])
def test_without_a_usable_model_the_report_ends_in_the_softwares_wording_and_says_why(monkeypatch, settings, program, status, said_why):
    monkeypatch.setattr(report, "_call", program)
    note = report.build([fdt()], settings, with_prose=True, form="soap")
    assert note["sections"] == report.build([fdt()], Settings(), form="soap")["sections"] and note["model"] is None
    assert note["check"]["status"] == status and said_why in note["check"]["items"][0]


def test_a_request_without_a_format_gets_the_reworded_summary_as_before_and_the_softwares_end(ollama):
    program = ollama({"s1": FAITHFUL})
    note = report.build([fdt()], WITH_MODEL, with_prose=True)
    assert note["prose"]["status"] == "checked" and note["format"] == "narrative" and note["check"]["status"] == "skipped"
    assert all(part["source"] == "software" for part in note["sections"]) and len(program.requests) == 2


def test_a_sentence_of_the_model_that_nothing_supports_is_removed_and_the_check_says_so(replies):
    # The range of the wrist is not among the findings, and no test of grip is: the first item passes every check on
    # its words and numbers and still rests on nothing.
    invented = {**GOOD_END, "plan": ["Check the range of motion of the wrist in recording A.", *GOOD_END["plan"]]}
    replies(invented)
    note = report.build([fdt()], WITH_MODEL, with_prose=True, form="soap")
    assert note["check"]["status"] == "removed" and note["check"]["removed"] == 1 and note["model"] == "qwen3:8b"
    assert note["check"]["items"][1] == "1 sentence by the model was removed: nothing in the findings supports it."
    assert [s["text"] for s in section(note, "p")["sentences"]] == [
        "Look at the timed trial in the recording of Nov 24, 2026, 12:35 PM, from 2.50 s to 24.25 s.",
        "Record the Functional Dexterity Test again at a later visit."]
    assert "wrist" not in json.dumps(note["sections"]) and "wrist" not in json.dumps(note["check"])
    # Two removed, in the assessment and in the plan.
    replies({"assessment": GOOD_END["assessment"] + " The child held the pegs with a lateral pinch throughout recording A.",
             "plan": [*GOOD_END["plan"], "Record grip strength at a later visit."]})
    note = report.build([fdt()], WITH_MODEL, with_prose=True, form="soap")
    assert note["check"]["status"] == "removed"
    assert note["check"]["items"][1] == "2 sentences by the model were removed: nothing in the findings supports them."
    assert len(section(note, "a")["sentences"]) == 2 and len(section(note, "p")["sentences"]) == 2
    # A plan with nothing left of it is replaced by the software's own, under its own name; the assessment stays the model's.
    replies({**GOOD_END, "plan": ["Record grip strength at a later visit."]})
    note = report.build([fdt()], WITH_MODEL, with_prose=True, form="soap")
    assert note["check"]["status"] == "removed" and note["model"] == "qwen3:8b"
    assert note["check"]["items"][0].startswith("The assessment was written by the language model qwen3:8b")
    assert note["check"]["items"][1] == ("1 sentence by the model was removed: nothing in the findings supports it. None of its plan was left, "
                                         "so the plan is the software's own wording.")
    assert [part["source"] for part in note["sections"]][-2:] == ["model", "software"]
    assert section(note, "p") == section(report.build([fdt()], Settings(), form="soap"), "p")
    # An assessment with nothing left of it is asked for again, and then the software's wording is used.
    nothing = {**GOOD_END, "assessment": "The child held the pegs with a lateral pinch throughout recording A."}
    replies(nothing, nothing)
    note = report.build([fdt()], WITH_MODEL, with_prose=True, form="soap")
    assert note["check"]["status"] == "flags" and note["model"] is None
    assert any("nothing in the findings supports its assessment" in item for item in note["check"]["items"])
    assert [part["source"] for part in note["sections"]][-2:] == ["software", "software"]


def test_nothing_typed_and_nothing_that_identifies_reaches_the_model_with_the_findings(replies):
    results = three_visits()
    results[0]["review"] = {"note": "Mom says Jamie slept badly.", "reviewer": "Dr. Okafor", "marks": [{"t": 3.0, "label": "sneezed"}],
                            "clinician_score": {"value": 26.9, "unit": "s", "method": "stopwatch by Sam"}}
    for result in results:
        result["cameras"] = [{"serial": "111", "name": "Jamie's side", "used_for_3d": True}, {"serial": "222", "name": None, "used_for_3d": True}]
    results[1]["quality"]["items"] = [quality_item("Camera Jamie's side", ESTIMATED, "Of the depth images, 2 taken by camera Jamie's side could not be read.")]
    program = replies({"assessment": "In recording B, the time to complete was 24 s (estimated).", "plan": ["Check camera 1 in recording A."]})
    note = report.build(results, WITH_MODEL, with_prose=True, form="soap")
    assert note["check"]["status"] == "passed"
    for private in ("Jamie", "Doe", "recording_2026", "0a1b2c", "2026", "Mar ", "10:0", "slept", "Okafor", "sneezed", "Sam", "26.9"):
        assert private not in program.sent, private
    assert "camera 1 could not be read" in program.sent
    # What the clinician reads has the dates and the camera's name back.
    assert said(note, "p") == ["Check camera Jamie's side in the recording of Mar 1, 2026, 10:00 AM."]
    assert said(note, "a") == ["In the recording of Mar 8, 2026, 10:02 AM, the time to complete was 24 s (estimated)."]


def test_findings_too_long_for_the_model_are_not_sent(replies):
    program = replies(GOOD_END)
    many = [recording(f"2026-03-{day:02d}T10:00:00", score=value(60.0 - day, "s", ESTIMATED, NO_SIGNAL, HIDDEN)) for day in range(1, 31)]
    note = report.build(many, WITH_MODEL, with_prose=True, form="soap")
    assert note["check"]["status"] == "skipped" and "more than the language model is given" in note["check"]["items"][0]
    assert program.requests == []


def facts_of(results, every=False):
    """The sentences of a note as the model is given them, for the check on what it writes."""
    note = report._Note(results, every=every)
    names = report._Letters(note.labels, note.results)
    return [names.fact(s) for s in note.sentences if not s.typed]


@pytest.mark.parametrize("text", [
    "In recording B, the time to complete was 24 s (estimated).",
    "Recording A shows the Nine-Hole Peg Test done with the right hand. The time to complete was 30 s.",
    "In recording B the score was 24 s (estimated). It is estimated: the start is taken from the first reach toward the board.",
    # A change, in the software's words, stated about the later recording alone.
    "Nine-Hole Peg Test, right hand: the time to complete was 30 s in recording A and 24 s (estimated) in recording B, 6 s faster (-20%).",
    "In recording B, the time to complete was 24 s (estimated), 6 s faster.",
    "In recording B, the time to complete was 6 s faster (20% faster).",
    "In recording A, the movement time was 0.52 s (median, n = 30; interquartile range 0.48 to 0.58 s).",
])
def test_a_text_of_the_model_that_stays_inside_the_softwares_sentences_passes(text):
    assert report.fault(text, facts_of(three_visits())) is None


@pytest.mark.parametrize("text, why", [
    ("In recording B, the time to complete was 25 s (estimated).", "the number 25 is not one the software wrote"),
    ("In recording B, the time to complete was 27.5 s.", "it gave 27.5 for a recording the software did not give it for"),
    # Recording A's value, which the software's sentence on the change from A to B holds as well.
    ("In recording B, the time to complete was 30 s.", "it gave 30 without the name of what it is the value of"),
    ("In recording D, the time to complete was 24 s.", "it named a recording that it was not given"),
    ("Recording B took 24 s (estimated).", "it gave 24 without the name of what it is the value of"),
    ("In recording B, the time to complete was 24 s.", 'it gave 24 without the word "estimated" that the software puts after it'),
    # Right numbers, wrong value: what directly follows a name has to be a value of it.
    ("In recording A, the score was 9 placed, 9 taken out.", 'it gave 9 as "score", which is not a value the software gives under that name'),
    ("In recording A, the movement time was 30 s and the time to complete is known.",
     'it gave 30 as "movement time", which is not a value the software gives under that name'),
    # Two recordings in one sentence, in other words than the software's: the values could have changed places.
    ("The time to complete was 24 s (estimated) in recording A and 30 s in recording B.",
     "it gave values of more than one recording in one sentence without copying the software's sentence about both"),
    # A change in the wrong direction, one the software does not state, and one made up.
    ("Recording A was faster than recording B.", "no sentence of the software states that change"),
    ("In recording A, the time to complete was slower.", "no sentence of the software states that change"),
    ("In recording C, the movement time was shorter.", "no sentence of the software states that change"),
    ("The time to complete was unchanged between recordings.", "no sentence of the software states that change"),
    ("Recording A had the longest time to complete.", 'it singled out a value ("longest") that no sentence of the software singles out'),
    # Diagnosis, cause, prognosis, treatment, reference values, history, judgment.
    ("The time to complete in recording A points to spasticity.", 'it used "spasticity"'),
    ("The time to complete in recording A shows a deficit of motor control.", 'it used "deficit"'),
    ("Recording A shows reduced coordination.", "which is wording of a diagnosis"),
    ("Recording A was 30 s, which reflects fatigue.", "wording of"),
    ("The time to complete will get shorter with practice.", "wording of"),
    ("Start daily stretching.", '"stretching", which is wording of treatment'),
    ("In recording A, the time to complete was 30 s, within normal limits.", 'it used "normal"'),
    ("The patient reports pain in the right hand.", "wording of the patient's history"),
    ("In recording A, the time to complete was good.", 'it used "good"'),
    ("In recording A, the time to complete was 30 s, was für ein Ergebnis.", "it used characters that are not plain English"),
])
def test_a_text_of_the_model_that_leaves_the_softwares_sentences_is_not_shown(text, why):
    assert why in report.fault(text, facts_of(three_visits()))


STATED = [report.Fact("Hand tracked in recording A: 98.9% (estimated).", frozenset("A"), ("Hand tracked",)),
          report.Fact("Peak speed in recording A: 1.228 m/s (estimated; median, n = 94; interquartile range 1.093 to 1.323 m/s).", frozenset("A"),
                      ("Peak speed",)),
          report.Fact("Movement time in recording A: 0.5 s.", frozenset("A"), ("Movement time",)),
          report.Fact("Blocks in 62.2 s in recording A: 48 blocks (unreliable).", frozenset("A"), ("Blocks in 62.2 s", "score")),
          report.Fact("What limits trust in the score in recording A: For 2 of the 48 carries the hand was seen crossing the partition but no "
                      "block was seen to arrive.", frozenset("A"), ()),
          report.Fact("Hand tracked in recording B: 100%.", frozenset("B"), ("Hand tracked",))]


@pytest.mark.parametrize("text, why", [
    ("In recording A, hand tracked was 98.9%.", 'it gave 98.9 without the word "estimated" that the software puts after it'),
    ("In recording A, the hand was tracked 98.9% of the time.", 'it gave 98.9 without the word "estimated" that the software puts after it'),
    # One "(estimated)" does not cover two values.
    ("In recording A, peak speed was 1.228 m/s (estimated) and hand tracked was 98.9%.",
     'it gave 98.9 without the word "estimated" that the software puts after it'),
    ("In recording A, the score was 48 blocks.", 'it gave 48 without the word "unreliable" that the software puts after it'),
    ("In recording A, the score was 48 blocks (estimated).", 'it gave 48 without the word "unreliable" that the software puts after it'),
    # Nor is a measured value called estimated.
    ("In recording A, movement time was 0.5 s (estimated).", 'it called 0.5 "estimated", which the software does not'),
    ("In recording A, peak speed was 1.228 m/s (estimated) and movement time was 0.5 s (estimated).",
     'it called 0.5 "estimated", which the software does not'),
    ("In recording B, hand tracked was 100% (unreliable).", 'it called 100 "unreliable", which the software does not'),
    ("In recording B, the hand was tracked 100% of the time (estimated).", 'it called 100 "estimated", which the software does not'),
])
def test_a_value_keeps_the_status_word_the_software_gives_it_and_gets_no_other(text, why):
    assert report.fault(text, STATED) == why


@pytest.mark.parametrize("text", [
    "In recording A, hand tracked was 98.9% (estimated).",
    "In recording A, peak speed was 1.228 m/s (estimated) and hand tracked was 98.9% (estimated).",
    "In recording A, the estimated hand tracked was 98.9%.",
    "In recording A, peak speed was 1.228 m/s (estimated; median, n = 94; interquartile range 1.093 to 1.323 m/s).",
    # A number copied from where the software uses it without the word, for something else than the score.
    "What limits trust in the score in recording A: For 2 of the 48 carries the hand was seen crossing the partition.",
    # The word follows a number of the measure's name, and belongs to the value before it.
    "In recording A, the score was 48 blocks in 62.2 s (unreliable).",
    "In recording A, movement time was 0.5 s. In recording B, hand tracked was 100%.",
])
def test_a_status_word_that_stands_with_its_value_passes(text):
    assert report.fault(text, STATED) is None


@pytest.mark.parametrize("text, why", [
    # The right number in another unit.
    ("In recording B, the time to complete was 24 minutes (estimated).", "it gave 24 in another unit than the software does"),
    ("In recording B, the time to complete was 24 ms (estimated).", "it gave 24 in another unit than the software does"),
    ("In recording A, the time to complete was 30 blocks.", "it gave 30 in another unit than the software does"),
    ("In recording A, the time to complete was 30%.", "it gave 30 in another unit than the software does"),
    ("In recording A, the movement time was 0.52 m/s.", "it gave 0.52 in another unit than the software does"),
    # The right number, said to be more or less than it is.
    ("In recording B, the time to complete was more than 24 s (estimated).", 'it put "more than" before 24'),
    ("In recording B, the time to complete was under 24 s (estimated).", 'it put "under" before 24'),
    ("In recording B, the time to complete was almost 24 s (estimated).", 'it put "almost" before 24'),
    ("In recording B, the time to complete was about 24 s (estimated).", 'it put "about" before 24'),
    ("In recording B, the time to complete was only 24 s (estimated).", 'it put "only" before 24'),
    ("In recording B, the time to complete was half of 24 s (estimated).", 'it put "half of" before 24'),
    ("In recording B, the time to complete was not 24 s (estimated).", 'it put "not" before 24'),
    ("In recording A, the time to complete was 30 s per peg.", 'it made a rate of a value ("30 s per peg")'),
    ("In recording A, the time to complete was 30 s for each of the 9 pegs.", "it made a rate of a value"),
    # A number that no check of digits would see.
    ("In recording A, the time to complete was thirty seconds.", 'it wrote a number or a share in words ("thirty")'),
    ("In recording A, the time to complete was half a minute.", 'it wrote a number or a share in words ("half")'),
    ("In recording C, the time to complete was halved.", 'it wrote a number or a share in words ("halved")'),
    # Of several recordings, a value that is not said to be of one of them.
    ("The time to complete was 30 s.", "it gave 30 without naming the recording it belongs to"),
    ("The movement time was 0.47 s (median, n = 30).", "without naming the recording it belongs to"),
    # No number at all, and still another finding: the hand, the test, how the test ended.
    ("Recording A shows the Nine-Hole Peg Test done with the left hand.", "it named the left hand, which the software does not for that recording"),
    ("Recording A shows the Box and Blocks Test done with the right hand.", "it named the Box and Blocks Test, which the software does not"),
    ("In recording A, the functional dexterity test was completed.", "it named the Functional Dexterity Test, which the software does not"),
    ("The test in recording A was not completed.", 'it said "not completed", which the software does not say of that recording'),
    ("The patient did not complete the test in recording A.", 'it said "not complete", which the software does not say'),
    ("The patient didn't finish the test in recording A.", 'it said "not finish", which the software does not say'),
    ("The test in recording A was stopped early.", 'it said "stopped early", which the software does not say of that recording'),
    ("The test in recording A was abandoned.", 'it said "abandoned", which the software does not say of that recording'),
    ("In recording A, the time to complete was 30 s, a long time.", '"long time", which is wording of a judgment'),
    ("In recording A, the pegs were placed quickly.", '"quickly", which is wording of a judgment'),
])
def test_a_text_with_the_right_numbers_that_says_something_else_is_not_shown(text, why):
    assert why in report.fault(text, facts_of(three_visits()))


@pytest.mark.parametrize("text", [
    "In recording A, the time to complete was 30 seconds.",
    "In recording A, the time to complete was 30 s. The movement time was 0.52 s (median, n = 30).",  # the recording named a sentence before
    "The selection holds 3 recordings.",
    "Recording A shows the Nine-Hole Peg Test done with the right hand. The test was completed (9 placed, 9 taken out).",
    "In recording C, the handling share was 30.2 percent.",
    # That the software's sentences do not say something is a text's own to say.
    "In recording A, the time to complete was 30 s. The software does not state the peak speed.",
])
def test_a_text_that_says_the_same_in_other_units_words_or_order_still_passes(text):
    facts = [report.Fact("The selection holds 3 recordings.", frozenset()), *facts_of(three_visits()),
             report.Fact("Handling share in recording C: 30.2%.", frozenset("C"), ("Handling share",))]
    assert report.fault(text, facts) is None


def test_what_the_software_says_of_one_recording_may_be_said_of_that_one_only():
    stopped = recording("2026-03-22T10:00:00", hand="left", score=value(None, "s", UNAVAILABLE, "The test was not completed: 6 placed, 0 taken out."),
                        ended="stopped early", progress="6 placed, 0 taken out")
    facts = facts_of([*three_visits(), stopped])
    assert report.fault("The test in recording D was stopped early (6 placed, 0 taken out). It was done with the left hand.", facts) is None
    assert report.fault("The test in recording D was not completed.", facts) is None
    assert "stopped early" in report.fault("The test in recording A was stopped early.", facts)
    assert "left hand" in report.fault("Recording B shows the Nine-Hole Peg Test done with the left hand.", facts)
    # A number before which the software itself puts such a word may keep it.
    about = [report.Fact("Board in recording A (estimated): The board was pushed at about 3.5 s.", frozenset("A"))]
    assert report.fault("In recording A, the board was pushed at about 3.5 s.", about) is None
    assert 'it put "about" before 3.5' not in (report.fault("In recording A, the board was pushed at 3.5 s.", about) or "")
    assert 'it put "almost" before 3.5' in report.fault("In recording A, the board was pushed at almost 3.5 s.", about)


def test_a_value_that_another_sentence_holds_without_a_status_word_still_keeps_its_own():
    # Two measures that come to the same number, one of them measured: the estimated one is not passed on as measured
    # because "0.5 s." also appears in a sentence without the word.
    facts = [report.Fact("Movement time in recording A: 0.5 s (estimated).", frozenset("A"), ("Movement time",)),
             report.Fact("Handling time between movements in recording A: 0.5 s.", frozenset("A"), ("Handling time between movements",)),
             report.Fact("What limits trust in the score in recording A: The hand stayed over the dish for 0.5 s.", frozenset("A"))]
    assert report.fault("In recording A, the movement time was 0.5 s.", facts) == 'it gave 0.5 without the word "estimated" that the software puts after it'
    assert report.fault("In recording A, the movement time was 0.5 s (estimated).", facts) is None
    assert report.fault("In recording A, the handling time between movements was 0.5 s.", facts[1:]) is None
    # Copied from the reason, where the number is not the measure's value, it needs no word.
    assert report.fault("In recording A, the hand stayed over the dish for 0.5 s.", facts) is None


def test_the_name_of_another_recording_or_of_the_patient_in_a_sentence_of_the_software_stays_out_of_what_the_model_is_given(replies):
    # The note on a camera relation taken from another recording of the visit names that recording by its folder.
    lender = "Jamie_left_20261124_1233"
    borrowed = (f"The two cameras were related using the recording made 3 min earlier ({lender}), because they saw too little of the hand "
                "together in this one.")
    result = recording("2026-11-24T12:35:55", score=value(24.0, "s", ESTIMATED, borrowed),
                       checks=[{**quality_item("Cameras", ESTIMATED, borrowed + " Positions are usable but less exact than usual."), "asks": False}])
    result["calibration"] = {"reference": "front", "reports": {"side": {"borrowed_from": lender, "note": borrowed}}}
    assert any(lender in sentence.text for sentence in report._Note([result]).sentences)  # the clinician still reads which one
    program = replies({"assessment": "In recording A, the time to complete was 24 s (estimated).", "plan": ["Look at the timed trial in recording A."]})
    note = report.build([result], WITH_MODEL, with_prose=True, form="soap")
    assert note["check"]["status"] == "passed" and "using the recording made 3 min earlier, because" in program.asked[0]
    for private in (lender, "Jamie", "20261124", "2026"):
        assert private not in program.sent, private
    # Nor the recording's own folder name or the patient's, should a sentence ever hold one.
    names = report._Letters(["the recording of Nov 24, 2026, 12:35 PM"], [result])
    assert names.lettered("Jamie Doe's recording_20261124_123555-0a1b2c, recording_20261124_123555 and JAMIE DOE.") == (
        "the patient's recording A, recording A and the patient.")
    assert names.lettered("Jamie Doerr and xrecording_20261124_123555") == "Jamie Doerr and xrecording_20261124_123555"  # whole names only


def test_no_request_leaves_for_an_address_that_is_not_on_this_computer_whoever_asks(monkeypatch):
    # The callers check the address in Settings first; the one function every request passes through checks it again.
    opened = []
    monkeypatch.setattr(report, "_call", REAL_CALL)  # the real one, with nothing behind it that could answer
    monkeypatch.setattr(report._DIRECT, "open", lambda *args, **kwargs: opened.append(args) or (_ for _ in ()).throw(OSError("refused")))
    for address in ("http://192.168.1.20:11434", "https://models.example.com", "http://localhost.example.com:11434", "http://localhost@example.com",
                    "http://2130706433:11434", "ftp://127.0.0.1"):
        with pytest.raises(OSError, match="not on this computer"):
            report._call(address + "/api/chat", 1.0, {"model": "m"})
        with pytest.raises(report._NotWorded):
            report._generate(Settings(ollama_url=address, ollama_model="qwen3:8b"), "x", "y", {})
        assert report.model_status(Settings(ollama_url=address))["reachable"] is False
    assert opened == []
    with pytest.raises(OSError, match="refused"):
        report._call("http://127.0.0.1:11434/api/tags", 1.0)
    assert len(opened) == 1


def test_a_word_the_softwares_own_sentences_hold_is_not_held_against_a_text_given_them():
    facts = facts_of([fdt()])
    assert report.fault("In recording A, the time per peg turned was 1.3 s (estimated; median, n = 15). It is estimated because the peg "
                        "or block was hidden while it happened.", facts) is None
    assert 'it used "because"' in report.fault("In recording A, the time to turn all pegs was 21.75 s (estimated) because of the hand.", facts[:3])
    # A definition the model was given counts as given too, with its numbers.
    assert report.fault("The value reads about 0.15 lower where one movement runs into the next.", facts,
                        "Smoothness: an even movement that runs into the next reads about 0.15 lower.") is None


def test_the_longest_and_shortest_single_movements_are_told_for_questions_about_them():
    result = three_visits()[0]
    result["task"]["events"] = [{"kind": "insert", "time": time, "earliest": time, "latest": time, "confidence": "confirmed"}
                                for time in (3.0, 4.5, 5.25, 8.0, 9.0)]
    result["curves"] = {"units": [[3.2, 3.9], [4.6, 5.0]]}
    told = [s.text for s in report._Note([result], every=True).sentences if s.section == "Single movements"]
    it = "the recording of Mar 15, 2026, 9:58 AM"
    assert told == [
        f"The 3 longest of the 4 times from one counted event to the next in {it}: 2.75 s (from 5.25 s to 8.00 s); 1.5 s (from 3.00 s to 4.50 s); "
        "1 s (from 8.00 s to 9.00 s).",
        f"The 3 shortest of the 4 times from one counted event to the next in {it}: 0.75 s (from 4.50 s to 5.25 s); 1 s (from 8.00 s to 9.00 s); "
        "1.5 s (from 3.00 s to 4.50 s).",
        f"The 2 longest of the 2 movements in {it}: 0.7 s (from 3.20 s to 3.90 s); 0.4 s (from 4.60 s to 5.00 s).",
        f"The 2 shortest of the 2 movements in {it}: 0.4 s (from 4.60 s to 5.00 s); 0.7 s (from 3.20 s to 3.90 s)."]
    # A result that numbers its cycles reports them by number, each kind separately: the pegs placed are numbered from 1, and so are those taken out.
    result["cycles"] = [{"n": 1, "kind": "insert", "t0": 3.0, "t1": 5.0, "uncertain": False}, {"n": 2, "kind": "insert", "t0": 5.0, "t1": 6.5, "uncertain": True},
                        {"n": 1, "kind": "remove", "t0": 6.5, "t1": 7.25}, {"n": 2, "kind": "remove", "t0": 7.25, "t1": 9.0},
                        {"n": 1, "kind": "wave", "t0": 9.0, "t1": 9.5}, {"n": 2, "kind": "wave", "t0": 9.5, "t1": 9.75}]
    told = [s.text for s in report._Note([result], every=True).sentences if s.section == "Single movements"]
    assert told[0] == f"The 2 longest of the 2 times to place a peg in {it}: peg 1, 2 s (from 3.00 s to 5.00 s); peg 2, 1.5 s (from 5.00 s to 6.50 s)."
    assert told[3] == f"The 2 shortest of the 2 times to take a peg out in {it}: peg 1, 0.75 s (from 6.50 s to 7.25 s); peg 2, 1.75 s (from 7.25 s to 9.00 s)."
    # A kind this module has no words for is reported in the result's own word.
    assert told[4].startswith(f"The 2 longest of the 2 cycles of the kind wave in {it}: cycle 1, 0.5 s")
    # A question about single pegs gets the sentence on the kind it names, although its words are those of a count ("pegs placed").
    note = report._Note([{**result, "task": {**result["task"], "counts": {"pegs_placed": value(2.0, "pegs")}, "count_labels": {"pegs_placed": "Pegs placed"}}}],
                        every=True)
    assert [s.text for s in report._asked_about("Which pegs took longest to place?", note)] == [told[0]]
    assert [s.text for s in report._asked_about("Which pegs were taken out fastest?", note)] == [told[3]]
    assert [s.text for s in report._asked_about("Which peg was slowest?", note)] == [told[0], told[2], told[4]]
    assert [s.text for s in report._asked_about("How many pegs were placed?", note)][0].startswith("Pegs placed in")
    # The note itself leaves them out, with the measures that are not headline ones.
    assert not [s for s in report._Note([result]).sentences if s.section == "Single movements" or "Smoothness" in s.text]
    assert [s.text for s in report._Note([result], every=True).sentences if "Smoothness" in s.text] == [
        f"Smoothness (SPARC) in {it}: -1.99 (n = 30)."]


def test_a_question_for_the_slowest_gets_the_longest_and_not_the_shortest():
    result = three_visits()[0]
    result["curves"] = {"units": [[3.2, 3.9], [4.6, 5.0], [6.0, 6.5]]}
    note = report._Note([result], every=True)
    it = "the recording of Mar 15, 2026, 9:58 AM"
    longest = f"The 3 longest of the 3 movements in {it}: 0.7 s (from 3.20 s to 3.90 s); 0.5 s (from 6.00 s to 6.50 s); 0.4 s (from 4.60 s to 5.00 s)."
    for question in ("Which movements were slowest?", "What were the longest movements?"):
        assert [s.text for s in report._asked_about(question, note)] == [longest], question
    for question in ("Which movements were fastest?", "Show the quickest movements.", "The shortest movements?"):
        assert [s.text for s in report._asked_about(question, note)] == [longest.replace("longest", "shortest").replace(
            "0.7 s (from 3.20 s to 3.90 s); 0.5 s (from 6.00 s to 6.50 s); 0.4 s (from 4.60 s to 5.00 s)",
            "0.4 s (from 4.60 s to 5.00 s); 0.5 s (from 6.00 s to 6.50 s); 0.7 s (from 3.20 s to 3.90 s)")], question
    # Asked for both, or for the single movements as such, it returns both.
    assert len(report._asked_about("Which movements were slowest and which fastest?", note)) == 2
    assert len(report._asked_about("Tell me about the single movements, each interval.", note)) == 2


def test_when_the_timed_trial_started_and_ended_is_told_for_questions_about_it():
    found, by_hand, unfinished = fdt(), three_visits()[0], unfinished_fdt()
    found["task"]["trial"].update(start_span=[2.5, 2.87], end_span=[24.249, 24.251], start_rule="when the hand was first tracked, already on its way",
                                  end_rule="when the last peg was first seen back in its hole, turned")
    by_hand["task"]["trial"].update(start_source="clinician", end_source="clinician", start_rule="set by the clinician", end_rule="set by the clinician")
    note = report._Note([found, by_hand, unfinished], every=True)
    one, two, three = note.labels
    told = [s.text for s in note.sentences if "timed trial" in s.text and s.section == "Recordings"]
    assert told == [
        f"The timed trial in {one} started at 2.50 s on the recording's timeline (set by the clinician).",
        f"The timed trial in {one} ended at 24.25 s on the recording's timeline (set by the clinician).",
        # Found by the software: how far the moment is open, where it is, and what the software takes it to be.
        f"The timed trial in {two} started at 2.50 s on the recording's timeline (found by the software; it can have been anywhere from 2.50 s to 2.87 s).",
        f"What the software takes as the start of the timed trial in {two}: when the hand was first tracked, already on its way.",
        f"The timed trial in {two} ended at 24.25 s on the recording's timeline (found by the software).",
        f"What the software takes as the end of the timed trial in {two}: when the last peg was first seen back in its hole, turned.",
        f"The timed trial in {three} started at 2.50 s on the recording's timeline (found by the software).",
        f"The end of the timed trial in {three} was not found."]
    # Each points at its moment, and a question about the start or the end of the trial finds them.
    assert [s.t for s in note.sentences if s.text in told[2:6]] == [2.5, 2.5, 24.25, 24.25]
    asked = [s.text for s in report._asked_about("When did the trial start in the FDT on Nov 24 at 12:35:55?", note)]
    assert told[2] in asked and told[4] in asked and told[0] not in asked
    # The note itself does not hold them.
    assert not [s for s in report._Note([found, by_hand]).sentences if "timed trial in" in s.text and "started at" in s.text]


def test_how_far_a_score_can_be_trusted_and_what_limits_it_is_told_for_questions_about_it():
    pushed = three_visits()[1]
    pushed["quality"] = {"overall": ESTIMATED, "items": [quality_item("Test", ESTIMATED, "The board was pushed at about 3.5 s, by about 9 mm.")]}
    note = report._Note([fdt(), pushed, three_visits()[0], mixed_tests()[3]], every=True)
    one, two, _, three = note.labels
    trust = [s.text for s in note.sentences if s.text.startswith(("The score in ", "What limits trust in the score", "Nothing the software found"))]
    assert trust == [
        # A score made estimated by a check: what the check found is what limits it.
        f"The score in {one}, time to complete, is estimated; the quality checks rate trust in this recording overall as estimated.",
        f"What limits trust in the score in {one}: The board was pushed at about 3.5 s, by about 9 mm.",
        f"The score in {two}, time to complete, is measured; the quality checks rate trust in this recording overall as measured.",
        f"Nothing the software found limits trust in the score in {two}.",
        # An estimated score: its own reasons.
        f"The score in {three}, time to turn all pegs, is estimated; the quality checks rate trust in this recording overall as measured.",
        f"What limits trust in the score in {three}: {NO_SIGNAL} {HIDDEN}"]
    # A question about how sure the result is gets the score and these, without the reasons of every single measure.
    asked = [s.text for s in report._asked_about("How sure is the result?", note)]
    assert set(trust) <= set(asked) and f"Time to turn all pegs in {three}: 21.75 s (estimated)." in asked
    assert not any(text.startswith(("Time per peg turned", "Widest thumb-to-index opening")) for text in asked)
    # A question that names the score asks for its value, not for these; and the note itself does not hold them.
    assert not set(trust) & {s.text for s in report._asked_about("What was the time to complete?", note)}
    assert not [s for s in report._Note([fdt()]).sentences if s.text.startswith("The score in ")]


def test_with_every_measure_a_change_in_one_is_told_by_its_size_and_sign_without_a_direction():
    changes = [s.text for s in report._Note(three_visits(), every=True).sentences if s.section == "Change over time" and "movement time" in s.text]
    assert changes == [
        "Nine-Hole Peg Test, right hand, movement time: 0.52 s in the recording of Mar 1, 2026, 10:00 AM and 0.47 s in the recording of "
        "Mar 8, 2026, 10:02 AM, a change of -0.05 s (-9.6%).",
        "Nine-Hole Peg Test, right hand, movement time: 0.52 s in the recording of Mar 1, 2026, 10:00 AM and 0.49 s in the recording of "
        "Mar 15, 2026, 9:58 AM, a change of -0.03 s (-5.8%)."]
    # The tables of the note are the same either way.
    assert report._Note(three_visits(), every=True).tables == report._Note(three_visits()).tables


def hand_joints(**given):
    """The joints of a hand as a result lists them, each ranging from 5 to 60 degrees and measured unless ``given``
    says otherwise for its key: (lowest, highest, status, reasons)."""
    from ue_assess import rom
    return [(joint.key, joint.label, *given.get(joint.key, (5.0, 60.0, MEASURED, []))) for joint in rom.JOINTS]


def test_range_of_motion_in_a_report_is_a_few_lines_and_leaves_the_other_joints_to_their_tab():
    surface, hidden = "Fitted to the surface of the arm.", "Hidden from one camera."
    result = with_rom(fdt(), *hand_joints(
        wrist_flexion=(-23.4, 11.2, ESTIMATED, [surface]), wrist_deviation=(-8.2, 0.6, MEASURED, []), palm_turn=(3.0, 171.6, MEASURED, []),
        web_angle=(21.0, 48.4, ESTIMATED, [hidden]), mcp_index=(35.2, 62.8, ESTIMATED, [hidden]), mcp_middle=(30.0, 71.0, ESTIMATED, [hidden]),
        mcp_ring=(39.0, 77.0, ESTIMATED, [hidden, "Read for 89% of the time."]), mcp_little=(-4.0, 80.0, ESTIMATED, [hidden])))
    it = "recording_20261124_123555-0a1b2c"
    rom = section(report.build([result], Settings(), form="narrative"), "rom")
    assert rom["layout"] == "list" and [sentence["text"] for sentence in rom["sentences"]] == [
        # A wrist angle is worded as an estimate whatever status it comes with.
        "Wrist flexion / extension: about -23 to 11 degrees (estimated).",
        "Wrist radial / ulnar deviation: about -8 to 1 degree (estimated).",
        "Palm turn: 3 to 172 degrees.",
        "Thumb-index web angle: 21 to 48 degrees (estimated).",
        # One line for the fingers, with the status once where they share it.
        "Finger flexion at the knuckle (MCP): index 35 to 63, middle 30 to 71, ring 39 to 77, little -4 to 80 degrees (estimated).",
        "The other joints are on the Range of motion tab."]
    assert [sentence["refs"] for sentence in rom["sentences"]] == [
        *([{"recording": it, "measure": key}] for key in ("wrist_flexion", "wrist_deviation", "palm_turn", "web_angle")),
        [{"recording": it, "measure": key} for key in ("mcp_index", "mcp_middle", "mcp_ring", "mcp_little")], []]
    # Which way an angle runs comes first in the detail, then the reasons: those the joints of a line share once,
    # one joint's own under its name.
    assert [sentence["detail"] for sentence in rom["sentences"]] == [
        f"Positive is flexion (toward the palm), negative is extension. Estimated: {surface}",
        "Positive is radial (toward the thumb's side), negative is ulnar.",
        "0 is palm down, 90 the palm upright, 180 palm up.",
        f"The angle between the thumb's first bone and the line from the wrist to the index finger's knuckle. Estimated: {hidden}",
        "0 is the finger in line with the hand; positive is bent toward the palm, negative bent backward. "
        f"Estimated: {hidden} Ring finger, knuckle (MCP) flexion: Read for 89% of the time.", ""]
    # No finger joint beyond the knuckles, no thumb joint and no spread is in the section, whatever its status.
    assert not any(word in " ".join(said(report.build([result], Settings(), form="soap"), "rom")) for word in ("PIP", "DIP", "IP)", "spread"))
    assert sum(len(text.split()) for text in said(report.build([result], Settings(), form="soap"), "rom")) < 70


def test_a_range_that_is_unreliable_or_missing_is_named_and_not_given_and_fingers_that_differ_carry_their_own_status():
    result = with_rom(fdt(), *hand_joints(
        wrist_flexion=(None, None, UNAVAILABLE, ["The forearm was not found."]), wrist_deviation=(None, None, UNAVAILABLE, ["The forearm was not found."]),
        palm_turn=(3.0, 171.6, UNRELIABLE, ["Read for a third of the time."]), mcp_index=(35.2, 62.8, ESTIMATED, ["Hidden from one camera."]),
        mcp_ring=(39.0, 77.0, UNRELIABLE, ["Read for half of the time."]),
        # A joint the report leaves out is not named as left out either, whatever its status.
        dip_little=(5.0, 91.0, UNRELIABLE, ["Read for a third of the time."])))
    rom = section(report.build([result], Settings(), form="bullets"), "rom")["sentences"]
    assert [sentence["text"] for sentence in rom] == [
        "Thumb-index web angle: 5 to 60 degrees.",
        "Finger flexion at the knuckle (MCP): index 35 to 63 degrees (estimated), middle 5 to 60 degrees, little 5 to 60 degrees.",
        "Unreliable or not available, so not given: wrist flexion / extension, wrist radial / ulnar deviation, palm turn and ring finger, "
        "knuckle (MCP) flexion; the other joints are on the Range of motion tab."]
    assert [ref["measure"] for ref in rom[-1]["refs"]] == ["wrist_flexion", "wrist_deviation", "palm_turn", "mcp_ring"]
    assert rom[-1]["detail"] == ("Unavailable: The forearm was not found. Unreliable: Palm turn: Read for a third of the time. "
                                 "Ring finger, knuckle (MCP) flexion: Read for half of the time.")
    # A result that lists only these joints has no other joints to point to, and one without joints has no section.
    few = with_rom(fdt(), *[joint for joint in hand_joints() if joint[0] in ("palm_turn", "mcp_index")])
    assert said(report.build([few], Settings(), form="soap"), "rom") == ["Palm turn: 5 to 60 degrees.", "Finger flexion at the knuckle (MCP): index 5 to 60 degrees."]
    assert "rom" not in [part["key"] for part in report.build([fdt()], Settings(), form="soap")["sections"]]


@pytest.mark.parametrize("form", ["soap", "dap", "narrative", "bullets"])
def test_range_of_motion_is_left_out_of_a_report_on_several_recordings_unless_it_is_asked_for(form):
    one, other = with_rom(fdt(), *hand_joints()), with_rom(three_visits()[0], *hand_joints(palm_turn=(10.0, 20.0, MEASURED, [])))
    keys = [key for key, *_ in report.FORMATS[form]]

    def sections(results, **asked):
        return [part["key"] for part in report.build(results, Settings(), form=form, **asked)["sections"]]

    # One recording: there unless refused. Several: left out unless asked for.
    assert sections([one]) == sections([one], rom=True) == sections([one], rom=None) == keys
    assert sections([one], rom=False) == sections([one, other]) == sections([one, other], rom=False) == [key for key in keys if key != "rom"]
    assert sections([one, other], rom=True) == keys
    # With several recordings, each one's lines come under the line that names it.
    both = section(report.build([one, other], Settings(), form=form, rom=True), "rom")["sentences"]
    assert [sentence["text"] for sentence in both if sentence.get("role") == "lead"] == [
        "Recording of Mar 15, 2026, 9:58 AM: Nine-Hole Peg Test, right hand.", "Recording of Nov 24, 2026, 12:35 PM: Functional Dexterity Test, right hand."]
    assert both[3]["text"] == "Palm turn: 10 to 20 degrees." and both[0]["detail"] == ""
    # Nothing else of the report depends on it: the same sentences, tables and findings either way.
    with_it, without = (report.build([one, other], Settings(), form=form, rom=asked) for asked in (True, False))
    assert [part for part in with_it["sections"] if part["key"] != "rom"] == without["sections"]
    assert all(with_it[key] == without[key] for key in ("sentences", "tables", "recordings", "check", "format"))


def test_range_of_motion_reads_as_a_range_in_whole_degrees_with_its_status():
    forearm = "The forearm axis is fitted to depth pixels behind the wrist, so the angle is an estimate."
    result = with_rom(fdt(),
                      ("wrist_flexion", "Wrist flexion", 12.4, 47.6, ESTIMATED, [forearm]),
                      ("wrist_deviation", "Wrist deviation", -8.2, 0.6, ESTIMATED, [forearm]),
                      ("index_mcp_flexion", "Index finger MCP flexion", 5.0, 81.0, MEASURED, []),
                      ("palm_turn", "Palm turn", None, None, UNAVAILABLE, ["The palm was not seen."]),
                      ("thumb_ip_flexion", "Thumb IP flexion", {"value": 3.0}, {"value": 44.5}, ESTIMATED, []))
    # The lowest, highest and range of a joint also come as measures of a group this code does not know by name.
    result["measures"].append({**measure("Wrist flexion, range", value(35.2, "deg", ESTIMATED, forearm), headline=False), "group": "Range of motion"})
    note = report.build([result], Settings(), form="soap")
    it = "the recording of Nov 24, 2026, 12:35 PM"
    assert texts(note, "Range of motion") == [
        f"Wrist flexion in {it} ranged from 12 to 48 degrees (estimated).",
        f"Wrist deviation in {it} ranged from -8 to 1 degree (estimated).",
        f"Index finger MCP flexion in {it} ranged from 5 to 81 degrees.",
        f"Thumb IP flexion in {it} ranged from 3 to 45 degrees (estimated).",
        f"Not available in {it}: palm turn.",
        f"Wrist flexion and wrist deviation in {it} (estimated): {forearm}",
        f"Palm turn in {it} (unavailable): The palm was not seen.",
    ]
    # In a report the lines are short and few, the wrist's angles read as the estimates they are, a joint of those
    # lines without a usable range is named and not given, and which way an angle runs and the reasons are the detail.
    assert [part["key"] for part in note["sections"]] == ["s", "o", "rom", "a", "p"]
    assert section(note, "rom")["title"] == "Range of motion" and said(note, "rom") == [
        "Wrist flexion: about 12 to 48 degrees (estimated).", "Wrist deviation: about -8 to 1 degree (estimated).",
        "Unreliable or not available, so not given: palm turn; the other joints are on the Range of motion tab."]
    assert section(note, "rom")["sentences"][0] == {
        "text": "Wrist flexion: about 12 to 48 degrees (estimated).",
        "detail": f"Positive is flexion (toward the palm), negative is extension. Estimated: {forearm}",
        "refs": [{"recording": "recording_20261124_123555-0a1b2c", "measure": "wrist_flexion"}]}
    assert section(note, "rom")["sentences"][-1]["detail"] == "Unavailable: The palm was not seen."
    # The findings are as they are without the joints, and the comparison lines up the unknown group like any other.
    assert said(note, "o") == said(report.build([fdt()], Settings(), form="soap"), "o")
    row = next(row for row in compare.compare([result])["groups"][0]["rows"] if row["label"] == "Wrist flexion, range")
    assert row["group"] == "Range of motion" and row["values"][0]["value"] == 35.2
    # For the chat the joints are listed once, not again as measures.
    every = [s.text for s in report._Note([result], every=True).sentences]
    assert f"Wrist flexion in {it} ranged from 12 to 48 degrees (estimated)." in every and not any("Wrist flexion, range" in text for text in every)
    assert report.answer("What was the range of wrist flexion?", [result], Settings())["facts"] == [
        f"Wrist flexion in {it} ranged from 12 to 48 degrees (estimated).", f"Wrist flexion and wrist deviation in {it} (estimated): {forearm}"]
