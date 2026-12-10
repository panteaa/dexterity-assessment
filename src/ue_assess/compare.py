"""Put recordings of the same test side by side.

Comparison is only ever made between recordings of the same test done with the same
hand, in the order they were recorded, and always against the patient's own earlier
recording: there are no reference values for these measures in the
patients this app is meant for to compare against.

A change is reported in the measure's own unit and in percent, with no verdict. Only
the test score has an agreed direction (a shorter time or more blocks is the better
performance). The same holds for the clinician's own score and the Functional
Dexterity Test's time with penalties, which are other forms of that score. For every
other measure, whether more or less is "better" depends on the patient and the therapy
goal, and is left to the clinician.

Values that do not measure the same thing are not compared, and the comparison says
why. A score is defined by its label as well as by its test: blocks counted over 30
seconds are not blocks counted over 60, so recordings scored differently go into
separate groups. A movement measure taken from the center of the palm is not
compared with one taken from the wrist. A score is also trusted no further than the
checks of its recording that affect it, so a score those checks find unreliable is
not compared either.
"""

from __future__ import annotations

import re

from ue_assess.model import ESTIMATED, MEASURED, STATUS_ORDER, worst
from ue_assess.tasks import NAMES, count_label

# What published work says about how large a change in the manual score has to be
# before it exceeds test-retest error. Shown next to a comparison as context, with
# its source, never applied as a rule.
MEASUREMENT_ERROR_NOTES = {
    "BBT": (
        "With manual Box and Blocks scoring in a published study of children aged 5 to 12, changes of "
        "fewer than about 6 blocks were within test-retest measurement error (Liang et al., Scientific Reports "
        "2021, doi:10.1038/s41598-021-00379-3). How repeatable this app's automatic count is has not been established yet."
    ),
    "9HPT": (
        "In a published study of 27 young patients, the smallest change in a manual Nine-Hole Peg Test "
        "time that exceeded measurement error was 4 s for the non-affected hand and 12 s for the affected hand "
        "(Mendoza-Sánchez et al., European Journal of Pediatrics 2022, doi:10.1007/s00431-022-04423-w). How "
        "repeatable this app's automatic time is has not been established yet."
    ),
    "FDT": (
        "For the Functional Dexterity Test, test-retest values are published for healthy adults and healthy children "
        "only (searched December 2026). Read small changes with caution."
    ),
}

SCORE_DIRECTION = {"9HPT": "lower", "FDT": "lower", "BBT": "higher"}

# A count that is the test's score in another form and is compared the way the score is.
# The Functional Dexterity Test is scored as the time plus the penalties the
# clinician saw (Aaron and Jansen, J Hand Ther 2003; the adult rules).
SCORE_COUNTS = {"FDT": "total_with_penalties_s"}

# Counts that describe the recording or the evidence rather than how the patient did
# the test: the carries in the whole recording (demonstrations and practice runs
# among them), the carries seen by one kind of evidence only, and the peg places the
# detector found on the board. A change in them says nothing about the patient.
DIAGNOSTIC_COUNTS = frozenset({"transfers_in_recording", "single_channel", "peg_places"})

# The row of the score the clinician timed or counted themselves.
OWN_SCORE_KEY = "clinician_score"
OWN_SCORE = "Clinician's own score"

# How the detectors begin a sentence about what a single camera could not do ("Only one
# camera saw the board, so ...").
ONE_CAMERA = "Only one camera "


def _usable(value: dict | None) -> bool:
    return bool(value) and value.get("value") is not None and value.get("status") in (MEASURED, ESTIMATED)


def _changes(values: list[dict | None], left_out: list[bool], points: list[str | None] | None = None) -> tuple[int | None, list[dict | None]]:
    """The index of the baseline value, and the change of each value from it.

    The baseline is the first usable value. A recording the clinician has left out
    of comparisons keeps its place in the table but is neither compared nor used as
    the baseline. For a movement measure, ``points`` names the point of the hand
    each value was taken from; a value taken from a different point than the
    baseline's is not compared.
    """
    points = points or [None] * len(values)
    base = next((place for place, (v, skip) in enumerate(zip(values, left_out)) if _usable(v) and not skip), None)
    out: list[dict | None] = []
    for place, (v, skip, point) in enumerate(zip(values, left_out, points)):
        if base is None or place == base or skip or not _usable(v) or point != points[base]:
            out.append(None)
            continue
        start = values[base]["value"]
        difference = v["value"] - start
        percent = 100.0 * difference / abs(start) if start else None
        out.append({"absolute": round(difference, 4), "percent": None if percent is None else round(percent, 1)})
    return base, out


def checks_on_score(result: dict) -> list[dict]:
    """The quality-panel checks of a recording that affect its test score and found something."""
    return [item for item in (result.get("quality") or {}).get("items", []) if item.get("affects_score") and item["status"] != MEASURED]


# A request to check something, as the quality panel words it ("Please check whether
# ...", "Check that ..."), also after a semicolon ("...; please check in the video.").
# Captures where to look, if stated, and what to check.
_CHECK = re.compile(r"(?i)(?:please )?check\b(?P<where> in the video)?(?P<what>.*)")


def as_fact(item: dict) -> str:
    """A quality-panel item's sentence as plain fact, without the request, for text read away from the recording.

    A comparison and a note are read elsewhere and later, so they carry no
    instructions. A request to check something becomes the fact that the software
    asked for that check ("Please check whether both hands were used." becomes "The
    software asked for a check of whether both hands were used."), and a request to
    do something in the app ("Please choose the hand.") is left out.
    """
    text = " ".join(item["text"].split())
    told: list[str] = []
    for clause in re.split(r"(?<=[.;]) ", text if text.endswith((".", "!", "?")) else text + "."):
        asked = _CHECK.fullmatch(clause)
        if asked:
            what = asked["what"]
            # "a check of whether ...", "a check of it.", but "a check that ...", "a check in the video."
            link = "" if what in (".", ";") or what.startswith(" that ") else " of"
            fact = f"the software asked for a check{asked['where'] or ''}{link}{what}"
            told.append(fact[:1].upper() + fact[1:] if not told or told[-1].endswith(".") else fact)
        elif not clause.lower().startswith("please "):
            told.append(clause)
    return " ".join(told)


def says_again(item: dict, reason: str) -> bool:
    """Whether a quality-panel item repeats one of a value's reasons: its text is that reason followed by a request.

    A check that repeats a reason of the score is written this way ("Two people's hands worked at the board; the
    larger was taken as the patient's. Please check who did the test."). The web app's score card applies the same
    rule."""
    rest = item["text"].removeprefix(f"{reason} ")
    return rest != item["text"] and re.match(r"(?i)(?:please|check)\b", rest) is not None


def one_camera(result: dict) -> bool:
    """Whether a recording was analyzed with only one camera. If so, the cameras item of its quality panel says so and
    states what is lost (``results.quality_panel``)."""
    return sum(1 for camera in result.get("cameras") or [] if camera.get("used_for_3d")) == 1


def restates_one_camera(item: dict, reason: str) -> bool:
    """Whether a quality-panel item already covers a reason, in a recording analyzed with one camera (``one_camera``).

    True for the cameras item and a reason that begins with ``ONE_CAMERA``: both say that only one camera was used."""
    return item["key"] == "cameras" and reason.startswith(ONE_CAMERA)


def _rank(status: str) -> int:
    return STATUS_ORDER.index(status)


def _as_far_as_checks(value: dict | None, checks: list[dict], alone: bool) -> dict | None:
    """The score, trusted no further than the checks that affect it, with their findings added to its reasons.

    The detector sets the score's status from its own reading of the test, and the
    quality panel is rebuilt whenever the clinician changes the review. The two are
    therefore combined here, where the score is compared, not in the stored result.
    The app shows an unreliable value with only its first reason, so the reasons are
    ordered by how much doubt they add: a check worse than the score's own status,
    then the score's own reasons (the detector lists the worst first), then the other
    checks. A reason of the score that a check repeats (``says_again``) appears once,
    as the check, in the reason's position. In a recording analyzed with one camera
    (``alone``), the cost of the single camera is stated only by the cameras item
    (``restates_one_camera``).
    """
    if not value or value.get("value") is None or not checks:
        return value
    own, said_again = [], set()
    for reason in value["reasons"]:
        again = next((check for check in checks if says_again(check, reason)), None)
        if again is not None:
            own.append(as_fact(again))
            said_again.add(id(again))
        elif not (alone and any(restates_one_camera(check, reason) for check in checks)):
            own.append(reason)
    rest = sorted((check for check in checks if id(check) not in said_again), key=lambda check: _rank(check["status"]), reverse=True)
    worse = [as_fact(check) for check in rest if _rank(check["status"]) > _rank(value["status"])]
    others = [as_fact(check) for check in rest if _rank(check["status"]) <= _rank(value["status"])]
    return {**value, "status": worst(value["status"], *(check["status"] for check in checks)), "reasons": list(dict.fromkeys([*worse, *own, *others]))}


def compare(results: list[dict]) -> dict:
    """Group results by test, hand and score, and line up their scores and measures."""
    groups: dict[tuple, list[dict]] = {}
    unanalyzed = []
    for result in sorted(results, key=lambda r: r["recording"].get("started_at") or ""):
        task = (result.get("task") or {}).get("task")
        hand = (result.get("tested_hand") or {}).get("side")
        if not task:
            unanalyzed.append(result["recording"]["name"])
            continue
        groups.setdefault((task, hand, result["task"].get("outcome_label")), []).append(result)

    out = []
    notes = []
    for (task, hand, label), members in groups.items():
        recordings = [{
            "id": r["recording"]["id"],
            "name": r["recording"]["name"],
            "started_at": r["recording"].get("started_at"),
            "quality": (r.get("quality") or {}).get("overall"),
            "trial_status": (r["task"].get("trial") or {}).get("status"),
            "excluded": bool((r.get("review") or {}).get("excluded")),
            "clinician_score": (r.get("review") or {}).get("clinician_score"),
        } for r in members]
        left_out = [r["excluded"] for r in recordings]
        checks = [checks_on_score(r) for r in members]
        alone = [one_camera(r) for r in members]
        rows = []

        def add(key: str, label: str, unit: str, group: str, values: list[dict | None], *, better: str | None = None,
                headline: bool = False, diagnostic: bool = False, **more) -> None:
            base, change = _changes(values, left_out, more.get("points"))
            rows.append({"key": key, "label": label, "unit": unit, "group": group, "headline": headline, "better": better,
                         "diagnostic": diagnostic, **more, "values": values, "base": base, "change": change})

        scores = [_as_far_as_checks(r["task"].get("outcome"), found, single) for r, found, single in zip(members, checks, alone)]
        add("score", label or "Score", next((s["unit"] for s in scores if s and s.get("unit")), ""), "Test score", scores, better=SCORE_DIRECTION.get(task), headline=True)
        # The clinician's own score is shown beside the software's and does not
        # replace it. It is the clinician's reading, so the recording's checks do not apply to it.
        own = [(r.get("review") or {}).get("clinician_score") for r in members]
        if any(own):
            add(OWN_SCORE_KEY, OWN_SCORE, next(s["unit"] for s in own if s), "Test score",
                [{"value": s["value"], "unit": s["unit"], "status": MEASURED, "reasons": []} if s else None for s in own],
                better=SCORE_DIRECTION.get(task), headline=True)
        # Counts reported by the test itself (pegs placed, blocks moved, ...).
        count_keys = [k for r in members for k in (r["task"].get("counts") or {})]
        for key in dict.fromkeys(count_keys):
            values = [(r["task"].get("counts") or {}).get(key) for r in members]
            unit = next((v["unit"] for v in values if v), "")
            if key == SCORE_COUNTS.get(task):
                add(f"count.{key}", count_label(key), unit, "Test score",
                    [_as_far_as_checks(v, found, single) for v, found, single in zip(values, checks, alone)], better=SCORE_DIRECTION.get(task), headline=True)
            else:
                add(f"count.{key}", count_label(key), unit, "Test score", values, diagnostic=key in DIAGNOSTIC_COUNTS)
        measure_keys = [m["key"] for r in members for m in r.get("measures", [])]
        for key in dict.fromkeys(measure_keys):
            found = [next((m for m in r.get("measures", []) if m["key"] == key), None) for r in members]
            first = next(m for m in found if m)
            add(key, first["label"], first["value"]["unit"], first["group"], [m["value"] if m else None for m in found],
                headline=first.get("headline", False), points=[m.get("point") if m else None for m in found],
                definition=first.get("definition", ""), details=[m.get("detail", "") if m else "" for m in found])
        out.append({"task": task, "hand": hand, "outcome_label": label, "recordings": recordings, "rows": rows,
                    "measurement_error_note": MEASUREMENT_ERROR_NOTES.get(task, "")})

        followed = [next((m["point"] for m in r.get("measures", []) if m.get("point")), None) for r in members]
        if len(set(filter(None, followed))) > 1:
            names = {point: [r["recording"]["name"] for r, p in zip(members, followed) if p == point] for point in dict.fromkeys(filter(None, followed))}
            notes.append("Movement measures were taken from " + "; from ".join(f"the {point} in {', '.join(n)}" for point, n in names.items())
                         + ". The two points move differently, so measures taken from one are not compared with measures taken from the other.")

    tests_and_hands = list(dict.fromkeys((group["task"], group["hand"]) for group in out))
    if len(tests_and_hands) > 1:
        notes.insert(0, "The selection mixes tests or hands. Each test and hand is compared separately.")
    for task, hand in tests_and_hands:
        labels = [group["outcome_label"] for group in out if (group["task"], group["hand"]) == (task, hand)]
        if len(labels) > 1:
            notes.append(f"{NAMES.get(task, task)}{f', {hand} hand' if hand else ''}: the score is "
                         + " in some recordings and ".join(f'"{label}"' for label in labels)
                         + " in others. These are different scores, so each recording is compared only with those scored the same way.")
    if unanalyzed:
        notes.append("Not included because no test was recognized: " + ", ".join(unanalyzed) + ".")
    return {"groups": out, "notes": notes}
