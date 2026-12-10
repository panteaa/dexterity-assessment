"""The note a clinician can make from a selection of recordings, and the question box.

Code writes the note. Each statement is one sentence built from the results of the
selected recordings: which recordings they are, the test scores, how a score changed
between recordings of the same test and hand, the headline movement measures, what
limits trust in each recording, what else its checks found, and what the clinician
entered. The changes come from ``ue_assess.compare``, so the note and the comparison
view cannot disagree. A value that is estimated, unreliable or unavailable is
reported as such, and nothing is called better or worse: a change in a test score is
described only by its direction in the test's own terms (faster, more blocks). The
note is complete without any language model.

If a local language model is set up, it may turn part of the note into a more
readable paragraph. A trial of small local models on this kind of note showed what
they can be trusted with. Asked to write from the numbers, they produced wrong
statements from correct numbers: relations reversed, a value attached to the wrong
measure, a cause made up. Asked only to reword sentences that were already complete,
the better model stayed faithful, and its changes could be found by comparing each
of its sentences with the ones it was given. The design follows from that:

* The model receives finished sentences as lines. Each line holds what the note says
  about one recording, with at most one value, and the model returns one sentence
  per line under that line's id. So it is always known which sentences a returned
  sentence restates, and a rewording has no second recording or second value nearby
  to confuse with the first.
* Code compares each returned sentence with its line. It must have the same
  recording and the same numbers; every value must keep its unit and status and come
  straight after the name of what was measured; no reliability word or negation may
  be added or dropped; and it may contain no word of judgment, cause or advice, nor
  any other word or sign that was not in the line. A sentence that fails is replaced
  by the line it was meant to restate.
* A sentence that relates two recordings, gives a reason or quotes the clinician is
  never reworded. Comparing words cannot distinguish "B was faster than A" from "A
  was faster than B".
* The model never sees who or when. Recordings are called "recording A", "recording
  B" in what is sent and get their dates back afterward. The patient, the names of
  the recordings, and the clinician's notes, marks and own scores are not sent.
* The model is called only on this computer, and only if it is installed here.

The check compares words, numbers and signs. It cannot detect a sentence that uses
the right ones and still says something else, so the paragraph is shown with the
count of sentences kept and replaced, next to the sentences it was made from.

The question box works the same way. Code picks the sentences of the note that a
question is about, the model may reword them, and the same check applies. The
question itself is never sent to the model.

A report in a format (FORMATS: SOAP, DAP, narrative, bullets) is the same note under
that format's headings, cut down to what a clinician reads first (``_sections``).
Each recording is named once and each fact is one short sentence. How many items a
value summarizes, its spread and the reasons for an estimated value are attached as
the sentence's detail. The findings are always the software's sentences. Only the
end of the report, the assessment and the plan, may be written by the model, from
the findings and from the software's own draft of that end. There the model writes
its own sentences, so a different check applies (``fault``). Every number must be
one the findings give for the recording the sentence names, under the same name and
with its status word. A sentence about two recordings must be one the software
wrote. No wording of diagnosis, cause, prognosis, treatment, reference values, the
patient's history or judgment is allowed (GUARD). Each plan item has to begin as
something to look at in the recordings or to record next time. If the text fails,
the model is asked once more; after a second failure the software's draft is used,
and the report says which one it shows (``check``). A sentence that passes but that
nothing in the findings supports is taken out (``_supported``), and the report says
how many were. The chat (``ue_assess.chat``)
puts a clinician's question to the model under the same check.

Every sentence of a report carries what it refers to: the recording, the moment in
it if the sentence is about one, and the measure (``_referred``, ``pointers``). Code
works these out, including for text the model wrote.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import math
import re
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlsplit

from ue_assess import compare
from ue_assess.config import Settings
from ue_assess.measures import cycle_times
from ue_assess.model import ESTIMATED, MEASURED, UNAVAILABLE, UNRELIABLE
from ue_assess.tasks import NAMES

NOTICE = (
    "Research measurement tool, not a medical device. Results must be checked by a clinician against the recordings. "
    "Reference values for these measures in children with cerebral palsy do not exist."
)

# Section headings, in the order the note presents them.
RECORDINGS = "Recordings"
SCORES = "Scores"
CHANGE = "Change over time"
MEASURES = "Movement measures"
ROM = "Range of motion"
DETAIL = "Single movements"
LIMITS = "What limits trust"
NOTED = "Also noted"
CLINICIAN = "Clinician's notes"

# Written out because the month names the system provides follow the language the
# computer is set to, and the note is in English.
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")

# How an attempt at a test ended, by the status words of ue_assess.model.Trial: the
# sentence about it (the recording goes in the gap) and the words of that sentence
# that a rewording has to keep. The fourth status, "not found", means there was no
# attempt and is worded separately.
ENDINGS = {
    "completed": ("The test in {} was completed", "completed"),
    "stopped early": ("The test in {} was stopped early", "stopped early"),
    "recording ended": ("The test in {} was still under way when the recording ended", "still under way when the recording ended"),
}


@dataclass(frozen=True)
class Sentence:
    """One fact of the note.

    ``id``, ``section`` and ``text`` are returned to callers, along with the
    recordings the sentence is about. The other fields say how the sentence may be used.
    """

    id: str
    section: str
    text: str
    about: tuple[int, ...]  # the recordings it is about, as positions in time order
    subjects: tuple[str, ...] = ()  # the scores or measures whose value it gives or explains
    # Phrases a rewording must keep unchanged. A sentence with none is never sent to
    # the language model.
    keep: tuple[str, ...] = ()
    summary: bool = False  # part of the summary paragraph
    core: bool = False  # part of the findings of a report: the summary and the headline measures
    typed: bool = False  # contains text the clinician typed, which is never sent to the language model
    keys: tuple[str, ...] = ()  # the same scores or measures by key, matching the rows of the comparison
    t: float | None = None  # the moment on the recording's timeline it is about, in seconds
    gives: bool = False  # states the value of its subjects (and not a reason for it)
    # For a change in a score: the baseline recording, the later one, and the direction ("faster"; "" for none).
    change: tuple[int, int, str] | None = None
    # The short form used in a report, under a line that already names the recording: the value with its unit and
    # status, and nothing else. Empty if the sentence only needs the recording's name removed there.
    brief: str = ""
    detail: str = ""  # what the brief form leaves out (how many, the spread, the reasons), for the app to show on demand
    lead: bool = False  # the line that names the recording, ahead of everything else a report says about it
    why: str = ""  # for a reason: the status it explains
    # The kind of statement, for kinds a question can ask for: "ending" (how the test ended), "trial start",
    # "trial end", and "items <kind>" for the longest or shortest times of single pegs, blocks or turns of that kind.
    tag: str = ""


# The single items a test counts, by cycle kind in the results: the name for the time of one item, and the word that
# goes before an item's number ("peg 4" is the fourth peg placed).
ITEM_KINDS = {"insert": ("times to place a peg", "peg"), "remove": ("times to take a peg out", "peg"),
              "transfer": ("times to carry a block over", "block"), "turn": ("times to turn a peg", "peg")}
# Words a question uses to name one kind of item ("which pegs took longest to place?").
ITEM_WORDS = {"insert": re.compile(r"\b(?:plac\w*|put(?:ting)? in|insert\w*)\b"), "remove": re.compile(r"\b(?:remov\w*|tak\w+ out|took out|put(?:ting)? back)\b"),
              "transfer": re.compile(r"\b(?:carr\w*|transfer\w*|blocks?)\b"), "turn": re.compile(r"\b(?:turn\w*|flip\w*)\b")}
# Progress words that add nothing to how the test ended; the sentence about the ending leaves them out.
SAYS_NOTHING = frozenset({"", "done", "complete", "completed", "finished", "ended", "all done"})


# ---------------------------------------------------------------------------
# Words and numbers
# ---------------------------------------------------------------------------


def _rounded(value: float, decimals: int) -> float:
    """Round the way the app does: a half rounds up, for negative numbers too."""
    scale = 10 ** decimals
    return math.floor(value * scale + 0.5) / scale


def _number(value: float) -> str:
    """A number as the app prints it: at most three decimals and no trailing zeros.

    The minus sign is a plain hyphen. The note is copied into other programs, and
    one that drops characters it does not know would turn -1.74 into 1.74.
    """
    return f"{_rounded(value, 3):.3f}".rstrip("0").rstrip(".")


def _signed(value: float) -> str:
    return ("+" if value > 0 else "") + _number(value)


def _moment(seconds: float) -> str:
    """A moment on the recording's own clock, as the app prints it under the videos: "12.40 s"."""
    return f"{_rounded(seconds, 2):.2f} s"


def _unit(value: float, unit: str) -> str:
    """The unit as written after this number: singular for exactly one ("1 peg")."""
    return unit[:-1] if abs(value) == 1 and len(unit) > 2 and unit.isalpha() and unit.endswith("s") else unit


def _quantity(value: float, unit: str, number=_number) -> str:
    """A number with its unit: "21.75 s", "16.3%", "1 peg", "-1.74". ``number`` prints the number itself."""
    if not unit or unit == "%":
        return number(value) + unit
    return f"{number(value)} {_unit(value, unit)}"


def _has_number(value: dict) -> bool:
    return value["value"] is not None and value["status"] != UNAVAILABLE


def _shown(value: dict, n: int | None = None, spread: list[float] | None = None) -> str:
    """A value as the note prints it: number and unit, then any qualifiers in parentheses.

    ``n`` and ``spread`` are those of a movement measure: how many movements or
    cycles the value summarizes, and the interquartile range when it is a median.
    """
    if not _has_number(value):
        return UNAVAILABLE
    remarks = [] if value["status"] == MEASURED else [value["status"]]
    if spread:
        remarks += [f"median, n = {n}" if n else "median",
                    f"interquartile range {_number(spread[0])} to {_quantity(spread[1], value['unit'])}"]
    elif n:
        remarks.append(f"n = {n}")
    text = _quantity(value["value"], value["unit"])
    return f"{text} ({'; '.join(remarks)})" if remarks else text


def _brief(value: dict) -> str:
    """A value as a report prints it: number, unit, and its status unless it is simply measured."""
    if not _has_number(value):
        return UNAVAILABLE
    text = _quantity(value["value"], value["unit"])
    return text if value["status"] == MEASURED else f"{text} ({value['status']})"


def _behind(value: dict, n: int | None = None, spread: list[float] | None = None) -> str:
    """The detail a report leaves out of a value's line: how many items it summarizes, their spread, and the reasons
    it is not simply measured."""
    parts = []
    if _has_number(value) and spread:
        parts.append((f"Median, n = {n}" if n else "Median") + f"; interquartile range {_number(spread[0])} to {_quantity(spread[1], value['unit'])}.")
    elif _has_number(value) and n:
        parts.append(f"n = {n}.")
    reasons = [] if value["status"] == MEASURED else [_closed(reason) for reason in value.get("reasons") or []]
    if reasons:
        parts.append(f"{_capital(value['status'])}: {' '.join(reasons)}")
    return " ".join(parts)


def _direction_word(change: dict, unit: str) -> str:
    """The one word for the direction of a change in a test score; empty when nothing changed."""
    amount = change["absolute"]
    if amount == 0:
        return ""
    return ("faster" if amount < 0 else "slower") if unit == "s" else ("more" if amount > 0 else "fewer")


def _direction(change: dict, unit: str) -> str:
    """A change in a test score in the test's own terms: a time got faster or slower, a count got more or fewer."""
    amount, word = change["absolute"], _direction_word(change, unit)
    if not word:
        return "no change"
    if unit == "s":
        text = f"{_quantity(abs(amount), unit)} {word}"
    else:
        text = f"{_number(abs(amount))} {word} {_unit(amount, unit)}".rstrip()
    return text if change["percent"] is None else f"{text} ({_signed(change['percent'])}%)"


def _whole(value: float) -> str:
    """A number rounded to a whole number, which is as precise as a joint angle from a tracked hand gets."""
    return _number(_rounded(value, 0))


def _plain_number(entry) -> float | None:
    """The number in an entry that is either a bare number or a value dict with a status; None if there is none."""
    number = entry.get("value") if isinstance(entry, dict) else entry
    return float(number) if isinstance(number, (int, float)) and not isinstance(number, bool) and math.isfinite(number) else None


# A moment named by a quality-panel sentence or a reason: "The board was pushed at about 3.5 s".
_AT = re.compile(r"\bat (?:about )?(\d+(?:\.\d+)?) s\b")


def _moment_in(text: str) -> float | None:
    found = _AT.search(text)
    return float(found[1]) if found else None


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def _inline(name: str) -> str:
    """A label as written inside a sentence: "Peak speed" becomes "peak speed", "SPARC" stays."""
    return name if name[:2].isupper() else name[:1].lower() + name[1:]


def _listed(names: list[str]) -> str:
    """Names joined into a list for a sentence: "Peak speed, movement time and pegs turned"."""
    later = [_inline(name) for name in names[1:]]
    return names[0] if not later else ", ".join([names[0], *later[:-1]]) + " and " + later[-1]


def _closed(text: str) -> str:
    """Quoted text ending in a period: a reason or a typed note may come without one."""
    text = " ".join(text.split())
    return text if text.endswith((".", "!", "?")) else text + "."


def _says_more(places: list[int], row: dict, group: dict) -> bool:
    """Whether a row of a comparison is the test's score in another form and differs from the score in one of these places.

    The time with penalties of the Functional Dexterity Test is such a row. If it
    equals the score (no penalties were entered), it would only repeat the score.
    """
    form = compare.SCORE_COUNTS.get(group["task"])
    if form is None or row["key"] != f"count.{form}":
        return False
    score = next(r for r in group["rows"] if r["key"] == "score")
    for place in places:
        value = row["values"][place]
        if value and _has_number(value) and value["value"] != (score["values"][place] or {}).get("value"):
            return True
    return False


def _tells(item: dict, reason: str, alone: bool) -> bool:
    """Whether a quality-panel item, as the note words it, already states one of a score's or count's reasons.

    The note reports every item that found something. The comparison adds the facts
    of the items that affect the score to the score's reasons
    (compare.checks_on_score), and an item can repeat a reason and add a request
    (compare.says_again). In a recording analyzed with one camera (``alone``), the
    cameras item replaces each value's own sentence about what a single camera could
    not do (compare.restates_one_camera).
    """
    return item["status"] != MEASURED and ((item["affects_score"] and reason == compare.as_fact(item)) or compare.says_again(item, reason)
                                           or (alone and compare.restates_one_camera(item, reason)))


def _task(result: dict) -> dict:
    """The test detector's output for a recording; empty when no test was recognized."""
    task = result.get("task") or {}
    return task if task.get("task") else {}


def _headline(result: dict) -> list[dict]:
    """The movement measures of a recording that the app shows on its first screen."""
    return [measure for measure in result.get("measures") or [] if measure.get("headline")]


def _joints(result: dict) -> list[dict]:
    """The joints for which a result has a range of motion."""
    return (result.get("rom") or {}).get("joints") or []


def _side(result: dict) -> str | None:
    return (result.get("tested_hand") or {}).get("side")


def _review(result: dict) -> dict:
    return result.get("review") or {}


def _started(result: dict) -> datetime | None:
    started_at = result["recording"].get("started_at")
    return datetime.fromisoformat(started_at) if started_at else None


def _clock(moment: datetime, seconds: bool = False) -> str:
    """A time of day as the app shows it everywhere else: on the 12-hour clock, "12:35 PM", "9:05:40 AM"."""
    return f"{moment.hour % 12 or 12}:{moment:%M}{f':{moment:%S}' if seconds else ''} {'AM' if moment.hour < 12 else 'PM'}"


def recording_times(recordings: list[dict]) -> list[str]:
    """Date and time of each recording, with just enough precision to distinguish the selected ones: "Nov 24, 2026, 12:35 PM".

    ``recordings`` are the "recording" parts of their results. Two attempts are often
    recorded within the same minute, so seconds are added when minutes are not
    enough. A recording without a known start is called "unknown date" with its
    folder name in parentheses, and recordings that even seconds do not distinguish
    get their folder name added the same way.
    """
    starts = [datetime.fromisoformat(recording["started_at"]) if recording.get("started_at") else None for recording in recordings]
    for seconds in (False, True):
        times = [f"{MONTHS[start.month - 1][:3]} {start.day}, {start.year}, {_clock(start, seconds)}" if start else None for start in starts]
        dated = [time for time in times if time]
        if len(set(dated)) == len(dated):
            break
    names = [recording["name"] for recording in recordings]
    return [time if time and times.count(time) == 1 else f"{time or 'unknown date'} ({name})" for time, name in zip(times, names)]


# ---------------------------------------------------------------------------
# The note
# ---------------------------------------------------------------------------


class _Note:
    """The sentences and tables for one selection of recordings."""

    def __init__(self, results: list[dict], every: bool = False) -> None:
        # The note contains the headline measures. With ``every`` it also contains every
        # other measure, how each changed, the longest and shortest single movements, when
        # each timed trial started and ended, and how far each score can be trusted, for
        # questions that ask about them.
        self.every = every
        self.results = sorted(results, key=lambda r: r["recording"].get("started_at") or "")
        self.times = recording_times([result["recording"] for result in self.results])
        self.labels = [f"the recording of {time}" for time in self.times]
        self.sentences: list[Sentence] = []
        self.tables: list[dict] = []

        # The comparison exactly as the comparison view gets it. For each group of
        # recordings of one test, hand and score, ``members`` holds their positions here.
        position = {result["recording"]["id"]: i for i, result in enumerate(self.results)}
        self.groups = [(group, [position[member["id"]] for member in group["recordings"]])
                       for group in compare.compare(self.results)["groups"]]
        # Score and counts of each recording, read from the comparison's rows so
        # that both show the same values in the same order. The clinician's own
        # score comes from the review, along with how they took it.
        self.scored: dict[int, list[tuple[str, dict]]] = {}
        # Which of those names the summary includes: the score and, if it differs from
        # the score, the count that is the score in another form.
        self.summarized: dict[int, set[str]] = {}
        # A reason that a quality-panel item already states (``_tells``) is left out of
        # the reasons of the scores and counts, because the item appears under "What
        # limits trust" or "Also noted". For each panel item, by index, the names of
        # the values it explains are kept.
        self.told: dict[int, list[tuple[str, ...]]] = {}
        # The key of each score, count, measure and joint of a recording, by the name the note uses for it.
        self.keys: dict[int, dict[str, str]] = {
            i: {compare.OWN_SCORE: compare.OWN_SCORE_KEY, **{entry["label"]: entry["key"] for entry in (*(result.get("measures") or []), *_joints(result))}}
            for i, result in enumerate(self.results)}
        for group, members in self.groups:
            for place, i in enumerate(members):
                rows = [row for row in group["rows"] if row["group"] == "Test score" and row["key"] != compare.OWN_SCORE_KEY
                        and row["values"][place]]
                values = [row["values"][place] for row in rows]
                items = (self.results[i].get("quality") or {}).get("items", [])
                alone = compare.one_camera(self.results[i])
                self.scored[i] = [(row["label"], {**value, "reasons": [reason for reason in value["reasons"]
                                                                      if not any(_tells(item, reason, alone) for item in items)]})
                                  for row, value in zip(rows, values)]
                self.keys[i].update({row["label"]: row["key"] for row in rows})
                self.summarized[i] = {row["label"] for row in rows if row["key"] == "score" or _says_more([place], row, group)}
                self.told[i] = [tuple(row["label"] for row, value in zip(rows, values) if any(_tells(item, reason, alone) for reason in value["reasons"]))
                                for item in items]

        self._recordings()
        self._scores()
        self._changes()
        self._measures()
        self._range_of_motion()
        if every:
            self._single_movements()
        self._limits()
        self._clinician()

    def _say(self, section: str, text: str, about: list[int], *, subjects: tuple[str, ...] = (), keep: tuple[str, ...] = (),
             summary: bool = False, core: bool | None = None, typed: bool = False, keys: tuple[str, ...] | None = None,
             t: float | None = None, gives: bool = False, change: tuple[int, int, str] | None = None, brief: str = "", detail: str = "",
             lead: bool = False, why: str = "", tag: str = "") -> None:
        if keys is None:
            keys = tuple(dict.fromkeys(self.keys[i][name] for i in about for name in subjects if name in self.keys[i]))
        self.sentences.append(Sentence(f"s{len(self.sentences) + 1}", section, text, tuple(about), subjects, keep, summary,
                                       summary if core is None else core, typed, keys, t, gives, change, brief, detail, lead, why, tag))

    def trial_start(self, i: int) -> float | None:
        """When the timed trial of a recording starts on its timeline, if one was found."""
        return (_task(self.results[i]).get("trial") or {}).get("start")

    def _table(self, title: str, columns: list[str], rows: list[list[str]]) -> None:
        if rows:
            self.tables.append({"title": title, "columns": columns, "rows": rows})

    def under_its_recording(self, sentence: Sentence) -> str:
        """A sentence as written under a heading that names its recording.

        Every sentence names the recording it is about, so it can be read on its own
        (as a fact in an answer, or as a line sent to the language model). Under
        that recording's heading the name is left out. A sentence about several
        recordings is not changed.
        """
        if len(sentence.about) != 1:
            return sentence.text
        label = self.labels[sentence.about[0]]
        if sentence.text.startswith(_capital(label)):
            return "This recording" + sentence.text[len(label):]
        for word in (" in ", " on ", " for "):
            if word + label in sentence.text:
                return sentence.text.replace(word + label, "", 1)
        return sentence.text

    def in_report(self, sentence: Sentence) -> str:
        """A sentence as a report shows it after the line that names its recording: the short form if it has one."""
        return sentence.brief if sentence.brief and len(sentence.about) == 1 else self.under_its_recording(sentence)

    def _value(self, section: str, i: int, name: str, shown: str, *, summary: bool = False, core: bool | None = None,
               typed: bool = False, brief: str = "", detail: str = "") -> None:
        """Add the sentence stating the value of a score or a measure in one recording.

        ``typed`` marks the score the clinician entered, which may come with a remark
        in their own words. Like their notes, it is never sent to the language model.
        Neither is a value whose name contains a negation: without the colon such a
        name reads as a statement of its own ("Blocks not counted: 0 blocks").
        """
        as_written = typed or any(word in COUNTED for word in _WORD.findall(name.lower()))
        # The score is the result of the timed trial, so its sentence points at the start of the trial.
        self._say(section, f"{name} in {self.labels[i]}: {shown}.", [i], subjects=(name,), keep=() if as_written else (shown,), summary=summary,
                  core=core, typed=typed, gives=True, t=self.trial_start(i) if self.keys[i].get(name) == "score" else None,
                  brief=f"{name}: {brief or shown}.", detail=detail)

    def _reasons(self, section: str, i: int, values: list[tuple[str, dict]], summarized: set[str] | frozenset[str] = frozenset()) -> None:
        """Add the reasons for every value that is not simply measured.

        Several values of a recording often share a reason (for example, no start of
        the test was found); it is then stated once, for all of them. A reason for
        one of the ``summarized`` values is part of the summary, like the value.
        """
        shared: dict[tuple[str, str], list[str]] = {}
        for name, value in values:
            if value["status"] != MEASURED:
                for reason in value["reasons"]:
                    shared.setdefault((value["status"], reason), []).append(name)
        for (status, reason), names in shared.items():
            self._say(section, f"{_listed(names)} in {self.labels[i]} ({status}): {_closed(reason)}", [i], subjects=tuple(names),
                      summary=not summarized.isdisjoint(names), t=_moment_in(reason), why=status)

    def _recordings(self) -> None:
        for i, result in enumerate(self.results):
            label, task, side = self.labels[i], _task(result), _side(result)
            test = NAMES.get(task["task"], task["task"]) if task else ""
            trial = task.get("trial") or {}
            status, progress = trial.get("status", "not found"), trial.get("progress")
            # The detector's words for how far the test got end the sentence about how it ended, unless they only
            # repeat that it ended ("completed (done)").
            if progress and " ".join(progress.lower().split()).strip(" .") in SAYS_NOTHING | {status}:
                progress = ""
            so_far, kept_so_far = (f" ({progress}).", (progress,)) if progress else (".", ())
            if task and status != "not found":
                if side:
                    self._say(RECORDINGS, f"{_capital(label)} shows the {test} done with the {side} hand.", [i],
                              keep=(test, f"{side} hand"), summary=True, lead=True, brief=f"{_capital(label[4:])}: {test}, {side} hand.")
                else:
                    self._say(RECORDINGS, f"{_capital(label)} shows the {test}.", [i], keep=(test,), summary=True, lead=True,
                              brief=f"{_capital(label[4:])}: {test}.")
                # A status this module does not know is passed on in the detector's wording.
                sentence, kept = ENDINGS.get(status, ("The test in {} ended as: {}", status))
                self._say(RECORDINGS, sentence.format(label, status) + so_far, [i], keep=(kept, *kept_so_far), summary=True,
                          t=trial.get("start"), tag="ending")
                if self.every:
                    self._trial_times(i, trial)
            else:
                # Nothing was seen being done: either no test at all, or a test's equipment on the table and no attempt at it.
                if task:
                    self._say(RECORDINGS, f"The equipment for the {test} was seen in {label}.", [i],
                              keep=(f"equipment for the {test}",), summary=True, lead=True,
                              brief=f"{_capital(label[4:])}: the equipment for the {test} was seen.")
                    self._say(RECORDINGS, f"No attempt at the test was found in {label}{so_far}", [i],
                              keep=("no attempt at the test was found", *kept_so_far), summary=True)
                else:
                    self._say(RECORDINGS, f"No test was recognized in {label}.", [i], keep=("no test was recognized",), summary=True,
                              lead=True, brief=f"{_capital(label[4:])}: no test was recognized.")
                if side:
                    self._say(RECORDINGS, f"The {side} hand was tracked in {label}.", [i], keep=(f"{side} hand", "tracked"), summary=True)

            attempts = task.get("attempts") or []
            if len(attempts) > 1:
                timed = trial.get("start") is not None and trial.get("end") is not None
                span = f"; the one reported here runs from {_moment(trial['start'])} to {_moment(trial['end'])} on the recording" if timed else ""
                self._say(RECORDINGS, f"{_capital(label)} holds {len(attempts)} attempts at the test{span}.", [i],
                          t=trial["start"] if timed else None)
            source = (task.get("selection") or {}).get("source")
            if source == "clinician":
                self._say(RECORDINGS, f"The test in {label} was chosen by the clinician.", [i])
            elif source == "folder name":
                self._say(RECORDINGS, f"The test in {label} was taken from the name of its folder; the video alone did not settle it.", [i])
            if (result.get("tested_hand") or {}).get("source") == "clinician":
                self._say(RECORDINGS, f"The hand in {label} was set by the clinician.", [i])
            if _review(result).get("excluded"):
                self._say(RECORDINGS, f"{_capital(label)} is marked as excluded by the clinician and is left out of the comparisons.", [i],
                          summary=True)

    def _trial_times(self, i: int, trial: dict) -> None:
        """When the timed trial of a recording started and ended on its timeline, the source of each moment, and how
        uncertain each is. Used for questions that ask about them."""
        for word, verb in (("start", "started"), ("end", "ended")):
            at, span, rule = trial.get(word), trial.get(f"{word}_span"), trial.get(f"{word}_rule")
            if at is None:
                self._say(RECORDINGS, f"The {word} of the timed trial in {self.labels[i]} was not found.", [i])
                continue
            if trial.get(f"{word}_source") == "clinician":
                how = "set by the clinician"
            else:
                # A span narrower than the printed precision is not shown as a span.
                open_to = span and _moment(span[0]) != _moment(span[1])
                how = "found by the software" + (f"; it can have been anywhere from {_moment(span[0])} to {_moment(span[1])}" if open_to else "")
            self._say(RECORDINGS, f"The timed trial in {self.labels[i]} {verb} at {_moment(at)} on the recording's timeline ({how}).", [i], t=at,
                      tag=f"trial {word}")
            if rule and trial.get(f"{word}_source") != "clinician":
                self._say(RECORDINGS, f"What the software takes as the {word} of the timed trial in {self.labels[i]}: {_closed(rule)}", [i], t=at)

    def _trust(self, i: int, limits: list[tuple[dict, tuple[str, ...]]]) -> None:
        """How far the score of a recording can be trusted and what limits that, one sentence each. Used for questions
        that ask how reliable a result is without naming it."""
        scored = self.scored.get(i) or []
        if not scored:
            return
        (name, value), label = scored[0], self.labels[i]
        status = value["status"] if _has_number(value) else UNAVAILABLE
        overall = (self.results[i].get("quality") or {}).get("overall")
        rated = f"; the quality checks rate trust in this recording overall as {overall}" if overall else ""
        # These do not have the score as their subject: a question that names the score wants its value, not these.
        self._say(LIMITS, f"The score in {label}, {_inline(name)}, is {status}{rated}.", [i], keys=("score",), t=self.trial_start(i))
        against = [*([] if status == MEASURED else map(_closed, value["reasons"])), *(compare.as_fact(item) for item, _ in limits)]
        self._say(LIMITS, f"What limits trust in the score in {label}: {' '.join(against)}" if against
                  else f"Nothing the software found limits trust in the score in {label}.", [i], keys=("score",))

    def _scores(self) -> None:
        for i, result in enumerate(self.results):
            label, task = self.labels[i], _task(result)
            values, summarized = self.scored.get(i, []), self.summarized.get(i, set())
            # Name, value as printed, whether the clinician typed it, the value as a report prints it, and its detail.
            stated = [(name, _shown(value), False, _brief(value), _behind(value)) for name, value in values]
            entered = _review(result).get("clinician_score")
            if entered:
                method = f" ({entered['method']})" if entered.get("method") else ""
                # Beside the software's score: straight after it, before the counts.
                stated.insert(1, (compare.OWN_SCORE, _quantity(entered["value"], entered["unit"]) + method, True, "", ""))
            for name, shown, typed, brief, behind in stated:
                # The summary has the scores and what limits trust in the software's score.
                # The other counts appear only in the note.
                self._value(SCORES, i, name, shown, summary=typed or name in summarized, typed=typed, brief=brief, detail=behind)
            self._reasons(SCORES, i, values, summarized)

            trial = task.get("trial") or {}
            by_hand = [word for word in ("start", "end") if trial.get(f"{word}_source") == "clinician"]
            if by_hand:
                self._say(SCORES, f"The {' and the '.join(by_hand)} of the timed trial in {label} {'was' if len(by_hand) == 1 else 'were'} "
                                  "set by the clinician.", [i], subjects=tuple(name for name, _ in values[:1]), t=trial.get("start"))

    def _changes(self) -> None:
        def heading_of(group: dict) -> str:
            return NAMES.get(group["task"], group["task"]) + (f", {group['hand']} hand" if group["hand"] else "")

        # Recordings of one test and hand that were scored differently (blocks counted
        # over a different length of time) are in separate groups and never compared.
        scored_differently: dict[tuple, list[tuple[dict, list[int]]]] = {}
        for group, members in self.groups:
            scored_differently.setdefault((group["task"], group["hand"]), []).append((group, members))
        for kinds in scored_differently.values():
            if len(kinds) > 1:
                labels = [group["outcome_label"] for group, _ in kinds]
                self._say(CHANGE, f"{heading_of(kinds[0][0])}: {_listed([_inline(labels[0]), *labels[1:]])} are different scores, so "
                                  "recordings scored one way are not compared with those scored another.",
                          sorted(i for _, members in kinds for i in members), summary=True)

        for group, members in self.groups:
            taking_part = [place for place, member in enumerate(group["recordings"]) if not member["excluded"]]
            if len(taking_part) < 2:
                continue
            heading = heading_of(group)
            where = [self.labels[i] for i in members]

            # The software's score, the clinician's own, and the score with penalties where it differs from the score.
            told = [row for row in group["rows"] if row["key"] in ("score", compare.OWN_SCORE_KEY) or _says_more(taking_part, row, group)]
            for row in told:
                base = row["base"]
                for place in taking_part:
                    value, change = row["values"][place], row["change"][place]
                    typed = row["key"] == compare.OWN_SCORE_KEY
                    if change:
                        self._say(CHANGE, f"{heading}, {_inline(row['label'])}: {_shown(row['values'][base])} in {where[base]} and "
                                          f"{_shown(value)} in {where[place]}, {_direction(change, row['unit'])}.",
                                  [members[base], members[place]], subjects=(row["label"],), summary=True, typed=typed, gives=True,
                                  change=(members[base], members[place], _direction_word(change, row["unit"])))
                    elif place != base and (value or row["key"] == "score"):
                        status = value["status"] if value and _has_number(value) else UNAVAILABLE
                        self._say(CHANGE, f"{row['label']} in {where[place]}: {status}, not compared.", [members[place]],
                                  subjects=(row["label"],), summary=True, typed=typed)
            score, own = told[0], next((row for row in told if row["key"] == compare.OWN_SCORE_KEY), None)
            # Two changes side by side are easily read as agreeing, so the note says when they go in opposite directions.
            if own and own["base"] == score["base"]:
                for place in taking_part:
                    software, clinician = score["change"][place], own["change"][place]
                    if software and clinician and software["absolute"] * clinician["absolute"] < 0:
                        self._say(CHANGE, f"{heading}: from {where[score['base']]} to {where[place]}, the software's score and the "
                                          "clinician's own score changed in opposite directions.",
                                  [members[score["base"]], members[place]], subjects=(score["label"], compare.OWN_SCORE), summary=True)
            if any(score["change"]) and group["measurement_error_note"]:
                self._say(CHANGE, group["measurement_error_note"], [members[place] for place in taking_part], summary=True)

            # A movement measure taken from a different point of the hand than the one it would be compared with.
            apart: dict[tuple, list[str]] = {}
            for row in group["rows"]:
                points, base = row.get("points"), row["base"]
                if row["headline"] and points and base is not None:
                    for place in taking_part:
                        if place != base and row["values"][place] and _has_number(row["values"][place]) and points[place] != points[base]:
                            apart.setdefault((place, base, points[place], points[base]), []).append(row["label"])
            for (place, base, point, base_point), names in apart.items():
                self._say(CHANGE, f"{_listed(names)} in {where[place]} came from the {point}, and in {where[base]} from the {base_point}; "
                                  "values taken from different points of the hand are not compared.",
                          [members[base], members[place]], subjects=tuple(names))

            rows = []
            for row in group["rows"]:
                tabled = (row["group"] == "Test score" and not row["diagnostic"]) or row["headline"]
                if not (tabled or (self.every and not row["diagnostic"])):
                    continue
                base = row["base"]
                # The change of a percentage is given in percentage points, to distinguish it from the change in percent beside it.
                unit = "percentage points" if row["unit"] == "%" else row["unit"]
                for place in taking_part:
                    change = row["change"][place]
                    if change and self.every and row not in told:
                        # Only a score has a direction that can be named; any other change is given by its size and sign.
                        percent = "" if change["percent"] is None else f" ({_signed(change['percent'])}%)"
                        self._say(CHANGE, f"{heading}, {_inline(row['label'])}: {_shown(row['values'][base])} in {where[base]} and "
                                          f"{_shown(row['values'][place])} in {where[place]}, a change of "
                                          f"{_quantity(change['absolute'], unit, _signed)}{percent}.",
                                  [members[base], members[place]], subjects=(row["label"],), gives=True)
                    if change and tabled:
                        rows.append([row["label"], self.times[members[base]], _shown(row["values"][base]),
                                     self.times[members[place]], _shown(row["values"][place]),
                                     _quantity(change["absolute"], unit, _signed),
                                     "" if change["percent"] is None else _signed(change["percent"]) + "%"])
            title = heading + (f", {_inline(group['outcome_label'])}" if len(scored_differently[(group["task"], group["hand"])]) > 1 else "")
            self._table(f"{title}: change from the first recording that can be compared",
                        ["Result", "From", "First value", "To", "Later value", "Change", "Change in percent"], rows)

    def _told_measures(self, result: dict) -> list[dict]:
        """The measures of a recording that the note reports: the headline ones, or all of them with ``every``.

        The lowest, highest and range of a joint's angle, which the results also list as measures, are reported once,
        under the joints."""
        if not self.every:
            return _headline(result)
        return [measure for measure in result.get("measures") or [] if measure.get("headline") or measure.get("group") != ROM or not _joints(result)]

    def _measures(self) -> None:
        for i, result in enumerate(self.results):
            for measure in self._told_measures(result):
                self._value(MEASURES, i, measure["label"], _shown(measure["value"], measure.get("n"), measure.get("spread")),
                            core=bool(measure.get("headline")), brief=_brief(measure["value"]),
                            detail=_behind(measure["value"], measure.get("n"), measure.get("spread")))

    def _range_of_motion(self) -> None:
        """The range of each joint angle in each recording, then the reasons for those that are not simply measured.

        The joints come from the result's ``rom`` part. Angles are given in whole
        degrees. Joints without a range are listed together, per recording, as not
        available.
        """
        for i, result in enumerate(self.results):
            joints, missing = _joints(result), []
            for joint in joints:
                low, high = _plain_number(joint.get("min")), _plain_number(joint.get("max"))
                status = joint.get("status", MEASURED)
                if status == UNAVAILABLE or low is None or high is None:
                    missing.append(joint["label"])
                    continue
                remark = "" if status == MEASURED else f" ({status})"
                self._say(ROM, f"{joint['label']} in {self.labels[i]} ranged from {_whole(low)} to {_quantity(_rounded(high, 0), 'degrees')}{remark}.",
                          [i], subjects=(joint["label"],), gives=True)
            if missing:
                self._say(ROM, f"Not available in {self.labels[i]}: {_inline(_listed(missing))}.", [i], subjects=tuple(missing))
            self._reasons(ROM, i, [(joint["label"], {"status": joint.get("status", MEASURED), "reasons": joint.get("reasons") or []})
                                   for joint in joints])

    def _single_movements(self) -> None:
        """The longest and shortest times of single pegs, blocks or turns in each recording, and of its movements, with
        when each began.

        A cycle is one counted peg, block or turn, numbered as in the result
        (``cycles``). Its time runs from the previous item, or from the start of the
        timed trial, to the moment it was counted. Each kind of cycle (pegs placed,
        pegs taken out) is reported separately, with the numbers the timeline shows.
        A result that has no numbered cycles gets the times from one counted event to
        the next instead: the intervals whose median is its time per item
        (``measures.cycle_times``). The movements are the ones the movement measures
        were taken from.
        """
        def told(kind: str, spans: list[tuple[float, float, str]], i: int, tag: str = "") -> None:
            if len(spans) < 2:
                return
            few = min(3, len(spans))
            ranked = sorted(spans, key=lambda span: _rounded(span[1], 2) - _rounded(span[0], 2))
            for word, chosen in (("longest", ranked[::-1][:few]), ("shortest", ranked[:few])):
                # The length is computed from the span as printed, so the three numbers agree.
                listed = "; ".join(f"{name}{_quantity(_rounded(end, 2) - _rounded(start, 2), 's')} (from {_moment(start)} to {_moment(end)})"
                                   for start, end, name in chosen)
                self._say(DETAIL, f"The {few} {word} of the {len(spans)} {kind} in {self.labels[i]}: {listed}.", [i], t=chosen[0][0], tag=tag)

        for i, result in enumerate(self.results):
            task = _task(result)
            trial = task.get("trial") or {}
            cycles = result.get("cycles") or []
            for kind in dict.fromkeys(cycle.get("kind") for cycle in cycles):
                what, item = ITEM_KINDS.get(kind, (f"cycles of the kind {kind}" if kind else "cycles", "cycle"))
                told(what, [(cycle["t0"], cycle["t1"], f"{item} {cycle['n']}, ") for cycle in cycles if cycle.get("kind") == kind], i,
                     tag=f"items {kind or ''}".strip())
            if not cycles and task:
                told("times from one counted event to the next", [(start, end, "") for start, end in cycle_times(task, trial.get("start"), trial.get("end"))[1]], i,
                     tag="items")
            told("movements", [(start, end, "") for start, end in (result.get("curves") or {}).get("units") or []], i)

    def _limits(self) -> None:
        """The quality-panel items that limit each recording's score, then the reasons of its movement measures; under
        a separate heading, what the panel found that does not affect the score.

        A panel item that limits a score is about that score, just as the score's
        reasons are, and the summary includes it with the score. An item that states
        a reason of a value is about that value too. The reasons of the measures are
        listed here and not with the measures: they are long, several measures share
        them, and next to the values they would bury the values. Items that do not
        affect the score (the test's remarks, images a camera could not read, hand
        tracking) are reported without a status, because a status there would read
        as applying to the score. A request from the panel is reported as a fact
        (``compare.as_fact``).
        """
        for i, result in enumerate(self.results):
            quality = result.get("quality")
            items = quality["items"] if quality else []
            found = [(item, names) for item, names in zip(items, self.told.get(i, [()] * len(items))) if item["status"] != MEASURED]
            limits = [(item, names) for item, names in found if item["affects_score"]]
            for item, names in limits:
                self._say(LIMITS, f"{item['label']} in {self.labels[i]} ({item['status']}): {compare.as_fact(item)}", [i],
                          subjects=names, summary=not self.summarized.get(i, set()).isdisjoint(names), t=_moment_in(item["text"]))
            if quality and not limits:
                self._say(LIMITS, f"The quality checks raised nothing that bears on the score in {self.labels[i]}.", [i])
            if self.every:
                self._trust(i, limits)
            self._reasons(LIMITS, i, [(measure["label"], measure["value"]) for measure in self._told_measures(result)])
            for item, names in found:
                if not item["affects_score"]:
                    self._say(NOTED, f"{item['label']} in {self.labels[i]}: {compare.as_fact(item)}", [i], subjects=names,
                              t=_moment_in(item["text"]))

    def _clinician(self) -> None:
        for i, result in enumerate(self.results):
            review = _review(result)
            reviewer = (review.get("reviewer") or "").strip()
            by = f" by {reviewer}" if reviewer else ""
            if (review.get("note") or "").strip():
                self._say(CLINICIAN, f"Clinician's note{by} on {self.labels[i]}: {_closed(review['note'])}", [i], typed=True)
            for mark in review.get("marks") or []:
                said = f": {_closed(mark['label'])}" if mark["label"].strip() else "."
                # A mark is a moment, or a span when it has an end; its kind is the short tag the clinician gave it.
                when = f"at {_moment(mark['t'])}" if mark.get("t_end") is None else f"from {_moment(mark['t'])} to {_moment(mark['t_end'])}"
                kind = f" ({mark['kind'].strip()})" if (mark.get("kind") or "").strip() else ""
                self._say(CLINICIAN, f"Clinician's mark{by} in {self.labels[i]} {when}{kind}{said}", [i], typed=True, t=mark["t"])


def _by_recording(sentences: list[Sentence]) -> list[Sentence]:
    """Sentences in paragraph order: everything about one recording together, then the sentences that compare recordings."""
    return sorted(sentences, key=lambda s: (s.section == CHANGE, s.about if s.section != CHANGE else ()))


def build(results: list[dict], settings: Settings, with_prose: bool = False, form: str | None = None, rom: bool | None = None) -> dict:
    """The note for the selected recordings of one patient, in the shape described in docs/api.md.

    ``results`` are the result.json contents of at least one recording. ``form`` is
    the format of the report (FORMATS). With ``with_prose`` the local language model
    is asked to write the report's assessment and plan from the findings. Its text
    is used only if it passes the check, and the findings are the software's
    sentences either way. ``rom`` says whether the report includes the section on
    range of motion. By default a report on one recording includes it and a report
    on several does not: with several, the range-of-motion lines of every recording
    would outweigh the scores and their changes, which are the reason for selecting
    several recordings.

    Without a format (the request sent by the note page of earlier app versions), the
    report is the narrative one with the software's own assessment and plan.
    ``with_prose`` then returns the summary paragraph reworded by the model, or the
    reason there is none.
    """
    note = _Note(results)
    prose = None
    tail = _tail(note, settings, ask=with_prose and form is not None)
    if with_prose and form is None:
        wording = _reword(_by_recording([s for s in note.sentences if s.summary]), note.labels, settings)
        prose = {"text": wording.text, "model": settings.ollama_model, "sentences_kept": wording.kept,
                 "sentences_replaced": len(wording.faults), "status": wording.status, "detail": wording.detail}
    return {
        "patient": note.results[0]["recording"]["patient"],
        "generated": datetime.now().isoformat(timespec="seconds"),
        "recordings": [{"id": r["recording"]["id"], "name": r["recording"]["name"], "started_at": r["recording"].get("started_at"),
                        "when": when, "task": _task(r).get("task"), "hand": _side(r)} for r, when in zip(note.results, note.times)],
        "sentences": [{"id": s.id, "section": s.section, "text": s.text, "short": note.under_its_recording(s),
                       "recordings": [note.results[i]["recording"]["id"] for i in s.about]} for s in note.sentences],
        "tables": note.tables,
        "prose": prose,
        "notice": NOTICE,
        "format": form or "narrative",
        "sections": _sections(note, form or "narrative", tail, with_rom=len(note.results) == 1 if rom is None else rom),
        "check": {"status": tail.status, "items": tail.items, "removed": tail.removed},
        "model": settings.ollama_model if tail.source == "model" else None,
    }


# ---------------------------------------------------------------------------
# Asking the language model
# ---------------------------------------------------------------------------

# Settings of every request, from the trial described at the top. Reasoning is
# switched off (it took three to five times as long and changed nothing). Randomness
# is off and the seed fixed, so the same draft gives the same wording. The context
# size is always sent. Without it the program picks one and silently truncates a
# longer prompt, and changing it between requests reloads the model.
NUM_CTX = 4096
SEED = 7
# Longest draft, in characters: the summary of eight to ten recordings. Replies ran
# to 0.22 to 0.28 tokens per character of draft, so the reply to a draft this long
# is about 550 tokens.
MAX_DRAFT_CHARS = 2000
# Longest reply, in tokens: half as much again as the longest draft should need. A
# model that does not stop is cut off here.
NUM_PREDICT = 800
# Seconds to wait for the rewording. On an Apple M4 the model wrote 12 to 19 tokens a
# second and took 9 s to load, which puts the reply to the longest draft at 40 to 55 s.
REWORD_TIMEOUT_S = 60.0
# Seconds to wait for the list of installed models, which the program answers at once.
LIST_TIMEOUT_S = 3.0
# English averages about four characters per token. A prompt counted at fewer tokens
# than one per this many characters was not read in full.
CHARS_PER_TOKEN_AT_MOST = 6

# The model's instructions. The example is about a test that does not exist, so
# nothing in it can be mistaken for a finding.
INSTRUCTIONS = (
    "You polish the wording of a research note about recordings of tabletop hand dexterity tests.\n"
    "Each line of the DRAFT has an id and one or more sentences about one recording. The sentences are correct but read "
    "like a list. Turn each line into one flowing sentence of plain English in the past tense.\n"
    "\n"
    "Example. Draft line: x1: Recording Q shows the Example Test done with the left hand. The test in recording Q was "
    "stopped early (2 of 7 parts done). Time on parts in recording Q: 3 units (estimated).\n"
    'Reply: {"x1": "In recording Q, the Example Test was done with the left hand and was stopped early (2 of 7 parts done); '
    'the time on parts was 3 units (estimated)."}\n'
    "\n"
    "Rules:\n"
    "1. Keep exactly as written: every number with its unit and the words in parentheses after it; the names of tests and of "
    "what was measured; left and right; the recording label; and the words estimated, unreliable, unavailable, no and not.\n"
    '2. Add nothing that is not in the line: no interpretation, cause, comparison, judgment or advice. Join with "and" or '
    'a semicolon, never with "but", "although" or "however".\n'
    "Reply with a JSON object that gives, under each id, the sentence for that line."
)


@dataclass(frozen=True)
class _Wording:
    """A paragraph reworded by the language model, or why there is none.

    ``status`` is "checked" when the model's sentences went through the check,
    "unavailable" when the model could not be asked and "failed" when its reply
    could not be used. ``text`` is empty unless checked. ``kept`` counts the model's
    sentences used in the text, and ``faults`` says what was wrong with each one
    that was not used.
    """

    text: str
    status: str
    detail: str
    kept: int = 0
    faults: tuple[str, ...] = ()


class _NotWorded(Exception):
    """The language model returned nothing usable. The message is shown to the clinician."""

    def __init__(self, status: str, detail: str) -> None:
        super().__init__(detail)
        self.status = status


def _on_this_computer(address: str) -> bool:
    """Whether a web address points at this computer."""
    try:
        parts = urlsplit(address)
        host = parts.hostname or ""
        return parts.scheme in ("http", "https") and (host == "localhost" or ipaddress.ip_address(host).is_loopback)
    except ValueError:
        return False


class _StayHere(urllib.request.HTTPRedirectHandler):
    """Refuses to follow a redirect to another address."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# No part of a note may pass through another computer. A proxy set in the environment
# would be one, so requests bypass proxies and redirects are not followed.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}), _StayHere())


class _Refused(Exception):
    """The language model program answered a request with an error. The message is what it said."""


def _call(url: str, timeout: float, body: dict | None = None) -> dict:
    """Send one request to the language model program, posting ``body`` as JSON if given; return its JSON reply.

    An address that is not on this computer is always refused. Callers check the address in Settings first
    (``_chosen``); this guards against one that does not.
    """
    if not _on_this_computer(url):
        raise OSError("the address of the language model program is not on this computer")
    data = None if body is None else json.dumps(body).encode()
    try:
        with _DIRECT.open(urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}), timeout=timeout) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as error:
        # An error reply still has a body: read what the program says, then close it.
        with error:
            try:
                said = json.load(error)["error"]
            except (ValueError, KeyError, TypeError):
                said = f"error {error.code}"
        raise _Refused(said) from None
    if not isinstance(reply, dict):
        raise ValueError("the reply is not a JSON object")
    return reply


def _runs_elsewhere(entry: dict) -> bool:
    """Whether a listed model runs on its maker's servers: such entries are marked, and their names end in "cloud"."""
    return bool(entry.get("remote_host") or entry.get("remote_model") or str(entry.get("name", "")).endswith("cloud"))


def model_status(settings: Settings) -> dict:
    """Whether the optional language model can be used, for the Settings page.

    ``available`` lists only models that run on this computer, so no model can be
    chosen that would send a note elsewhere.
    """
    status = {"configured": settings.ollama_model, "reachable": False, "available": []}
    address = settings.ollama_url.rstrip("/")
    if not _on_this_computer(address):
        status["note"] = "The language model address is not on this computer, so it is not used."
        return status
    try:
        listed = [entry for entry in _call(address + "/api/tags", LIST_TIMEOUT_S)["models"] if isinstance(entry, dict)]
    except (OSError, ValueError, KeyError, TypeError, _Refused):
        return status
    status["reachable"] = True
    status["available"] = sorted(entry["name"] for entry in listed if isinstance(entry.get("name"), str) and not _runs_elsewhere(entry))
    return status


def _chosen(settings: Settings) -> None:
    """Raise _NotWorded unless Settings name a language model at an address on this computer. Sends no request."""
    if not settings.ollama_model:
        raise _NotWorded("unavailable", "No language model has been chosen in Settings.")
    if not _on_this_computer(settings.ollama_url.rstrip("/")):
        raise _NotWorded("unavailable", "The address of the language model in Settings is not on this computer (it should read like "
                         "http://localhost:11434). Nothing from a recording is sent to another computer, so the model was not asked.")


def _installed(settings: Settings) -> None:
    """Raise _NotWorded unless the chosen language model is installed in the program on this computer and runs here."""
    model, address = settings.ollama_model, settings.ollama_url.rstrip("/")
    try:
        installed = [entry for entry in _call(address + "/api/tags", LIST_TIMEOUT_S)["models"] if isinstance(entry, dict)]
    except (OSError, ValueError, KeyError, TypeError, _Refused):
        raise _NotWorded("unavailable", "The language model program (Ollama) is not running on this computer.") from None
    entry = next((entry for entry in installed if entry.get("name") in (model, model + ":latest")), None)
    if entry is None:
        raise _NotWorded("unavailable", f"The language model {model} is not installed on this computer.")
    if _runs_elsewhere(entry) or model.endswith("cloud"):
        raise _NotWorded("unavailable", f"The language model {model} does not run on this computer. Nothing from a recording is "
                         "sent to another computer, so the model was not asked.")


def _generate(settings: Settings, instructions: str, request: str, form: dict, *, num_ctx: int = NUM_CTX, num_predict: int = NUM_PREDICT,
              timeout: float = REWORD_TIMEOUT_S) -> dict:
    """One reply of the language model to ``request`` under ``instructions``, as a JSON object matching the schema ``form``.

    Call ``_chosen`` and ``_installed`` first; this function asks whatever model
    Settings name. Raises _NotWorded when the reply cannot be used.
    """
    model, address = settings.ollama_model, settings.ollama_url.rstrip("/")
    body = {
        "model": model,
        "messages": [{"role": "system", "content": instructions}, {"role": "user", "content": request}],
        # The schema constrains the model to what was asked for; a reply that does
        # not match it is not used.
        "format": form,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "seed": SEED, "num_ctx": num_ctx, "num_predict": num_predict},
    }
    try:
        reply = _call(address + "/api/chat", timeout, body)
    except _Refused as refused:
        raise _NotWorded("failed", f"The language model program reported a problem: {refused}.") from None
    except (OSError, http.client.HTTPException) as error:
        slow = isinstance(error, TimeoutError) or isinstance(getattr(error, "reason", None), TimeoutError)
        raise _NotWorded("failed", f"The language model did not finish within {timeout:.0f} seconds." if slow
                         else "The connection to the language model program was lost.") from None
    except ValueError:
        raise _NotWorded("failed", "The reply of the language model program could not be read.") from None

    # Tokens read and written. The request was truncated if they fill the context, or
    # if the prompt has too few tokens for its length. A reply without token counts
    # cannot be shown to cover the whole request, so it is rejected too.
    read, written = reply.get("prompt_eval_count"), reply.get("eval_count")
    if not (isinstance(read, int) and isinstance(written, int)) or read + written >= num_ctx \
            or read * CHARS_PER_TOKEN_AT_MOST < len(instructions) + len(request):
        raise _NotWorded("failed", "The language model did not read the whole draft.")
    message = reply.get("message")
    message = message if isinstance(message, dict) else {}
    # Some models reason at length regardless of the settings and use up the reply on it.
    if message.get("thinking"):
        raise _NotWorded("failed", f"The language model {model} reasons before it answers and this could not be switched off. "
                         "Choose another model in Settings.")
    if reply.get("done_reason") != "stop":
        raise _NotWorded("failed", "The reply of the language model was cut off before its end.")
    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise _NotWorded("failed", "The language model returned nothing.")
    try:
        returned = json.loads(content)
    except ValueError:
        returned = None
    if not isinstance(returned, dict):
        raise _NotWorded("failed", NOT_IN_FORM)
    return returned


NOT_IN_FORM = "The reply of the language model was not in the form it was asked for."


def _ask(drafts: dict[str, str], settings: Settings) -> dict[str, str]:
    """The language model's rewording of each draft line, under the id of the line.

    Raises _NotWorded when the model cannot be asked or its reply cannot be used.
    """
    request = "DRAFT\n" + "\n".join(f"{key}: {line}" for key, line in drafts.items())
    _chosen(settings)
    if not drafts:
        raise _NotWorded("unavailable", "The facts found stand as the software wrote them: sentences of this kind are never given to "
                         "the language model to reword.")
    if len(request) > MAX_DRAFT_CHARS:
        raise _NotWorded("unavailable", "This is more than the language model is given to reword at once. Select fewer recordings, "
                         "or ask about one test, one hand or one date.")
    _installed(settings)
    # One sentence under each line's id and nothing else: the schema keeps the model
    # from joining two lines or leaving one out.
    sentences = _generate(settings, INSTRUCTIONS, request,
                          {"type": "object", "properties": {key: {"type": "string"} for key in drafts}, "required": list(drafts)})
    if not all(isinstance(sentences.get(key), str) for key in drafts):
        raise _NotWorded("failed", NOT_IN_FORM)
    return sentences


# ---------------------------------------------------------------------------
# The check on what the language model returns
# ---------------------------------------------------------------------------

# Words a rewording may add: the small words that hold a sentence together.
# Deliberately excluded are words that change what is claimed (not, no, only, both,
# all), that compare (more, less, than), or that contrast or explain facts (but,
# although, however, so, because, while).
GLUE = frozenset(
    "a an the and in on at of to for with by from during is are was were be been has have had did "
    "it its this that which when where then also there".split()
)

# Punctuation a rewording may add: marks that join and end sentences. Any other sign
# must already be in the line; "<", "~" or a question mark would change the meaning.
JOINING = frozenset(",;:.")

# Words whose count must be the same in a line and its rewording: adding or dropping
# one changes how far a value can be trusted, or reverses a statement.
COUNTED = (ESTIMATED, UNRELIABLE, UNAVAILABLE, "no", "not", "never", "without")

# Wording the note must not contain about a patient: verdicts, diagnosis, cause,
# prognosis and advice. A rewording that introduces any of it is rejected, and the
# tests check the note's own sentences against the same list.
BANNED = re.compile(
    r"\b(?:better|worse|worsen\w*|normal\w*|abnormal\w*|improv\w*|impair\w*|typical\w*|poor\w*|good|well|severe\w*|mild\w*|moderate\w*"
    r"|deficit\w*|weak\w*|delay\w*|struggl\w*|difficult\w*|successful\w*|diagnos\w*|disorder\w*|spastic\w*|patholog\w*"
    r"|because|due to|caus\w+|leads? to|leading to|suggest\w*|indicat\w*|impl(?:y|ies|ied)|consistent with|likely|probably"
    r"|prognos\w*|recover\w*|expect\w*|should|recommend\w*|advis\w*|therap\w*|treat\w*|exercis\w*)\b"
)

NUMBER_WORDS = {word: str(number) for number, word in enumerate(
    "zero one two three four five six seven eight nine ten "
    "eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
_NUMBER_WORD = re.compile(r"\b(?:" + "|".join(NUMBER_WORDS) + r")\b")
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
# A word in any script: a model barred from saying something in English has been seen to say it in another language.
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")
_SIGN = re.compile(r"[^\w\s]|_")
_LETTER = re.compile(r"\b[Rr]ecording (?P<letter>[A-Z]+)\b")


def _tidy(text: str) -> str:
    """Text with each character normalized: plain digits for full-width ones, a hyphen for a minus sign, single spaces.

    The model's sentences are normalized before they are checked, and the normalized
    sentence is the one shown, so the clinician reads exactly what was checked.
    """
    return " ".join(unicodedata.normalize("NFKC", text).replace("\N{MINUS SIGN}", "-").split())


def _plain(text: str) -> str:
    """Text in the form the check compares: normalized, lower case, small numbers as digits, "5%" for "5 %"."""
    text = _NUMBER_WORD.sub(lambda match: NUMBER_WORDS[match.group()], _tidy(text).lower())
    return re.sub(r"(\d) %", r"\1%", text)


def _stem(word: str) -> str:
    """A word without its endings, so that "end", "ends" and "ended" count as the same word.

    An ending is kept if removing it would leave a word that reverses a statement:
    "note" must not become "not".
    """
    if word.endswith(("ies", "ied")) and len(word) > 4:
        word = word[:-3] + "y"
    while True:
        for ending in ("ing", "ed", "es", "s", "e", "d"):
            rest = word[:-len(ending)]
            if word.endswith(ending) and len(rest) >= 3 and rest not in COUNTED:
                word = rest
                break
        else:
            return word


def _next_to(name: str, value: str, said: str) -> bool:
    """Whether a rewording puts a value straight after the name of what was measured.

    Only the recording, "was", "were", "is", "are" or "of", and a colon may come
    between them: "the time to complete was 30 s", "a time to complete of 30 s". A name that is
    shortened or separated from its value says something else. In the trial of the
    models, a count shown as "Transfers in recording: 48 blocks" came back as
    "transfers were 48 blocks", and "Fingertips did not cross: 0 blocks" as
    "fingertips did not cross and were 0 blocks".
    """
    between = r"(?: in recording [a-z]+)?(?: (?:was|were|is|are|of))?:? "
    return bool(re.search(r"(?<![\w.])" + re.escape(_plain(name)) + between + re.escape(_plain(value)) + r"(?!\w)", said))


def check(text: str, sources: list[Sentence], draft: str) -> str | None:
    """Why a sentence from the language model may not replace the line it restates; None if it may.

    ``sources`` are the sentences of that line, and ``draft`` is the line as sent to
    the model, with the recording called by its letter.
    """
    if {match["letter"] for match in _LETTER.finditer(text)} != {match["letter"] for match in _LETTER.finditer(draft)}:
        return "it did not name the recording as given"
    said, given = _plain(text), _plain(draft)
    if Counter(map(float, _NUMBER.findall(said))) != Counter(map(float, _NUMBER.findall(given))):
        return "a number in it differed"
    for phrase in (phrase for source in sources for phrase in source.keep):
        # Matched as whole words: "130 s" or "30 seconds" does not keep "30 s".
        if not re.search(r"(?<![\w.])" + re.escape(_plain(phrase)) + r"(?!\w)", said):
            return f'it changed or dropped "{phrase}"'
    words, known = _WORD.findall(said), _WORD.findall(given)
    for word in COUNTED:
        if words.count(word) != known.count(word):
            return f'it added or dropped the word "{word}"'
    judging = sorted(set(BANNED.findall(said)) - set(BANNED.findall(given)))
    if judging:
        return f'it used "{judging[0]}"'
    allowed = {_stem(word) for word in (*known, *GLUE)}
    added = [word for word in words if _stem(word) not in allowed]
    if added:
        return f'it added the word "{added[0]}"'
    signs = sorted(set(_SIGN.findall(said)) - set(_SIGN.findall(given)) - JOINING)
    if signs:
        return f'it added the sign "{signs[0]}"'
    # Checked last because its message is the hardest to interpret: every word and
    # number is present, but one is in the wrong place.
    for source in sources:
        for name in source.subjects:
            if not any(_next_to(name, phrase, said) for phrase in source.keep):
                return f'it did not keep "{name}" next to its value'
    return None


def _lines(sentences: list[Sentence]) -> list[list[Sentence]]:
    """The sentences the language model may reword, grouped into lines that may each become one sentence.

    A line holds what is said about one recording and has at most one value. A
    rewording of a line therefore cannot move a value to another recording or
    another measure, because the line contains no other.
    """
    lines: list[list[Sentence]] = []
    for sentence in sentences:
        if not sentence.keep:
            continue
        line = lines[-1] if lines else None
        if line and line[0].about == sentence.about and not (sentence.subjects and any(s.subjects for s in line)):
            line.append(sentence)
        else:
            lines.append([sentence])
    return lines


def _letter(position: int) -> str:
    """A, B, ... Z, AA, AB, ...: the name the language model sees for the recording at this position."""
    name = ""
    while True:
        position, last = divmod(position, 26)
        name = chr(ord("A") + last) + name
        if not position:
            return name
        position -= 1


def _position(letter: str) -> int:
    """The position of the recording that ``_letter`` gives this letter."""
    position = 0
    for character in letter:
        position = position * 26 + ord(character) - ord("A") + 1
    return position - 1


class _Letters:
    """The names the language model sees for the recordings and cameras, and the mapping back.

    The model never sees when a recording was made or what it is called: the
    recordings are "recording A", "recording B" in the order they were made. A
    camera name from Settings was typed by the user, so a named camera becomes
    "camera 1", "camera 2". One of the software's sentences can contain a
    recording's folder name, which the user chose and which usually includes its
    date: the note about a camera relation borrowed from another recording of the
    visit names that recording. Such names, and the patient's, are removed; the
    name of a recording in the selection is replaced by its letter.
    """

    def __init__(self, labels: list[str], results: list[dict] | tuple = ()) -> None:
        self.labels = {_letter(i): label for i, label in enumerate(labels)}
        instead: dict[str, str] = {}
        for result in results:
            for found in ((result.get("calibration") or {}).get("reports") or {}).values():
                if isinstance(found, dict) and found.get("borrowed_from"):
                    instead[found["borrowed_from"]] = "another recording"
        # Only if these are the recordings the letters refer to (``labels`` may be passed without them).
        for i, result in enumerate(results if len(results) == len(labels) else ()):
            instead.update({name: f"recording {_letter(i)}" for name in (result["recording"].get("name"), result["recording"].get("id")) if name})
        instead.update({result["recording"]["patient"]: "the patient" for result in results if result["recording"].get("patient")})
        # Longest first: one name may be the beginning of another (a recording's id begins with its name).
        self.private = sorted(((name, word) for name, word in instead.items() if isinstance(name, str) and len(name) > 1),
                              key=lambda named: -len(named[0]))
        named = sorted({camera["name"] for result in results
                        for camera in (*(result.get("cameras") or []), *(result["recording"].get("left_out") or [])) if camera.get("name")})
        self.cameras = {str(number): name for number, name in enumerate(named, start=1)}

    def lettered(self, text: str) -> str:
        # Longest name first: one name may be the beginning of another.
        for letter, label in sorted(self.labels.items(), key=lambda item: -len(item[1])):
            text = text.replace(_capital(label), f"Recording {letter}").replace(label, f"recording {letter}")
        for number, name in sorted(self.cameras.items(), key=lambda item: -len(item[1])):
            text = re.sub(rf"\b([Cc]amera) {re.escape(name)}(?!\w)", rf"\1 {number}", text)
        return self.unnamed(text)

    def unnamed(self, text: str) -> str:
        """The text with the patient's and the recordings' names removed."""
        for name, instead in self.private:
            # A name in parentheses only identifies the recording, so the parentheses are removed with it.
            text = re.sub(rf" \({re.escape(name)}\)", "", text, flags=re.I)
            text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", instead, text, flags=re.I)
        return text

    def named(self, text: str) -> str:
        def name(match: re.Match) -> str:
            # Capitalized at the start of a sentence and nowhere else, however the model wrote it.
            before = text[:match.start()].rstrip()
            label = self.labels[match["letter"]]
            return _capital(label) if not before or before.endswith(".") else label
        text = _LETTER.sub(name, text)
        for number, camera in self.cameras.items():
            text = re.sub(rf"\b([Cc]amera) {number}(?![\w.])", lambda match: f"{match[1]} {camera}", text)
        return text

    def fact(self, sentence: Sentence) -> "Fact":
        change = sentence.change and (_letter(sentence.change[0]), _letter(sentence.change[1]), sentence.change[2])
        # A question may call the score of a test "the score", and so may an answer.
        names = (*sentence.subjects, *(("score",) if "score" in sentence.keys else ())) if sentence.gives else ()
        return Fact(self.lettered(sentence.text), frozenset(_letter(i) for i in sentence.about), names, change, sentence)


def _reword(sentences: list[Sentence], labels: list[str], settings: Settings) -> _Wording:
    """A paragraph of these sentences, using the language model's rewording wherever it passes the check."""
    names = _Letters(labels)
    lines = {line[0].id: line for line in _lines(sentences)}
    drafts = {key: " ".join(names.lettered(s.text) for s in line) for key, line in lines.items()}
    try:
        returned = _ask(drafts, settings)
    except _NotWorded as problem:
        return _Wording("", problem.status, str(problem))

    accepted: dict[str, str] = {}  # id of the first sentence of a line -> the rewording of the line
    absorbed: set[str] = set()  # ids of the other sentences of those lines
    faults = []
    for key, line in lines.items():
        sentence = _tidy(returned[key])
        fault = check(sentence, line, drafts[key])
        if fault:
            faults.append(fault)
        else:
            accepted[key] = names.named(sentence)
            absorbed.update(s.id for s in line[1:])

    # In the order of the draft. A line whose rewording failed is kept as written.
    text = " ".join(accepted.get(s.id, s.text) for s in sentences if s.id not in absorbed)
    detail = "Every sentence of the language model passed the check." if not faults else (
        f"Replaced by the software's own wording: {len(faults)} of the language model's {len(lines)} sentences ("
        + "; ".join(dict.fromkeys(faults)) + ").")
    return _Wording(text, "checked", detail, kept=len(accepted), faults=tuple(faults))


# ---------------------------------------------------------------------------
# Text the language model writes itself: the check on it
# ---------------------------------------------------------------------------
#
# The interpretive end of a report and an answer in the chat are not rewordings of
# one line each: the model writes them from many of the software's sentences at once.
# Comparing words cannot show that such a text is correct. Code can only check that
# it stays within what the model was given:
#   - every number is one the software wrote about the recording the text names with
#     it, and comes beside the name of what it measures;
#   - two recordings are compared only where the software states that change, in the
#     same direction;
#   - no wording of diagnosis, treatment, prognosis, reference values, cause, the
#     patient's history or judgment appears unless the software's sentences contain it.
# A text that fails is requested once more, with the fault, and then replaced by the
# software's own wording.


@dataclass(frozen=True)
class Fact:
    """One of the software's sentences in the form sent to the language model."""

    text: str  # with the recordings called by their letters
    letters: frozenset[str]  # the recordings it is about
    names: tuple[str, ...] = ()  # the names of what its value measures; empty unless it states a value
    change: tuple[str, str, str] | None = None  # as Sentence.change, by letter
    source: Sentence | None = None


# Wording the model may not introduce, by category. Each list holds word beginnings
# and phrases. One that occurs in the software's own sentences (a reason may say
# "because the peg was hidden") is allowed in a text written from those sentences.
GUARD = {
    "a diagnosis": r"diagnos\w*|patholog\w*|disease\w*|disorder\w*|lesion\w*|stroke|palsy|neuro\w+|spastic\w*|dyston\w*|hemipar\w*|hemipleg\w*"
                   r"|dipleg\w*|contractur\w*|tremor\w*|atax\w*|dyskines\w*|a?praxi\w*|dyspraxi\w*|syndrome\w*|impair\w*|deficit\w*|weakness\w*"
                   r"|abnormal\w*|dysfunction\w*|underlying|condition|disabilit\w*|clums\w*|coordination|motor control|muscle tone|tone",
    "treatment": r"exercis\w*|therap\w*|physio\w*|rehabilitat\w*|treat\w*|intervention\w*|strengthen\w*|stretch\w*|splint\w*|orthos\w*|orthot\w*"
                 r"|brac(?:e|es|ing)|surger\w*|surgical\w*|inject\w*|botulinum|botox|medicat\w*|prescri\w*|referr\w*|refer (?:to|for)"
                 r"|training|practi[cs]e \w+ing|home program\w*|recommend\w*|advis\w*|should|needs? to|ought",
    "a prognosis": r"prognos\w*|outlook|recover\w*|long[- ]term|in the future|over the next|will (?:improve|worsen|recover|get|be able|continue|progress|need)"
                   r"|expect\w*|likely|unlikely|probabl\w*|potential\w*|progress(?:ing|ed|es)?",
    "reference values": r"percentile\w*|normative|norms?|age[- ]matched|age[- ]appropriate|for (?:his|her|their|a child's|the child's|this) age"
                        r"|reference (?:range|interval|values?)|healthy|peers?|normal\w*|typical\w*|average (?:child|adult|person)|population"
                        r"|standard deviations?|developmental\w*|delay\w*|within (?:normal )?limits",
    "a cause": r"caus\w+|due to|because|results? from|resulted from|owing to|attributable|as a result|secondary to|driven by|stems? from"
               r"|reflects?|explains?|which is why|leads? to|leading to|suggest\w*|indicat\w*|impl(?:y|ies|ied)|consistent with|points? to",
    "the patient's history": r"reports?|reported|complain\w*|history|pain\w*|symptom\w*|fatigu\w*|tired\w*|anxious|nervous|motivat\w*|cooperat\w*"
                             r"|effort|attention|distract\w*|tried|parents?|mother|father|famil\w+|school|injur\w*|since the",
    "a judgment": r"better|worse|worsen\w*|improv\w*|good|bad|poor\w*|well|excellent|great|concern\w*|worr\w*|successful\w*|struggl\w*|difficult\w*"
                  r"|severe\w*|mild\w*|moderate\w*|significan\w*|statistical\w*|correlat\w*|adequate\w*|satisfactor\w*|impressive|slow\b|quick\b|fast\b"
                  r"|quickly|slowly|rapid\w*|easily|effortless\w*|efficien\w*|(?:short|long|brief) (?:time|while)",
}
_GUARD = {kind: re.compile(rf"\b(?:{words})\b") for kind, words in GUARD.items()}

# Words that compare one value with another. A text may use them only the way one of
# the software's sentences does when it states the change between the same two recordings.
_COMPARING = re.compile(r"\b(?:faster|slower|quicker|fewer|higher|lower|longer|shorter|greater|larger|smaller|bigger|increas\w*|decreas\w*"
                        r"|declin\w*|rose|risen|fell|fallen|dropped|gain\w*|reduc\w*|than|versus|vs|more (?=blocks?|pegs?)"
                        r"|chang\w*|unchanged|differ\w*|same|similar\w*|identical|equal\w*|stable|consistent\w*|between recordings)\b")
# The comparison words that name no direction. One may be used about recordings if one of the software's sentences uses it about them.
_NO_DIRECTION = re.compile(r"chang\w*|unchanged|differ\w*|same|similar\w*|identical|equal\w*|stable|consistent\w*|between recordings")
# Words that single out one value among many. A text may use one only if one of the software's sentences about the same recording does.
_EXTREME = re.compile(r"\b(?:fastest|slowest|quickest|longest|shortest|highest|lowest|largest|smallest|greatest|biggest|most|least|best|worst)\b")
# A number, its unit, and the status in parentheses after it: "24.05 s (estimated", "16.3% (unreliable; n = 4".
_TO_STATUS = r"(?: ?[^\s()\d]+){0,2} \((estimated|unreliable)\b"
# The same in the model's text, which may put more words in between: "98.9% of the time (estimated)".
_ON_TO_STATUS = r"(?: ?[^\s()\d]+){0,5} \((estimated|unreliable)\b"
# The ways a text may write each unit. A number the software gives in one unit may not appear with another:
# "24 minutes" for "24 s" has the right number and a different meaning.
UNIT_WORDS = {"s": "s sec secs second seconds", "ms": "ms msec millisecond milliseconds", "min": "min mins minute minutes", "h": "h hr hrs hour hours",
              "m": "m meter meters metre metres", "cm": "cm centimeter centimeters centimetre centimetres",
              "mm": "mm millimeter millimeters millimetre millimetres", "m/s": "m/s", "cm/s": "cm/s", "mm/s": "mm/s", "%": "% percent percentage",
              "deg": "deg degree degrees", "block": "block blocks", "peg": "peg pegs", "pegs/s": "pegs/s", "hz": "hz"}
_UNIT_OF = {word: unit for unit, words in UNIT_WORDS.items() for word in words.split()}
_UNIT_AFTER = re.compile(r" ?(%|[a-z]+(?:/[a-z]+)?)")
_RANGE_ON = re.compile(r" to -?\d+(?:\.\d+)?")
# Words that change the meaning of a number when placed before it. A text may put one there only if one of the
# software's sentences does, before the same number ("at about 3.50 s").
_QUALIFIED = re.compile(r"\b(more than|less than|fewer than|greater than|at least|at most|up to|over|under|above|below|almost|nearly|about|around"
                        r"|approximately|roughly|some|only|just|barely|half(?: of)?|twice|double|triple|not|never) (-?\d+(?:\.\d+)?)")
# A rate made from a value ("30 s per peg"): allowed only as the software writes it.
_RATE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?(?: [a-z/]+)? (?:per|for each|for every) [a-z]+")
# Numbers and shares written as words that ``_plain`` does not turn into digits, which the number checks would otherwise miss.
_IN_WORDS = re.compile(r"\b(?:thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|dozen|half|halved|twice|doubl\w*|tripl\w*|quarter)\b")
# Negations. A text may negate only what one of the software's sentences negates, in the same two words ("not found").
_DENYING = re.compile(r"\b(not|never|no|without|neither|nor) ([a-z]+)")
# The one negation a text may make on its own: that the software's sentences do not say something ("the software does not state ...").
_ABOUT_THE_FACTS = frozenset(map(_stem, "state say give hold list mention report include contain tell".split()))
# How a test ended, and whether it did: allowed only if the software says it about that recording.
_ENDED = re.compile(r"\b(?:completed|finished|stopped early|still under way|incomplete|unfinished|aborted|abandoned|gave up|failed|interrupted)\b")
_HAND = re.compile(r"\b(left|right)\b(?! (?:after|before|away|at|now|then))")
# What may come between the name of a measure and its value in a text.
_NAME_TO_VALUE = r"(?: in recording [a-z]+)?,?(?: (?:was|were|is|are|of|at|took|came to|totaled|totalled))?:? "
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(]?[A-Z])")
_TYPOGRAPHIC = str.maketrans({"\N{RIGHT SINGLE QUOTATION MARK}": "'", "\N{LEFT SINGLE QUOTATION MARK}": "'", "\N{LEFT DOUBLE QUOTATION MARK}": '"',
                              "\N{RIGHT DOUBLE QUOTATION MARK}": '"', "\N{EN DASH}": "-", "\N{EM DASH}": "-", "\N{HORIZONTAL ELLIPSIS}": "..."})


def tidied(text: str) -> str:
    """The language model's text in the form that is checked and shown: ``_tidy``, plus plain quotation marks and hyphens."""
    return _tidy(text.translate(_TYPOGRAPHIC))


def _in_sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE_END.split(text.strip()) if part]


def _compared_as_given(said: str, here: list[str], about: set[str], facts: list[Fact], context: str) -> str | None:
    """Why a sentence's comparison is not allowed; None if it matches one of the software's sentences or compares nothing.

    ``here`` are the recordings the sentence names, in order, and ``about`` those it
    is taken to be about (its own, or those of the previous sentence). ``context``
    is everything else the model was sent, in plain form: a definition may contain
    a comparison word, and an explanation of the measure may then use it.
    """
    words = [word.strip() for word in _COMPARING.findall(said)]
    if not words:
        return None
    near = " ".join(_plain(fact.text) for fact in facts if not fact.letters or fact.letters & about) + " " + context
    # "No change" and "a change of" are the software's phrases; "changed" matches neither.
    words = [word for word in words if not (_NO_DIRECTION.fullmatch(word) and re.search(rf"\b{re.escape(word)}\b", near))]
    if not words:
        return None
    directions = {word for word in words if word not in ("than", "versus", "vs")}
    for fact in facts:
        if not (fact.change and fact.change[2] and directions <= {fact.change[2]}):
            continue
        first, later, _ = fact.change
        if not here:
            if later in about and about <= {first, later}:
                return None
        elif set(here) <= {first, later} and later in here:
            if first not in here:
                return None
            if "than" in words:
                # "B was 6 s faster than A": the later recording before the word, the first one after "than".
                if said.index(f"recording {later.lower()}") < said.index(next(iter(directions), "than")) and \
                        said.rindex(f"recording {first.lower()}") > said.index(" than "):
                    return None
            elif said.index(f"recording {first.lower()}") < said.index(f"recording {later.lower()}"):
                return None  # "from A to B, 6 s faster"
    # One of the software's reasons may contain such a word itself ("the larger was taken as the patient's").
    quoted = " ".join(_plain(fact.text) for fact in facts if not fact.change and (not fact.letters or fact.letters & about)) + " " + context
    if "than" not in words and all(re.search(rf"\b{re.escape(word)}\b", quoted) for word in directions):
        return None
    return f'it compared ("{words[0]}") where no sentence of the software states that change between those recordings'


def _unit_after(text: str, end: int) -> str | None:
    """The unit of the number ending at ``end`` in a plain text, as a key of UNIT_WORDS; None if no unit follows it.

    The first number of a range takes the unit of the second ("35 to 63 degrees")."""
    on = _RANGE_ON.match(text, end)
    if on:
        return _unit_after(text, on.end())
    found = _UNIT_AFTER.match(text, end)
    return _UNIT_OF.get(found[1]) if found else None


def _denials(text: str) -> dict[tuple[str, str], str]:
    """The negations in a plain text: each negating word paired with the stem of the next word, mapped to the two words as written."""
    return {(word, _stem(after)): f"{word} {after}" for word, after in _DENYING.findall(text.replace("cannot", "can not").replace("n't", " not"))}


def _said_otherwise(said: str, given: str) -> str | None:
    """Why the wording around a sentence's numbers is not allowed; None if the software's sentences about the same
    recordings say the same. ``given`` is those sentences plus everything else the model was sent; both arguments
    are in plain form.

    A sentence can contain only the software's numbers and still state something else: another hand, another test, a
    test that was "not completed", a value "under" or "almost" what was measured, or a number in words.
    """
    for match in _QUALIFIED.finditer(said):
        if match.group() not in given:
            return f'it put "{match[1]}" before {match[2]}, which the software does not'
    for match in _RATE.finditer(said):
        if match.group() not in given:
            return f'it made a rate of a value ("{match.group()}") that the software does not give as one'
    for word in _IN_WORDS.findall(said):
        if not re.search(rf"\b{word}\b", given):
            return f'it wrote a number or a share in words ("{word}"), which cannot be checked'
    denied = _denials(given.replace(UNAVAILABLE, "not available"))
    for written in (written for pair, written in _denials(said).items() if pair not in denied and pair[1] not in _ABOUT_THE_FACTS):
        return f'it said "{written}", which the software does not say of that recording'
    for match in _HAND.finditer(said):
        if not re.search(rf"\b{match[1]}\b", given):
            return f"it named the {match[1]} hand, which the software does not for that recording"
    for code, pattern in TEST_WORDS.items():
        if pattern.search(said) and not pattern.search(given):
            return f"it named the {NAMES.get(code, code)}, which the software does not for that recording"
    for phrase in _ENDED.findall(said):
        if not re.search(rf"\b{phrase}\b", given):
            return f'it said "{phrase}", which the software does not say of that recording'
    return None


def fault(text: str, facts: list[Fact], context: str = "") -> str | None:
    """Why a text the language model wrote from these facts may not be shown; None if it may.

    ``text`` has been through ``tidied`` and calls the recordings by their letters.
    ``context`` is anything else the model was sent (the definitions of the
    measures); the text may use its numbers and wording.
    """
    if re.search(r"[^\x00-\x7f]", text):
        return "it used characters that are not plain English"
    known = {letter for fact in facts for letter in fact.letters}
    if {match["letter"] for match in _LETTER.finditer(text)} - known:
        return "it named a recording that it was not given"
    whole, given = _plain(text), _plain(" ".join(fact.text for fact in facts) + " " + context)
    judging = sorted(set(BANNED.findall(whole)) - set(BANNED.findall(given)))
    if judging:
        return f'it used "{judging[0]}"'
    for kind, pattern in _GUARD.items():
        brought = sorted(set(pattern.findall(whole)) - set(pattern.findall(given)))
        if brought:
            return f'it used "{brought[0]}", which is wording of {kind}'

    numbers = [set(map(float, _NUMBER.findall(_plain(fact.text)))) for fact in facts]
    other_numbers = set(map(float, _NUMBER.findall(_plain(context))))
    about = known
    named_one = len(known) < 2  # whether the text has said which recording it is about (always true with only one)
    for sentence in _in_sentences(text):
        said = _plain(sentence)
        here = [match["letter"] for match in _LETTER.finditer(sentence)]
        about = set(here) or about
        named_one = named_one or bool(here)
        near = [(fact, held) for fact, held in zip(facts, numbers) if not fact.letters or fact.letters & about]
        stems = _stems(sentence)
        otherwise = _said_otherwise(said, " ".join(_plain(fact.text) for fact, _ in near) + " " + _plain(context))
        if otherwise:
            return otherwise
        # Each number with the numbers it may represent: "20% faster" is the software's "(-20%)".
        given_here = [(match, {float(match.group()), -float(match.group())} if said[match.end():match.end() + 1] == "%" else {float(match.group())})
                      for match in _NUMBER.finditer(said)]
        # Running counts for this sentence: how many of its values the software calls estimated (and unreliable), how
        # often the sentence puts that word after a number, and the first number it wrongly puts the word after.
        owed: dict[str, int] = {}
        put: dict[str, int] = {}
        unowed: dict[str, str] = {}
        if len(set(here)) > 1 and given_here:
            # Values of two recordings in one sentence can be swapped without the check noticing. The only such
            # sentence allowed is the software's own sentence about both, with its values in its wording.
            copied = [held for fact, held in near if len(fact.letters) > 1 and _stated(fact) in said]
            if not all(any(held & wanted for held in copied) for _, wanted in given_here):
                return "it gave values of more than one recording in one sentence without copying the software's sentence about both"
        # Numbers that are values of recordings other than the ones the sentence is about. One of the software's
        # sentences about two recordings contains the values of both; only the named recording's own values count here.
        of_others = set().union(*(held for fact, held in zip(facts, numbers) if fact.letters and not fact.letters & about))
        for match, wanted in given_here:
            holding = [fact for fact, held in near if held & wanted and (fact.letters <= about or not wanted & of_others)]
            if not holding:
                if wanted & other_numbers:
                    continue
                elsewhere = any(held & wanted for held in numbers)
                return (f"it gave {match.group()} for a recording the software did not give it for" if elsewhere
                        else f"the number {match.group()} is not one the software wrote")
            if not any(not fact.names or any(_stems(name) <= stems for name in fact.names) for fact in holding):
                return f"it gave {match.group()} without the name of what it is the value of"
            # With several recordings, a value must come with its recording: "the time to complete was 30 s" alone
            # could be any of them. One of the software's sentences that names none (it is about all of them) may be
            # copied unchanged.
            if not named_one and all(fact.letters and (fact.names or _stated(fact) not in said) for fact in holding):
                return f"it gave {match.group()} without naming the recording it belongs to"
            # If the text gives the number a unit, it must be the unit the software uses.
            unit = _unit_after(said, match.end())
            written = {_unit_after(plain, found.end()) for plain in (_plain(fact.text) for fact in holding)
                       for found in _NUMBER.finditer(plain) if float(found.group()) in wanted} - {None}
            if unit and written and unit not in written:
                return f"it gave {match.group()} in another unit than the software does"
            # A value the software calls estimated or unreliable may not be presented as measured. The status
            # word must appear once for every such value in the sentence, so one "(estimated)" cannot cover two
            # values.
            so_called = [(fact, status[1]) for fact in holding
                         if (status := re.search(r"(?<![\w.])" + re.escape(match.group()) + _TO_STATUS, _plain(fact.text)))]
            # Exception: the number is copied from a place where the software uses it for something else, without
            # the word: "2 of the 48 carries" beside a score of "48 blocks (estimated)".
            # The exception does not apply if that place is a sentence stating a value of its own (another measure
            # may have the same number, measured), or if the text puts the value straight after its name.
            after = " ".join(said[match.start():].split()[:3])
            if any(after in text and not re.search(re.escape(after.split()[0]) + _TO_STATUS, text[text.index(after):text.index(after) + len(after) + 40])
                   for text in (_plain(fact.text) for fact, _ in near if not fact.names)):
                so_called = [(fact, status) for fact, status in so_called
                             if any(re.search(r"(?<![\w-])" + re.escape(_plain(name)) + _NAME_TO_VALUE + re.escape(match.group()) + r"(?![\w.])", said)
                                    for name in fact.names)]
            for status in sorted({status for fact, status in so_called if fact.names}):
                owed[status] = owed.get(status, 0) + 1
                if len(re.findall(rf"\b{status}\b", said)) < owed[status]:
                    return f'it gave {match.group()} without the word "{status}" that the software puts after it'
            # Nor is a value called so that the software does not call so. The word may follow another number than
            # the one it belongs to ("48 blocks in 62.2 s (estimated)"), so it is held against the sentence's count.
            added = re.match(_ON_TO_STATUS, said[match.end():])
            if added:
                put[added[1]] = put.get(added[1], 0) + 1
                if added[1] not in {status for _, status in so_called}:
                    unowed.setdefault(added[1], match.group())
        for status, number in unowed.items():
            if put[status] > owed.get(status, 0):
                return f'it called {number} "{status}", which the software does not'
        misnamed = _value_of_another(said, near)
        if misnamed:
            return misnamed
        compared = _compared_as_given(said, here, about, [fact for fact, _ in near], _plain(context))
        if compared:
            return compared
        for word in _EXTREME.findall(said):
            # "The longest" may be said only of numbers that one of the software's sentences calls the longest.
            so_called = [held for fact, held in near if re.search(rf"\b{word}\b", _plain(fact.text))]
            if not (so_called or re.search(rf"\b{word}\b", _plain(context))) or not all(any(held & wanted for held in so_called) for _, wanted in given_here):
                return f'it singled out a value ("{word}") that no sentence of the software singles out'
    return None


def _stated(fact: Fact) -> str:
    """What one of the software's sentences states, in plain form and without the heading before its colon. A text
    must contain these words to count as a copy of it."""
    return _plain(fact.text).split(": ", 1)[-1].rstrip(".")


def _value_of_another(said: str, near: list[tuple[Fact, set[float]]]) -> str | None:
    """Why a number placed straight after a name is not allowed; None if every such number is a value of what is named.

    A model given "The test was completed (9 placed, 9 taken out)" and "Time to
    complete: 24.05 s" has answered "the score was 9 placed, 9 taken out": right
    numbers, wrong value. The number that follows a name ("the score was 9") must
    be one the software reports as a value under that name.
    """
    values: dict[str, set[float]] = {}
    for fact, _ in near:
        # In a sentence about one recording, the value is the first number stated ("0.52 s (median, n = 30; ...)").
        # A sentence about two states a value for each and the change between them.
        stated = list(map(float, _NUMBER.findall(_stated(fact))))
        for name in fact.names:
            values.setdefault(_plain(name), set()).update(stated if len(fact.letters) > 1 else stated[:1])
    between = _NAME_TO_VALUE + r"(-?\d+(?:\.\d+)?)"
    found = [(match, name) for name in values for match in re.finditer(r"(?<![\w-])" + re.escape(name) + between, said)]
    for match, name in found:
        # "peak speed" inside "time to peak speed" is not the name that was used.
        if any(other.start() <= match.start() and other.end() >= match.end() and other is not match and len(longer) > len(name)
               for other, longer in found):
            continue
        number = float(match[1])
        if not values[name] & {number, -number}:
            return f'it gave {match[1]} as "{name}", which is not a value the software gives under that name'
    return None


# "The score": a text may use this for a test's score, whatever the score's name.
_SCORE = frozenset({_stem("score")})


def pointers(said: str, note: _Note, facts: list[Fact]) -> list[dict]:
    """What a sentence from the language model refers to, so the app can link to it: for each recording it names, the
    score or measure it names, if any, and the moment it mentions, if one of the software's sentences points at that moment.

    ``said`` is one sentence with the recordings called by their letters.
    """
    stems, refs = _stems(said), []
    for i in sorted({_position(match["letter"]) for match in _LETTER.finditer(said)}):
        if i >= len(note.results):
            continue
        ref = {"recording": note.results[i]["recording"]["id"]}
        moments = [fact.source.t for fact in facts if fact.source and fact.source.about == (i,) and fact.source.t is not None]
        # Among the names the sentence contains in full, the one with the most words: "time per peg placed" beats "pegs placed".
        named = sorted((name for name in note.keys[i] if _stems(name) and _stems(name) <= stems), key=lambda name: -len(_stems(name)))
        key = note.keys[i][named[0]] if named else next((key for key in note.keys[i].values() if key == "score" and _SCORE <= stems), None)
        moment = next((t for t in moments if _moment(t) in said), note.trial_start(i) if key == "score" else None)
        if moment is not None:
            ref["t"] = moment
        if key:
            ref["measure"] = key
        refs.append(ref)
    return refs


def named_measures(text: str, note: _Note) -> list[str]:
    """The keys of the scores and measures that a text names in full, in the note's order; "score" names each test's score."""
    stems = _stems(text)
    held = {name: _stems(name) for named in note.keys.values() for name in named if _stems(name) <= stems}
    # "Pegs placed" is not named by a text that says "time per peg placed".
    whole = {name for name, own in held.items() if not any(own < other for other in held.values())}
    keys = [key for named in note.keys.values() for name, key in named.items() if name in whole or (key == "score" and _SCORE <= stems)]
    return list(dict.fromkeys(keys))


# ---------------------------------------------------------------------------
# The report: the findings in a format, and its interpretive end
# ---------------------------------------------------------------------------

# The sections of each format, in order: key, title, content, and whether its sentences form a list.
FORMATS = {
    "soap": (("s", "Subjective", "typed", False), ("o", "Objective", "findings", False), ("rom", ROM, "rom", True),
             ("a", "Assessment", "assessment", False), ("p", "Plan", "plan", True)),
    "dap": (("d", "Data", "findings+typed", False), ("rom", ROM, "rom", True), ("a", "Assessment", "assessment", False),
            ("p", "Plan", "plan", True)),
    "narrative": (("findings", "Findings", "findings+typed", False), ("rom", ROM, "rom", True),
                  ("interpretation", "Interpretation", "assessment+plan", False)),
    "bullets": (("findings", "Findings", "findings+typed", True), ("rom", ROM, "rom", True), ("assessment", "Assessment", "assessment", True),
                ("next_steps", "Next steps", "plan", True)),
}

# Character limit on what the language model is sent to write the end of a report:
# the findings of about eight recordings. With the instructions and the reply this
# stays well inside the context (NUM_CTX).
MAX_FINDINGS_CHARS = 7000
# Longest reply, in tokens: an assessment of three sentences and three plan items took under 200.
TAIL_NUM_PREDICT = 400
# How each plan item has to begin. The plan is about the recordings: what to look at in them and what to record next time.
PLAN_STARTS = ("look at", "check", "watch", "review", "replay", "compare", "record", "repeat", "confirm")

TAIL_INSTRUCTIONS = (
    "You write the last part of a clinician's note about recordings of tabletop hand dexterity tests of one patient.\n"
    "The FINDINGS were written by the measuring software and are correct. A DRAFT of the last part follows them.\n"
    "Write an assessment of two or three plain sentences that sums up the FINDINGS: which test each recording shows and with "
    "which hand, its score, and any change between recordings that the FINDINGS state.\n"
    "Write a plan of one to three short items, taken from the DRAFT. Each item begins with Look at, Check or Record, and says "
    "what to look at in the recordings or what to record at the next visit.\n"
    "\n"
    "Rules:\n"
    "1. Copy every number exactly as written, with its unit and the word in parentheses after it (estimated, unreliable). Never "
    "calculate or round. Name the recording (recording A) each value belongs to, give the values of different recordings in "
    "separate sentences, and use the names of tests and of what was measured exactly as written.\n"
    "2. State a change between two recordings only by copying what the FINDINGS or the DRAFT say of it, word for word.\n"
    "3. No diagnosis, no cause, no prognosis, no advice on treatment or therapy, nothing about what is normal, typical or "
    "expected, no judgment of good or bad, and nothing about the patient that is not in the FINDINGS.\n"
    'Reply with a JSON object: {"assessment": "...", "plan": ["...", "..."]}'
)
TAIL_FORM = {"type": "object", "properties": {"assessment": {"type": "string"}, "plan": {"type": "array", "items": {"type": "string"}}},
             "required": ["assessment", "plan"]}
# What the software can and cannot vouch for in model text that passed the check.
CHECKED_FOR = ("Checked by the software: every number is one the findings give for the recording named with it, a change between "
               "recordings is stated only as the findings state it, and no wording of diagnosis, cause, prognosis, treatment, reference "
               "values or judgment was added. A sentence that nothing in the findings supports is taken out. The check compares words "
               "and numbers; it cannot tell whether a sentence built from the right ones says something else, so read it against the "
               "findings.")


def _findings(note: _Note) -> list[Sentence]:
    """The findings of a report, in paragraph order: each recording's summary sentences and headline measures, then
    the changes between recordings."""
    return _by_recording([s for s in note.sentences if s.core])


def _own_tail(note: _Note) -> tuple[list[Sentence], list[Sentence]]:
    """The assessment and the plan as the software writes them.

    For each test and hand, the assessment states the latest score with its status
    and how it changed from the first comparable one. The plan says what to look at
    in each recording (the timed trial of a score that is estimated or unreliable,
    the events the detector was less sure of, what the quality checks asked the
    clinician to check) and which test would have to be recorded again before a
    change can be reported. Neither says what a result means.
    """
    assessment: list[Sentence] = []
    plan: list[Sentence] = []
    alone: list[tuple[str, list[int]]] = []  # each test and hand with no change to report, and its recordings

    def say(part: list[Sentence], text: str, about: list[int], **more) -> None:
        part.append(Sentence(f"{'a' if part is assessment else 'p'}{len(part) + 1}", "", text, tuple(about), **more))

    for group, members in note.groups:
        score = next(row for row in group["rows"] if row["key"] == "score")
        heading = NAMES.get(group["task"], group["task"]) + (f", {group['hand']} hand" if group["hand"] else "")
        name = _inline(score["label"])
        taking_part = [place for place, member in enumerate(group["recordings"]) if not member["excluded"]]
        compared = [place for place in taking_part if score["change"][place]]
        if compared:
            last, base = compared[-1], score["base"]
            say(assessment, f"{heading}: {name} was {_shown(score['values'][base])} in {note.labels[members[base]]} and "
                            f"{_shown(score['values'][last])} in {note.labels[members[last]]}, {_direction(score['change'][last], score['unit'])}.",
                [members[base], members[last]], subjects=(score["label"],), keys=("score",), gives=True,
                change=(members[base], members[last], _direction_word(score["change"][last], score["unit"])))
        for place in taking_part if not compared else ():
            i, value = members[place], score["values"][place]
            shown = _shown(value) if value else UNAVAILABLE
            say(assessment, f"{heading}: {name} in {note.labels[i]} was {shown}." if shown != UNAVAILABLE
                else f"{heading}: {name} in {note.labels[i]} is unavailable.", [i], subjects=(score["label"],), keys=("score",),
                gives=True, t=note.trial_start(i))
        if not compared and taking_part:
            alone.append((NAMES.get(group["task"], group["task"]) + (f" with the {group['hand']} hand" if group["hand"] else ""),
                          [members[place] for place in taking_part]))
    if alone:
        tests = [f"the {test}" for test, _ in alone]
        listed = tests[0] if len(tests) == 1 else ", ".join(tests[:-1]) + " and " + tests[-1]
        it = "it" if len(tests) == 1 else "any of them"
        holds = f"one recording of {'it' if len(tests) == 1 else 'each'}" if all(len(where) == 1 for _, where in alone) else \
            f"no two recordings of {it} with scores that can be compared"
        say(plan, f"Record {listed} again at a later visit: the selection holds {holds}.", sorted(i for _, where in alone for i in where))
    unread = [i for i, result in enumerate(note.results) if not _task(result)]
    for i in unread:
        say(assessment, f"No test was recognized in {note.labels[i]}.", [i])

    for i, result in enumerate(note.results):
        task, label = _task(result), note.labels[i]
        trial = task.get("trial") or {}
        scored = note.scored.get(i) or []
        if scored and scored[0][1]["status"] in (ESTIMATED, UNRELIABLE) and trial.get("start") is not None and trial.get("end") is not None:
            say(plan, f"Look at the timed trial in {label}, from {_moment(trial['start'])} to {_moment(trial['end'])}: "
                      f"the score, {_inline(scored[0][0])}, is {scored[0][1]['status']}.", [i], keys=("score",), t=trial["start"])
        unsure = [event for event in task.get("events") or [] if (event.get("evidence") or {}).get("counted", True)
                  and (event.get("confidence") == "inferred" or event.get("flags"))]
        if unsure:
            first = min(event["time"] for event in unsure)
            which = "event in {} that was not seen happening or carries a remark, at" if len(unsure) == 1 else \
                f"{len(unsure)} counted events in {{}} that were not seen happening or carry a remark, the first at"
            say(plan, f"Look at the {which.format(label)} {_moment(first)}.", [i], t=first)
        for item in (result.get("quality") or {}).get("items", []):
            if item.get("asks") and item["status"] != MEASURED and compare.as_fact(item):
                say(plan, f"Check in {label}: {compare.as_fact(item)}", [i], t=_moment_in(item["text"]))
    if not plan:
        say(plan, "Nothing in these recordings was marked by the software for another look.", list(range(len(note.results))))
    return assessment, plan


@dataclass(frozen=True)
class _Tail:
    """The interpretive end of a report: its sentences as the report shows them, who wrote them, and what the check found."""

    assessment: list[dict]
    plan: list[dict]
    source: str  # "software" or "model"
    # "passed": the model's text is used as written. "removed": it is used without the sentences that nothing in the
    # findings supports. "flags": it was replaced by the software's wording. "skipped": the model was not asked.
    status: str
    items: list[str]
    removed: int = 0  # how many sentences of the model were taken out
    plan_source: str = ""  # who wrote the plan, if not the author of the assessment


def _referred(sentence: Sentence, note: _Note, under: bool = False) -> dict:
    """One of the software's sentences as a report shows it: its text, what it refers to, and its detail.

    With ``under`` the sentence comes under a line that already names its recording
    and is shown in its short form (``_Note.in_report``); the ``detail`` is what
    that form leaves out. The line that names the recording has the role "lead".
    """
    keys = sentence.keys or (None,)
    refs = [{"recording": note.results[i]["recording"]["id"], **({"t": sentence.t} if sentence.t is not None and len(sentence.about) == 1 else {}),
             **({"measure": key} if key else {})} for i in sentence.about for key in keys]
    if not under:
        return {"text": sentence.text, "refs": refs, "detail": ""}
    return {"text": note.in_report(sentence), "refs": refs, "detail": sentence.detail, **({"role": "lead"} if sentence.lead else {})}


def _tail(note: _Note, settings: Settings, ask: bool) -> _Tail:
    """The end of a report: written by the language model if ``ask`` is set and its text passes the check, otherwise by the software."""
    assessment, plan = _own_tail(note)
    # With one recording, the findings have already named it, so the end does not name it again.
    one = len(note.results) == 1
    own = ([_referred(s, note, under=one) for s in assessment], [_referred(s, note, under=one) for s in plan])
    if not ask:
        return _Tail(*own, "software", "skipped", ["The assessment and the plan are the software's own wording; the language model was not asked."])
    names = _Letters(note.labels, note.results)
    facts = [names.fact(s) for s in (*_findings(note), *assessment, *plan) if not s.typed]
    request = ("FINDINGS\n" + "\n".join(f"- {fact.text}" for fact in facts[:len(facts) - len(assessment) - len(plan)])
               + "\n\nDRAFT\nAssessment: " + " ".join(names.lettered(s.text) for s in assessment)
               + "\nPlan:\n" + "\n".join(f"- {names.lettered(s.text)}" for s in plan))
    faults: list[str] = []
    try:
        _chosen(settings)
        if len(request) > MAX_FINDINGS_CHARS:
            raise _NotWorded("unavailable", "The findings of this selection are more than the language model is given to write from at "
                             "once. Select fewer recordings.")
        _installed(settings)
        for attempt in range(2):
            again = "" if not faults else f"\n\nYour last reply was not used: {faults[-1]}. Write it again without that."
            reply = _generate(settings, TAIL_INSTRUCTIONS, request + again, TAIL_FORM, num_predict=TAIL_NUM_PREDICT)
            written = _checked_tail(reply, facts)
            if isinstance(written, str):
                faults.append(written)
                continue
            said_assessment, said_plan = written
            # A sentence can pass every check on its words and numbers and still say something the findings do
            # not, such as a plan item invented for a measure that has no problem. Each sentence must be supported
            # by one of the software's sentences; one that is not is removed, and the check says how many were.
            own_plan = facts[len(facts) - len(plan):]
            kept_assessment = [sentence for sentence in _in_sentences(said_assessment) if _supported(sentence, facts)]
            kept_plan = [item for item in said_plan if _supported(item, facts, own_plan)]
            removed = len(_in_sentences(said_assessment)) - len(kept_assessment) + len(said_plan) - len(kept_plan)
            if not kept_assessment:
                faults.append("nothing in the findings supports its assessment")
                continue
            first = f" Its first reply was not used ({faults[0]}); this is its second." if faults else ""
            # If no plan item is left, the software's own plan is used: where it flagged nothing for another
            # look, the model has nothing to point at either.
            taken_out = [f"{removed} sentence{' by the model was' if removed == 1 else 's by the model were'} removed: nothing in the "
                         f"findings supports {'it' if removed == 1 else 'them'}."
                         + ("" if kept_plan else " None of its plan was left, so the plan is the software's own wording.")] if removed else []
            wrote = "The assessment and the plan were" if kept_plan else "The assessment was"
            return _Tail([{"text": names.named(sentence), "refs": pointers(sentence, note, facts), "detail": ""} for sentence in kept_assessment],
                         [{"text": names.named(item), "refs": pointers(item, note, facts), "detail": ""} for item in kept_plan] or own[1],
                         "model", "removed" if removed else "passed",
                         [f"{wrote} written by the language model {settings.ollama_model} on this computer from the findings.{first}",
                          *taken_out, CHECKED_FOR], removed, "" if kept_plan else "software")
    except _NotWorded as problem:
        if problem.status == "unavailable":
            return _Tail(*own, "software", "skipped", [f"The assessment and the plan are the software's own wording. {problem}"])
        return _Tail(*own, "software", "flags", ["The assessment and the plan are the software's own wording: the language model "
                                                 f"{settings.ollama_model} was asked and gave nothing usable. {problem}"])
    return _Tail(*own, "software", "flags", [
        f"The assessment and the plan are the software's own wording: the language model {settings.ollama_model} was asked twice and "
        "neither reply passed the check.", *(f"{'First' if number == 0 else 'Second'} reply: {found}." for number, found in enumerate(faults))])


def _checked_tail(reply: dict, facts: list[Fact]) -> tuple[str, list[str]] | str:
    """The assessment and plan items from the language model's reply, normalized, or what is wrong with the reply."""
    assessment, plan = reply.get("assessment"), reply.get("plan")
    if not (isinstance(assessment, str) and assessment.strip() and isinstance(plan, list) and plan
            and all(isinstance(item, str) and item.strip() for item in plan)):
        return "it was not an assessment and a list of plan items"
    assessment, plan = tidied(assessment), [tidied(item) for item in plan]
    if len(_in_sentences(assessment)) > 4 or len(plan) > 4:
        return "it was longer than asked for"
    for item in plan:
        if not item.lower().startswith(PLAN_STARTS):
            return f'a plan item did not begin with what to look at, check or record ("{" ".join(item.split()[:4])} ...")'
    for text in (assessment, *plan):
        found = fault(text, facts)
        if found:
            return found
    return assessment, plan


# The smallest share of a sentence's own words that one of the software's sentences must contain to count as supporting it.
SUPPORT_SHARE = 0.6
# Words in a plan item that say what to do with a thing, not which thing; they do not need support.
_PLAN_WORDS = frozenset(map(_stem, "look check watch review replay compare record repeat confirm again closely carefully whether see".split()))
_FLAGGED = re.compile(rf"\b(?:{ESTIMATED}|{UNRELIABLE}|{UNAVAILABLE}|not compared|not found|could not|cannot|missing)\b")


def _own_words(text: str) -> set[str]:
    """The content words of a sentence: everything except common words, the recordings' letters and numbers."""
    return {word for word in _stems(_LETTER.sub(" ", text)) if len(word) > 1} - GENERAL


def _supported(said: str, facts: list[Fact], plan: list[Fact] | None = None) -> bool:
    """Whether a sentence from the language model is supported by one of the software's sentences.

    ``said`` is one sentence of the assessment or, with ``plan`` (the software's own
    plan, as sent to the model), one item of the plan. The recordings are called by
    their letters. It is compared with the sentences about the recordings it names,
    or with all of them if it names none.

    A sentence of the assessment is supported when most of its content words
    (SUPPORT_SHARE) occur in the findings; too many words of its own make it
    unsupported, whatever its numbers. A plan item is judged the same way against
    the software's plan and whatever the findings flag for those recordings (a value
    that is estimated, unreliable, unavailable or not compared, a reason, a check
    that could not be made). An item about a simply measured value that the
    software's plan does not mention is unsupported.
    """
    named = {match["letter"] for match in _LETTER.finditer(said)}
    near = [fact for fact in facts if not named or not fact.letters or fact.letters & named]
    words = _own_words(said) - (_PLAN_WORDS if plan is not None else set())
    if not words:
        return False

    def share(of: list[Fact]) -> float:
        held = set().union(*(_own_words(fact.text) for fact in of)) if of else set()
        return len(words & held) / len(words)

    if plan is None:
        return share(near) >= SUPPORT_SHARE
    # What a plan may refer to: whatever the software's own plan refers to, and whatever the findings flag.
    flagged = [fact for fact in near if _FLAGGED.search(fact.text) or (fact.source is not None and fact.source.why)]
    return share([*(item for item in plan if not named or not item.letters or item.letters & named), *flagged]) >= SUPPORT_SHARE


# Joints whose angle is reported as an estimate whatever its status: the forearm they are measured against is fitted to
# a surface, not tracked.
ALWAYS_ESTIMATED = ("wrist_",)
# The angles that get their own line in a report, by joint key, with the meaning of each sign: a range like
# "-23 to 11 degrees" cannot be read without it. Each joint's definition says the same (ue_assess.rom).
ROM_LINES = {
    "wrist_flexion": "Positive is flexion (toward the palm), negative is extension.",
    "wrist_deviation": "Positive is radial (toward the thumb's side), negative is ulnar.",
    "palm_turn": "0 is palm down, 90 the palm upright, 180 palm up.",
    "web_angle": "The angle between the thumb's first bone and the line from the wrist to the index finger's knuckle.",
}
# The joints in the single line about the fingers, by key, with each finger's name in that line.
ROM_KNUCKLES = {"mcp_index": "index", "mcp_middle": "middle", "mcp_ring": "ring", "mcp_little": "little"}
KNUCKLES_READ = "0 is the finger in line with the hand; positive is bent toward the palm, negative bent backward."
ROM_ELSEWHERE = "the other joints are on the Range of motion tab"


def _range_lines(note: _Note, i: int) -> list[dict]:
    """The range of motion of one recording as a report shows it: a few lines, not the whole table.

    The wrist's flexion and deviation, the turn of the palm and the web angle between
    thumb and index finger get a line each (ROM_LINES). The fingers share one line:
    how far each bent at its knuckle (ROM_KNUCKLES). Only a range that is measured
    or estimated is shown. Joints from these lists without one are named in the
    closing line, which also says where to find the other joints. Angles are in
    whole degrees, as in the note, and the wrist's are always labeled as estimates.
    The sign convention of an angle and the reasons for its status go in the line's
    ``detail``.
    """
    recording = note.results[i]["recording"]["id"]
    joints = _joints(note.results[i])
    told = [joint for joint in joints if joint["key"] in ROM_LINES or joint["key"] in ROM_KNUCKLES]
    usable: dict[str, tuple[dict, float, float, str]] = {}  # by key: the joint, its lowest and highest angle, and its status as reported
    left_out: list[dict] = []
    for joint in told:
        low, high = _plain_number(joint.get("min")), _plain_number(joint.get("max"))
        status = joint.get("status", MEASURED)
        if status not in (MEASURED, ESTIMATED) or low is None or high is None:
            left_out.append(joint)
        else:
            usable[joint["key"]] = (joint, low, high, ESTIMATED if joint["key"].startswith(ALWAYS_ESTIMATED) else status)

    def behind(joints: list[dict]) -> str:
        """The reasons of these joints, by status: first those shared by all of them, then each joint's own under its name."""
        told = []
        for status in dict.fromkeys(joint.get("status", MEASURED) for joint in joints):
            having = [joint for joint in joints if joint.get("status", MEASURED) == status]
            reasons = dict.fromkeys(_closed(reason) for joint in having for reason in joint.get("reasons") or [])
            shared = [reason for reason in reasons if all(reason in map(_closed, joint.get("reasons") or []) for joint in having)]
            own = [f"{joint['label']}: {' '.join(mine)}" for joint in having
                   if (mine := [reason for reason in map(_closed, joint.get("reasons") or []) if reason not in shared])]
            if shared or own:
                told.append(f"{_capital(status)}: {' '.join([*shared, *own])}")
        return " ".join(told)

    def remark(status: str) -> str:
        return "" if status == MEASURED else f" ({status})"

    lines = []
    for key, reads in ROM_LINES.items():
        if key in usable:
            joint, low, high, status = usable[key]
            about = "about " if key.startswith(ALWAYS_ESTIMATED) else ""
            lines.append({"text": f"{joint['label']}: {about}{_whole(low)} to {_quantity(_rounded(high, 0), 'degrees')}{remark(status)}.",
                          "refs": [{"recording": recording, "measure": key}], "detail": " ".join(filter(None, (reads, behind([joint]))))})
    fingers = [(name, *usable[key]) for key, name in ROM_KNUCKLES.items() if key in usable]
    if fingers:
        # The status is written once if the fingers share it, otherwise after each finger's range.
        if len({status for *_, status in fingers}) == 1:
            ranges = ", ".join(f"{name} {_whole(low)} to {_whole(high)}" for name, _, low, high, _ in fingers) + f" degrees{remark(fingers[0][4])}"
        else:
            ranges = ", ".join(f"{name} {_whole(low)} to {_quantity(_rounded(high, 0), 'degrees')}{remark(status)}" for name, _, low, high, status in fingers)
        lines.append({"text": f"Finger flexion at the knuckle (MCP): {ranges}.",
                      "refs": [{"recording": recording, "measure": joint["key"]} for _, joint, *_ in fingers],
                      "detail": " ".join(filter(None, (KNUCKLES_READ, behind([joint for _, joint, *_ in fingers]))))})
    elsewhere = ROM_ELSEWHERE if len(joints) > len(told) else ""
    if left_out:
        named = _inline(_listed([joint["label"] for joint in left_out]))
        lines.append({"text": f"Unreliable or not available, so not given: {named}{'; ' + elsewhere if elsewhere else ''}.",
                      "refs": [{"recording": recording, "measure": joint["key"]} for joint in left_out], "detail": behind(left_out)})
    elif elsewhere and lines:
        lines.append({"text": f"{_capital(elsewhere)}.", "refs": [], "detail": ""})
    return lines


def _sections(note: _Note, form: str, tail: _Tail, with_rom: bool = True) -> list[dict]:
    """The report in one of its formats (FORMATS): the same findings and the same end under that format's headings.

    The findings are short. Changes between recordings come first, in the note's own
    sentences, which name both recordings. Then each recording gets one line that
    names it, with its test and hand (role "lead"), followed by one short sentence
    per fact without the recording's name: how the test ended, the score, the
    headline measures, and what the quality checks found that limits the score.
    Each value has its unit and status. How many items it summarizes, their spread
    and the reasons for an estimated value go in the sentence's ``detail``, which
    the app shows on demand. The reasons for an unreliable or unavailable score stay
    in the text, because the score cannot be read without them. Without ``with_rom``
    the report has no section on the range of motion.
    """
    one = len(note.results) == 1
    core = [s for s in note.sentences if s.core]
    findings = [_referred(s, note) for s in core if s.section == CHANGE]
    leads = {}
    for i in range(len(note.results)):
        own = [s for s in core if s.section != CHANGE and s.about == (i,) and s.why != ESTIMATED]
        leads[i] = next((s for s in own if s.lead), None)
        findings += [_referred(s, note, under=True) for s in own]
    ranges = []
    for i in range(len(note.results)) if with_rom else ():
        lines = _range_lines(note, i)
        # With several recordings, each one's lines come under the line that names it.
        ranges += ([{**_referred(leads[i], note, under=True), "detail": ""}] if lines and not one and leads[i] else []) + lines
    typed = [_referred(s, note, under=one) for s in note.sentences if s.section == CLINICIAN]
    parts = {
        "typed": typed or [{"text": f"The clinician has entered no note or mark for {'this recording' if one else 'these recordings'}.", "refs": [],
                            "detail": ""}],
        "findings": findings,
        "findings+typed": findings + typed,
        "rom": ranges,
        "assessment": tail.assessment,
        "plan": tail.plan,
        "assessment+plan": tail.assessment + tail.plan,
    }
    return [{"key": key, "title": title, "source": (tail.plan_source or tail.source) if holds == "plan" else tail.source if "assessment" in holds else "software",
             "layout": "list" if listed else "paragraph", "sentences": parts[holds]}
            for key, title, holds, listed in FORMATS[form] if parts[holds]]


# ---------------------------------------------------------------------------
# The question box
# ---------------------------------------------------------------------------

REFUSAL = (
    "This tool does not give a diagnosis, a prognosis, the cause of a result or advice on treatment. "
    "It reports what was measured in the recordings, and it has no reference values to judge a result against."
)
NOTHING_FOUND = "The results of the selected recordings hold no information on this."

# Questions that are never answered: what the patient has, how a result compares
# with other children, how the patient will do, and what should be done about it.
_CLINICAL = re.compile(
    r"\b(?:diagnos\w*|impair\w*|deficit\w*|disorder\w*|severe\w*|severity|spastic\w*|palsy|hemipleg\w*|dipleg\w*"
    r"|normal\w*|abnormal\w*|typical\w*|good|bad|poor|age|norms?|normative|percentile\w*"
    r"|prognos\w*|will|going to|recover\w*|outlook"
    r"|recommend\w*|advi[cs]e\w*|suggest\w*|treat\w*|therapy|therapies|exercis\w*|intervention\w*|splint\w*|orthos\w*|orthot\w*|surger\w*"
    r"|botox|botulinum)\b"
)
# Questions about a cause or about what to do. They are refused too, unless they ask
# how far a result can be trusted: the note does say why a value is estimated.
_WHY = re.compile(r"\b(?:why|caus\w+|because|due to|reasons?|explain\w*|should)\b")
_TRUST = re.compile(r"\b(?:estimated|unreliable|unavailable|reliab\w*|trust\w*|excluded|compared|recogni[sz]ed|tracked)\b")

# Ways a question may name each test, after "nine" has been replaced by "9".
TEST_WORDS = {
    "9HPT": re.compile(r"\b(?:9hpt|nhpt|9[- ]hole|peg test)\b"),
    "BBT": re.compile(r"\b(?:bbt|box and blocks?|blocks? test)\b"),
    "FDT": re.compile(r"\b(?:fdt|functional dexterity|dexterity test)\b"),
}
_ANY_TEST = re.compile("|".join(pattern.pattern for pattern in TEST_WORDS.values()))
# Each month as a question may write it ("mar" or "march"), and what a day or a
# time of day looks like in a question: "8 mar", "march 8", "2026-03-08", "10:02".
MONTH_WORDS = [f"{month[:3]}(?:{month[3:]})?".lower() for month in MONTHS]
_ANY_MONTH = "(?:" + "|".join(MONTH_WORDS) + ")"
_WHEN = re.compile(rf"\b\d\d? {_ANY_MONTH}\b|\b{_ANY_MONTH} \d\d?\b|\d\d\d\d-\d\d-\d\d|\b\d\d?:\d\d")
# Words a question uses to ask for a whole section of the note.
SECTION_WORDS = {
    RECORDINGS: "date attempt start begin began end finish complete stop stopped early trial",
    SCORES: "score result long stopwatch",
    CHANGE: "change difference differ compare comparison faster slower progress trend improve better worse",
    MEASURES: "measure",
    ROM: "range motion rom angle joint flexion extension",
    DETAIL: "slowest fastest longest shortest quickest cycle interval",
    LIMITS: "trust reliable reliability sure certain confident confidence accurate accuracy quality limit tracking camera",
    NOTED: "remark tracking camera",
    CLINICIAN: "note mark comment write wrote",
}
# Words for a single item of a test. With a word for the longest or the shortest, a question about such items wants
# their individual times (``asks_single_items``).
ITEMS = frozenset(map(_stem, ("peg", "block", "item", "cycle", "turn", "carry", "transfer")))
# Words a question uses to ask for the longest single movements or cycles, and for the shortest.
LONGEST = frozenset({"slowest", "longest"})
SHORTEST = frozenset({"fastest", "quickest", "shortest"})
# Words a question may ask about directly ("what is unreliable?"): only a sentence
# containing the word answers it.
MARKERS = (ESTIMATED, UNRELIABLE, UNAVAILABLE, "excluded")
# Words every question uses for the recordings themselves. One of these alone does
# not name a measure ("the last recording" does not ask for "Transfers in
# recording").
GENERAL = frozenset(map(_stem, ("recording", "test", "hand")))


def _stems(text: str) -> set[str]:
    """The stems of the content words of a text."""
    return {_stem(word) for word in _WORD.findall(_plain(text)) if word not in GLUE}


def _names_time(asked: str, start: datetime) -> bool:
    """Whether the date or time of day named in a question matches a recording started at ``start``."""
    month = MONTH_WORDS[start.month - 1]
    # The time of day on the 24-hour clock, or on the 12-hour clock the way the note writes it.
    hours = "|".join(sorted({str(start.hour), str(start.hour % 12 or 12)}))
    return bool(re.search(rf"\b{start.day} {month}\b|\b{month} {start.day}\b|{start:%Y-%m-%d}"
                          rf"|\b0?(?:{hours}):{start:%M}(?::{start:%S})?(?![:\d])", asked))


def recordings_asked(question: str, note: _Note) -> set[int] | None:
    """The positions in the note of the recordings a question names: by test, by hand, by date or time of day, or as
    the first or last. None if it names none; empty if it names a test, hand or day that no recording matches."""
    asked = _plain(question)
    tests = {code for code, pattern in TEST_WORDS.items() if pattern.search(asked)}
    words = _stems(_ANY_TEST.sub(" ", asked))
    hands = words & {"left", "right"}
    dated = bool(_WHEN.search(asked))
    ends = words & {"first", "earliest", "last", "latest"}
    if not (tests or hands or dated or ends):
        return None
    wanted = set(range(len(note.results)))
    if tests:
        wanted &= {i for i, result in enumerate(note.results) if _task(result).get("task") in tests}
    if hands:
        wanted &= {i for i, result in enumerate(note.results) if _side(result) in hands}
    if dated:
        wanted &= {i for i, start in enumerate(map(_started, note.results)) if start and _names_time(asked, start)}
    if ends and wanted:
        wanted = ({min(wanted)} if ends & {"first", "earliest"} else set()) | ({max(wanted)} if ends & {"last", "latest"} else set())
    return wanted


def _names_asked(words: set[str], note: _Note) -> tuple[set[str], set[str]]:
    """The scores and measures of a note that a question names, given the question's words. Returns those named in
    full ("pegs turned") and those sharing the most words of their name with it ("speed"); the second set includes
    the first."""
    names = {subject: _stems(subject) for s in note.sentences for subject in s.subjects}
    shared = {name: len(stems & words) for name, stems in names.items() if (stems & words) - GENERAL}
    most = max(shared.values(), default=0)
    in_part = {name for name, count in shared.items() if count == most}
    return {name for name in in_part if most == len(names[name])}, in_part


def on_trust(note: _Note) -> list[Sentence]:
    """The sentences that say how far each recording's score can be trusted and what limits that, recording by recording."""
    return [s for s in note.sentences if s.section == LIMITS and s.keys == ("score",) and not s.subjects and not s.why]


def measures_asked(question: str, note: _Note) -> list[str]:
    """The scores and measures a question names in full or, failing that, in part, in the note's order."""
    in_full, in_part = _names_asked(_stems(_ANY_TEST.sub(" ", _plain(question))), note)
    return [name for name in dict.fromkeys(subject for s in note.sentences for subject in s.subjects) if name in (in_full or in_part)]


def asks_single_items(question: str) -> bool:
    """Whether a question asks which single pegs, blocks or turns took longest or shortest."""
    words = _stems(_ANY_TEST.sub(" ", _plain(question)))
    return bool(words & (LONGEST | SHORTEST)) and bool(words & ITEMS)


def _asked_about(question: str, note: _Note, names: set[str] | None = None) -> list[Sentence]:
    """The sentences of the note that a question is about.

    A question can name three things, and a sentence must match each one it names:

    * recordings, by test, by hand, by date or time of day, or as the first or last;
    * a topic: a score or measure by name, or a section of the note by a word for
      it;
    * a reliability word ("what is unreliable?"), which only sentences containing
      that word match.

    A question that names recordings and nothing else gets their summary. One that
    names nothing in the note gets no sentences. ``names`` are the scores or
    measures the question implies when its words name none outright (the chat
    reads "how fast did the hand move" as the speed measures).
    """
    asked = _plain(question)
    # Words that name a test are not also read as the name of a measure ("blocks").
    words = _stems(_ANY_TEST.sub(" ", asked))
    narrowed = recordings_asked(question, note)
    wanted = set(range(len(note.results))) if narrowed is None else narrowed

    # The topic is the most specific thing the question names: a score or measure by
    # its whole name ("pegs turned"); otherwise a section of the note; otherwise every
    # score or measure that shares the most words of its name with the question ("speed").
    in_full, in_part = (set(names), set(names)) if names else _names_asked(words, note)
    sections = {section for section, vocabulary in SECTION_WORDS.items() if words & {_stem(word) for word in vocabulary.split()}}
    # "Which pegs took longest to place?" asks for the times of single pegs, although it contains the name of a
    # count ("pegs placed"). The sentences about single items answer it, limited to the kind it names if it names one.
    single = asks_single_items(question)
    kinds = {kind for kind, pattern in ITEM_WORDS.items() if pattern.search(asked)} if single else set()
    if single:
        in_full, in_part, sections = set(), set(), {DETAIL}
        # A kind the question names that no recording has (a peg "carried") does not narrow the answer.
        told = {s.tag[6:] for s in note.sentences if s.tag.startswith("items")}
        kinds = kinds & told or told
    # A section word for Scores asks for the scores themselves and their reasons.
    # The counts in that section must be asked for by name.
    scores = {compare.OWN_SCORE} | {values[0][0] for values in note.scored.values() if values}
    markers = [word for word in MARKERS if re.search(rf"\b{word}\b", asked)]
    if not (in_part or sections or markers or narrowed is not None):
        return []

    def fits(s: Sentence) -> bool:
        if markers and not any(re.search(rf"\b{word}\b", s.text) for word in markers):
            return False
        if single:
            return s.tag.startswith("items") and s.tag[6:] in kinds
        if in_full:
            return bool(in_full & set(s.subjects))
        if sections and note.every and s.section == CHANGE and not s.summary:
            # A question about changes that names no measure gets the changes of the scores. A note with every
            # measure has the change of each, and returns one only if the question names it at least in part.
            return bool(in_part & set(s.subjects))
        if sections:
            # A section word for "What limits trust" asks for what affects the score. The reasons of individual
            # measures (dozens, in a note with every measure) must be asked for by the measure's name.
            return s.section in sections and (s.section != SCORES or bool(scores & set(s.subjects))) and not (note.every and s.section == LIMITS and s.why)
        if in_part:
            return bool(in_part & set(s.subjects))
        return bool(markers) or s.summary

    found = [s for s in note.sentences if wanted & set(s.about) and fits(s)]
    # "Which were slowest?" asks for the longest times, not the shortest ones listed next to them.
    long, short = words & LONGEST, words & SHORTEST
    if bool(long) != bool(short):
        found = [s for s in found if s.section != DETAIL or f" {'longest' if long else 'shortest'} of the " in s.text]
    return _by_recording(found)


def answer(question: str, results: list[dict], settings: Settings) -> dict:
    """Answer a question about the selected recordings with sentences of their note.

    The reply has the shape described in docs/api.md. ``facts`` are the sentences of
    the note the question is about, as the software wrote them. ``answer`` is their
    rewording by the local language model and is empty unless some of that
    rewording passed the check. ``status`` is "checked" in that case, "failed" when
    the model was asked and none of its reply could be used, and "unavailable" when
    it was not asked. ``detail`` gives the reason in each case.
    """
    asked = _plain(question)
    if _CLINICAL.search(asked) or (_WHY.search(asked) and not _TRUST.search(asked)):
        return {"answer": "", "facts": [], "status": "unavailable", "detail": REFUSAL}
    note = _Note(results)
    found = _asked_about(question, note)
    if not found:
        return {"answer": "", "facts": [], "status": "unavailable", "detail": NOTHING_FOUND}
    wording = _reword(found, note.labels, settings)
    reply = {"answer": wording.text, "facts": [s.text for s in found], "status": wording.status, "detail": wording.detail}
    if wording.status == "checked" and not wording.kept:
        reply.update(answer="", status="failed", detail="No sentence of the language model passed the check, so none of its wording "
                     "is shown: " + "; ".join(dict.fromkeys(wording.faults)) + ".")
    return reply
