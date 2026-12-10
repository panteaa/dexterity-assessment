"""Shared vocabulary for results: values, events, trials and measures.

Every number the app shows travels as a ``Value``: the number, its unit, how far it
can be trusted and why. Every thing that happened travels as an ``Event`` with the
time span the evidence allows, not only a single instant. The detectors for the
three tests fill these structures; the measures, the report and the web app only
read them.

Trust is stated in four words, used the same way everywhere:

``measured``     seen directly in the recording, by evidence that agrees with itself.
``estimated``    worked out with a stated assumption (for example a start time taken
                 from the first reach because no start signal was recorded).
``unreliable``   computed, but the evidence behind it is weak; shown grayed out with
                 the reasons, and never compared with another recording.
``unavailable``  could not be computed; the reason says what was missing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

MEASURED, ESTIMATED, UNRELIABLE, UNAVAILABLE = "measured", "estimated", "unreliable", "unavailable"
STATUS_ORDER = (MEASURED, ESTIMATED, UNRELIABLE, UNAVAILABLE)

# Share of what a value needs (movements, cycles, time tracked) that must be usable
# for it to count as measured, or at least as an estimate; below the second it is
# unreliable. These thresholds are a convention of this software, not a measured
# quantity. Every value uses the same rule, so the statuses of the movement measures
# and of hand tracking in the quality panel mean the same thing.
MEASURED_SHARE = 0.9
ESTIMATED_SHARE = 0.6

# How well an event is supported.
CONFIRMED = "confirmed"  # two independent sources agree (both cameras, or apparatus and hand)
SINGLE = "single"  # one source saw it
INFERRED = "inferred"  # not seen happening; implied by what was seen before and after


def worst(*statuses: str) -> str:
    """The least trustworthy of several statuses."""
    return max(statuses, key=STATUS_ORDER.index)


def site_number(site: int) -> int:
    """The number a clinician reads for a site: people count holes and pegs from 1."""
    return site + 1


@dataclass
class Value:
    """A number with its unit and how far to trust it.

    The reason that decides the status comes first, because the app shows an
    unreliable or unavailable value with only its first reason.
    """

    value: float | None
    unit: str
    status: str = MEASURED
    reasons: list[str] = field(default_factory=list)

    @classmethod
    def missing(cls, unit: str, reason: str) -> "Value":
        return cls(None, unit, UNAVAILABLE, [reason])

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Event:
    """Something that happened at the apparatus.

    ``time`` is the best single estimate. ``earliest`` and ``latest`` bound when it
    could have happened: typically the last moment the old state was clearly seen and
    the first moment the new state was. A hand covering a hole for two seconds gives
    an honest two-second span rather than a guessed instant.

    ``kind`` names, per test:
      9HPT  "insert" (peg into a hole), "remove" (peg out of a hole)
      FDT   "lift" (peg leaves its hole), "turn" (peg back in its hole, other face up),
            "replace" (peg back in its hole, same face up)
      BBT   "transfer" (hand carried a block over the partition and came back)
    """

    kind: str
    time: float
    earliest: float
    latest: float
    # Which hole, peg place or compartment, as a position in the apparatus's list of
    # sites (counted from 0). Wherever a site is named to the clinician, in a note or
    # in the app, it is counted from 1: see ``site_number``.
    site: int | None = None
    confidence: str = SINGLE
    hand: str | None = None  # "left", "right", or None when not attributable
    # What supported it, for display. ``evidence["counted"]`` is False for an event
    # that is listed for the clinician but is not an item of the score (a block
    # thrown over, a carry by another hand, a peg of another attempt); an event
    # without the key counts. Such an event says why in ``evidence["why_not_counted"]``,
    # one short phrase that reads after "Not counted in the score: " (for example
    # ``tasks.BEFORE_START``).
    evidence: dict = field(default_factory=dict)
    # Remarks on the event itself, such as "seen by one camera only" or "the hand
    # stayed at the hole: ...", whether it counts or not. The reason it does not
    # count is never one of them.
    flags: list[str] = field(default_factory=list)
    source: str = "auto"  # "auto" or "clinician"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trial:
    """The timed part of the recording.

    ``start`` and ``end`` are seconds on the recording timeline. Each has a rule (what
    defines it for this test), a source ("auto" or "clinician") and its own span of
    uncertainty, because most of the error in a timed score is error in these two
    instants. ``status`` is one of:

      "completed"         the test was carried through to its end
      "stopped early"     the patient stopped before the end; ``progress`` says how far
      "recording ended"   the recording stops while the test is still under way
      "not found"         no attempt at the test could be recognized
    """

    start: float | None
    end: float | None
    start_span: tuple[float, float] | None = None
    end_span: tuple[float, float] | None = None
    start_rule: str = ""
    end_rule: str = ""
    start_source: str = "auto"
    end_source: str = "auto"
    status: str = "not found"
    progress: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TaskResult:
    """Everything one test detector found in one recording."""

    task: str  # "9HPT", "BBT" or "FDT"
    apparatus: dict  # where the apparatus is: sites, planes, sizes (world frame, meters)
    events: list[Event]
    trial: Trial
    outcome_label: str  # what the test's score is called, e.g. "Time to complete"
    outcome: Value
    counts: dict[str, Value] = field(default_factory=dict)  # e.g. pegs placed, blocks moved
    # The hand that did the test. ``working_hand`` is its side ("left" or "right"): what
    # the clinician entered, else what was recognized. ``working_hand_index`` is its
    # position in the skeleton's list of tracked hands, so that the app and the
    # movement measures follow the hand that was seen working even where its side was
    # recognized wrongly or not at all. None when no tracked hand could be tied to
    # the events.
    working_hand: str | None = None
    working_hand_index: int | None = None
    # Plain sentences for the quality panel. Each sentence is exactly one of:
    #   note    something that can change the score beyond the reasons already given
    #           with it (a note never repeats those); lowers the recording's overall
    #           status.
    #   remark  something that cannot change the score (another attempt in the
    #           recording, events the rules of the test leave out); does not lower
    #           the status.
    #   check   asks the clinician to look at something in the video (who did the
    #           test, when it started). It affects the score as a note does, and the
    #           app shows it at the top of the recording.
    # A check can be read on its own: what was found, then a request that starts
    # with "Please". Where it affects a value, that value's reasons contain what was
    # found word for word (``ue_assess.tasks.check``), so a reason that a check
    # repeats equals the check's text up to the request.
    notes: list[str] = field(default_factory=list)
    remarks: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    # Optional per-site state over time for the timeline, as run-length lists:
    # {site: [[t_from, t_to, state], ...]} with states named by the detector.
    site_states: dict[int, list] = field(default_factory=dict)
    # Every attempt at the test found in the recording, in time order. A recording
    # often holds the examiner's demonstration and a practice run before the timed
    # trial; ``trial`` is the attempt that was scored (as each test's module chooses
    # it, unless the clinician chose otherwise) and the others are listed here so the
    # clinician can see them and switch. Each entry: {"start", "end", "status",
    # "progress", "by"} with "by" = "patient", "another person" or "unknown", which
    # ``ue_assess.tasks.made_by`` decides from the size of the hands.
    attempts: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "apparatus": self.apparatus,
            "events": [e.to_dict() for e in self.events],
            "trial": self.trial.to_dict(),
            "outcome_label": self.outcome_label,
            "outcome": self.outcome.to_dict(),
            "counts": {k: v.to_dict() for k, v in self.counts.items()},
            "working_hand": self.working_hand,
            "working_hand_index": self.working_hand_index,
            "notes": self.notes,
            "remarks": self.remarks,
            "checks": self.checks,
            "site_states": {str(k): v for k, v in self.site_states.items()},
            "attempts": self.attempts,
        }


@dataclass
class Measure:
    """One movement measure shown in the app.

    ``key`` is stable and used to follow a measure across recordings; ``label`` and
    ``definition`` are what the clinician reads, and the definition is the same in
    every recording. ``group`` gathers measures under a heading. ``n`` is how many
    units (movements, cycles) the value summarizes, and ``spread`` an interquartile
    range where the value is a median.

    ``point`` names the point of the hand whose path the value was taken from
    ("wrist" or "center of the palm"), or is None for a value not taken from that
    path. The two points move differently, so values taken from different points are
    not compared. ``detail`` is a fact about this recording that the value depends on,
    shown beside the definition (the hand's length, for an opening relative to it).
    """

    key: str
    label: str
    group: str
    value: Value
    definition: str
    n: int | None = None
    spread: tuple[float, float] | None = None
    headline: bool = False  # shown on the first screen of a recording as well as on its Measures tab
    point: str | None = None
    detail: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["value"] = self.value.to_dict()
        return d
