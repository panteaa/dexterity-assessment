"""The three dexterity tests.

Each test has its own module with the same two functions:

``locate(scene, skeleton)``
    Look for that test's apparatus on the table. Returns a description of it (a
    dict, with a ``"score"`` between 0 and 1 saying how sure the module is that its
    apparatus is there), or None.

``analyze(scene, skeleton, apparatus, review, rules)``
    Read the test off the recording: events, timing, score. ``review`` is what the
    clinician entered for the recording, ``rules`` the clinic's test rules (see
    ``Settings.test_rules``; a module uses its own defaults for keys it is not
    given). Returns a ``ue_assess.model.TaskResult``.

Which test a recording shows is decided here, from three sources in this order: what
the clinician said, what is seen on the table, and what the folder is called.
"""

from __future__ import annotations

from collections.abc import Iterable
from importlib import import_module

from ue_assess.model import ESTIMATED, TaskResult, Value, worst
from ue_assess.pose.fuse import SIZE_RATIO, SIZE_SAMPLES, Hand3D, Skeleton3D
from ue_assess.tasks.scene import TableScene

MODULES = {"9HPT": "ue_assess.tasks.nhpt", "BBT": "ue_assess.tasks.bbt", "FDT": "ue_assess.tasks.fdt"}
NAMES = {"9HPT": "Nine-Hole Peg Test", "BBT": "Box and Blocks Test", "FDT": "Functional Dexterity Test"}

# The lowest score at which a recognized apparatus overrides the folder name. Each
# recording shows one test, so it yields a score for the right apparatus and for the
# two wrong ones. In the three demo recordings (two cameras) the right apparatus
# scored 0.95 or more. One camera sees less of an apparatus than two, which lowers
# the score of the right one, so the threshold lies well below that. It still has to
# stay above what a wrong apparatus scores where something on the table resembles it.
SURE = 0.6

# Why a listed event is not counted (``Event.evidence["why_not_counted"]``). It
# happened outside the timed part: before its start (in a demonstration or a practice
# run, say) or after its end. Or it belongs to a different attempt than the one
# reported and cannot be placed before or after the timed part, because the start
# and end set by the clinician span more than one attempt, or a start or end was not
# found.
BEFORE_START = "before the start of the timed part"
AFTER_END = "after the end of the timed part"
OTHER_ATTEMPT = "part of another attempt than the one reported"
# ... or it was made by someone else's hand, not the patient's (see ``made_by``).
BY_ANOTHER_PERSON = "made by another person's hand"

# Who made an attempt at the test (``TaskResult.attempts[...]["by"]``), or an event.
PATIENT, ANOTHER_PERSON, NOT_KNOWN = "patient", "another person", "unknown"
# The request that ends the check of ``who_did_the_test``.
ASK_WHO = "Please check who did the test."

# Display names of the counts a detector reports next to its score, used in the app,
# in comparisons and in notes.
COUNT_LABELS = {
    "pegs_placed": "Pegs placed",
    "pegs_removed": "Pegs taken out",
    "time_placing_s": "Time to place all pegs",
    "pegs_turned": "Pegs turned",
    "pegs_turned_in_time_limit": "Pegs turned within the time limit",
    "peg_places": "Peg places on the board",
    "total_with_penalties_s": "Total with penalties",
    "penalty_supination": "Penalties for turning the palm up",
    "penalty_board_touch": "Penalties for touching the board",
    "penalty_drop": "Penalties for dropping a peg",
    "pegs_per_second": "Pegs per second",
    "transfers_in_recording": "Carries in the whole recording",
    "fingertips_did_not_cross": "Blocks that came over without the fingertips crossing",
    "single_channel": "Counted carries with one kind of evidence only",
}


def count_label(key: str) -> str:
    """The display name of a count; a readable form of the key if it has none."""
    return COUNT_LABELS.get(key) or key.removesuffix("_s").replace("_", " ").capitalize()


def penalty_kinds(task: str) -> tuple[str, ...]:
    """The kinds of penalty a test's rules name, for the clinician to enter.

    A test module that has penalties lists them, with the seconds each adds, in
    ``PENALTY_S``.
    """
    return tuple(getattr(import_module(MODULES[task]), "PENALTY_S", {}))


def different_people(a: Hand3D, b: Hand3D) -> bool:
    """Whether two of the tracker's hands clearly belong to two people.

    They do when two cameras measured the size of each at ``SIZE_SAMPLES`` instants
    or more and the larger is more than ``SIZE_RATIO`` times the smaller. For scale:
    one hand measured over stretches of that many instants varied by up to 21%, and
    a 4-year-old's hand has about 0.55 of the span of an adult's. The tracker never
    joins such hands (``ue_assess.pose.fuse``, which also keeps hands apart on fewer
    instants). One camera cannot measure size, and this test cannot distinguish an
    adult's hand from an older child's or from another adult's.
    """
    small, large = sorted((a.size_m, b.size_m))
    return min(a.size_samples, b.size_samples) >= SIZE_SAMPLES and large > SIZE_RATIO * small


def made_by(skeleton: Skeleton3D, hand: int | None, working: int | None) -> str:
    """Who one of the skeleton's hands belongs to, by its index in ``skeleton.hands``: PATIENT, ANOTHER_PERSON or
    NOT_KNOWN.

    ``working`` is the hand that did the test, which is taken to be the patient's.
    Another hand is another person's when the two clearly belong to two people
    (``different_people``). The working hand is reported as the patient's only when
    two cameras measured its size at ``SIZE_SAMPLES`` instants or more. In that case
    the tracker kept every hand of a clearly different size out of its track, such
    as an examiner's hand demonstrating the test, though not a hand it saw too
    briefly to measure. Anything else is not known, as is a hand when either index
    is None.
    """
    if hand is None or working is None:
        return NOT_KNOWN
    if different_people(skeleton.hands[hand], skeleton.hands[working]):
        return ANOTHER_PERSON
    return PATIENT if hand == working and skeleton.hands[hand].size_samples >= SIZE_SAMPLES else NOT_KNOWN


def who_did_the_test(skeleton: Skeleton3D, working: int | None, at_work: Iterable[int], apparatus: str) -> str | None:
    """The reason the hand taken as the patient's may be another person's, or None.

    Each test takes the hand that did most of it as the patient's (``working``). An
    examiner who demonstrated more of the test than the patient then did can
    therefore be taken for the patient, and the patient's work for another person's.
    Nothing is assumed about which of two hands is the patient's. A reason is
    returned when two cameras measured clearly different sizes
    (``different_people``), the hand taken as the patient's is the larger, and a
    smaller one also made events at the apparatus (``at_work`` lists the hands that
    did, by their index in ``skeleton.hands``). ``apparatus`` names what the hands
    worked at ("board", "box"). When the sizes are not known, or no hand did the
    test (``working`` is None), None is returned.
    Given a reason, the test asks the clinician (``check`` with ``ASK_WHO``), and
    every value it scored carries the reason (``bears_on``).
    """
    if working is None:
        return None
    taken = skeleton.hands[working]
    if not any(skeleton.hands[other].size_m < taken.size_m and different_people(skeleton.hands[other], taken) for other in set(at_work) - {working}):
        return None
    return f"Two people's hands worked at the {apparatus}; the larger was taken as the patient's."


def bears_on(value: Value, reason: str | None) -> Value:
    """``value`` with ``reason`` added to its reasons, which makes it an estimate at best. A
    missing value, or one that already has the reason, is returned unchanged."""
    if reason is None or value.value is None or reason in value.reasons:
        return value
    return Value(value.value, value.unit, worst(value.status, ESTIMATED), [*value.reasons, reason])


def check(fact: str, request: str) -> str:
    """A check (``TaskResult.checks``) as the clinician reads it, shown on its own at the
    top of the recording: what was found, then the request, which starts with "Please"
    (``ASK_WHO``, for example). A value the check affects has ``fact`` among its reasons
    word for word, so the reason matches the check's text up to the request."""
    return f"{fact} {request}"


def identify(scene: TableScene, skeleton: Skeleton3D, hint: str | None, chosen: str | None) -> tuple[str | None, dict | None, dict]:
    """Decide which test is on the table and where its apparatus is.

    Returns ``(task, apparatus, report)``. ``report`` records what each source said,
    so the app can show a disagreement between folder name and video.

    The clinician's choice (``chosen``) comes first. Without one, the test is the
    one whose apparatus scored highest, if that score, rounded to two decimals, is
    ``SURE`` or more. Failing that, it is the test the folder names (``hint``), if
    its apparatus was found at all. ``apparatus`` is None when no test was decided
    on, or when the clinician chose a test whose apparatus was not found.
    """
    found = {}
    for task, module in MODULES.items():
        apparatus = import_module(module).locate(scene, skeleton)
        if apparatus is not None:
            found[task] = apparatus
    scores = {task: round(float(a.get("score", 0.0)), 2) for task, a in found.items()}
    detected = max(scores, key=scores.get) if scores and max(scores.values()) >= SURE else None
    report = {"clinician": chosen, "folder_hint": hint, "detected": detected, "scores": scores}

    if chosen:
        task, source = chosen, "clinician"
    elif detected:
        task, source = detected, "detected"
    elif hint and hint in found:
        # Not sure from the video alone, but the folder names a test whose apparatus
        # is at least plausibly there.
        task, source = hint, "folder name"
    else:
        task, source = None, "none"
    report["source"] = source
    return task, found.get(task) if task else None, report


def analyze(task: str, scene: TableScene, skeleton: Skeleton3D, apparatus: dict, review: dict, rules: dict | None = None) -> TaskResult:
    """Read the test off the recording. ``rules`` are the clinic's test rules (``Settings.test_rules``)."""
    return import_module(MODULES[task]).analyze(scene, skeleton, apparatus, review, rules)
