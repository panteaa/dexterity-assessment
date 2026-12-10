"""Comparison of recordings: grouping, order, and the arithmetic of change."""

import pytest

from ue_assess.compare import compare, says_again
from ue_assess.model import ESTIMATED, MEASURED, UNAVAILABLE, UNRELIABLE
from ue_assess.tasks import count_label


def result(name, started_at, task="9HPT", hand="right", score=20.0, status=MEASURED, unit="s", measures=(), review=None, counts=None,
           label="Time to complete", checks=(), cameras=2):
    """As much of a result.json as the comparison reads.

    A measure is given as (key, value, status), or as (key, value, status, point) to name the point of the hand it was taken from.
    ``checks`` are items of the quality panel; ``cameras`` is how many cameras the analysis used.
    """
    return {
        "recording": {"id": name, "name": name, "started_at": started_at},
        "cameras": [{"serial": f"90000000000{n}", "used_for_3d": True} for n in range(cameras)],
        "tested_hand": {"side": hand},
        "task": {"task": task, "outcome_label": label, "outcome": {"value": score, "unit": unit, "status": status, "reasons": []},
                 "trial": {"status": "completed"}, "counts": counts or {}},
        "measures": [{"key": key, "label": key, "group": "Movement", "headline": False, "definition": "", "point": (point or [None])[0],
                      "value": {"value": value, "unit": "m/s", "status": value_status, "reasons": []}}
                     for key, value, value_status, *point in measures],
        "quality": {"overall": status, "items": list(checks)},
        "review": review or {},
    }


def count(number, unit="pegs", status=MEASURED, *reasons):
    return {"value": number, "unit": unit, "status": status, "reasons": list(reasons)}


def test_recordings_are_put_in_time_order_whatever_order_they_were_picked_in():
    later = result("b", "2026-03-08T10:00:00", score=24.0)
    earlier = result("a", "2026-03-01T10:00:00", score=30.0)
    (group,) = compare([later, earlier])["groups"]
    assert [r["id"] for r in group["recordings"]] == ["a", "b"]
    score = group["rows"][0]
    assert score["key"] == "score" and score["better"] == "lower"
    assert score["change"] == [None, {"absolute": -6.0, "percent": -20.0}]


def test_change_is_counted_from_the_first_recording_not_from_the_previous_one():
    rows = [result(n, f"2026-03-0{i + 1}T10:00:00", score=s) for i, (n, s) in enumerate([("a", 40.0), ("b", 30.0), ("c", 20.0)])]
    score = compare(rows)["groups"][0]["rows"][0]
    assert score["base"] == 0
    assert [c and c["absolute"] for c in score["change"]] == [None, -10.0, -20.0]
    assert [c and c["percent"] for c in score["change"]] == [None, -25.0, -50.0]


def test_more_blocks_is_the_better_direction_for_box_and_blocks():
    rows = [result("a", "2026-03-01T10:00:00", task="BBT", score=20.0, unit="blocks"), result("b", "2026-03-08T10:00:00", task="BBT", score=26.0, unit="blocks")]
    group = compare(rows)["groups"][0]
    assert group["rows"][0]["better"] == "higher"
    assert group["rows"][0]["change"][1] == {"absolute": 6.0, "percent": 30.0}
    assert "6 blocks" in group["measurement_error_note"] and "Liang" in group["measurement_error_note"]


@pytest.mark.parametrize("first, second", [(UNAVAILABLE, MEASURED), (MEASURED, UNAVAILABLE), (MEASURED, UNRELIABLE)])
def test_no_change_is_computed_from_a_value_that_cannot_be_trusted(first, second):
    rows = [result("a", "2026-03-01T10:00:00", score=30.0 if first != UNAVAILABLE else None, status=first),
            result("b", "2026-03-08T10:00:00", score=24.0 if second != UNAVAILABLE else None, status=second)]
    assert compare(rows)["groups"][0]["rows"][0]["change"] == [None, None]


def test_an_estimated_value_is_still_compared():
    rows = [result("a", "2026-03-01T10:00:00", score=30.0, status=ESTIMATED), result("b", "2026-03-08T10:00:00", score=27.0)]
    assert compare(rows)["groups"][0]["rows"][0]["change"][1] == {"absolute": -3.0, "percent": -10.0}


def test_the_baseline_is_the_first_recording_with_a_usable_value():
    rows = [result("a", "2026-03-01T10:00:00", score=None, status=UNAVAILABLE), result("b", "2026-03-08T10:00:00", score=30.0),
            result("c", "2026-03-15T10:00:00", score=27.0)]
    score = compare(rows)["groups"][0]["rows"][0]
    # The row names its starting point, so the note and the view do not have to work it out again.
    assert score["base"] == 1
    assert score["change"] == [None, None, {"absolute": -3.0, "percent": -10.0}]
    # With nothing usable there is no starting point.
    assert compare([rows[0]])["groups"][0]["rows"][0]["base"] is None


def test_tests_and_hands_are_never_mixed():
    rows = [result("a", "2026-03-01T10:00:00"), result("b", "2026-03-01T10:05:00", hand="left"),
            result("c", "2026-03-01T10:10:00", task="FDT"), result("d", "2026-03-08T10:00:00")]
    out = compare(rows)
    assert {(g["task"], g["hand"]): [r["id"] for r in g["recordings"]] for g in out["groups"]} == {
        ("9HPT", "right"): ["a", "d"], ("9HPT", "left"): ["b"], ("FDT", "right"): ["c"]}
    assert "compared separately" in out["notes"][0]


def test_measures_have_no_better_direction_and_follow_the_score():
    rows = [result("a", "2026-03-01T10:00:00", measures=[("peak_speed", 0.4, MEASURED)]),
            result("b", "2026-03-08T10:00:00", measures=[("peak_speed", 0.5, MEASURED), ("only_later", 1.0, MEASURED)])]
    rows_out = compare(rows)["groups"][0]["rows"]
    assert [r["key"] for r in rows_out] == ["score", "peak_speed", "only_later"]
    speed = rows_out[1]
    assert speed["better"] is None and speed["change"][1] == {"absolute": 0.1, "percent": 25.0}
    # A measure that one recording lacks is shown as missing there, not dropped.
    assert rows_out[2]["values"] == [None, {"value": 1.0, "unit": "m/s", "status": MEASURED, "reasons": []}]


def test_counts_reported_by_the_test_are_compared_too():
    counts = lambda n: {"pegs_placed": {"value": n, "unit": "pegs", "status": MEASURED, "reasons": []}}  # noqa: E731
    rows = [result("a", "2026-03-01T10:00:00", counts=counts(5.0)), result("b", "2026-03-08T10:00:00", counts=counts(9.0))]
    row = next(r for r in compare(rows)["groups"][0]["rows"] if r["key"] == "count.pegs_placed")
    assert row["label"] == "Pegs placed" and row["change"][1] == {"absolute": 4.0, "percent": 80.0}


def test_a_count_is_called_by_its_name_and_never_by_its_key():
    assert count_label("pegs_removed") == "Pegs taken out"
    # A count without a name of its own is called by its key made readable, without the unit the key ends in.
    assert count_label("waiting_before_start_s") == "Waiting before start"


def test_a_recording_without_a_recognized_test_is_named_and_left_out():
    unknown = result("x", "2026-03-01T10:00:00")
    unknown["task"] = {"task": None}
    out = compare([unknown, result("a", "2026-03-02T10:00:00")])
    assert [r["id"] for g in out["groups"] for r in g["recordings"]] == ["a"]
    assert "x" in out["notes"][0]


def test_exclusion_and_the_clinicians_own_score_travel_with_the_recording():
    row = result("a", "2026-03-01T10:00:00", review={"excluded": True, "clinician_score": {"value": 21.0, "unit": "s", "method": "stopwatch"}})
    (recording,) = compare([row])["groups"][0]["recordings"]
    assert recording["excluded"] is True and recording["clinician_score"]["value"] == 21.0


def test_a_recording_left_out_by_the_clinician_is_shown_but_not_compared():
    rows = [result("a", "2026-03-01T10:00:00", score=40.0, review={"excluded": True}),
            result("b", "2026-03-08T10:00:00", score=30.0), result("c", "2026-03-15T10:00:00", score=27.0)]
    score = compare(rows)["groups"][0]["rows"][0]
    # The excluded first recording still shows its value, and the next one becomes the starting point.
    assert score["values"][0]["value"] == 40.0 and score["base"] == 1
    assert score["change"] == [None, None, {"absolute": -3.0, "percent": -10.0}]


TABLE = {"key": "table", "label": "Table", "status": UNRELIABLE, "affects_score": True,
         "text": "The flat surface taken for the table is not one the hand worked on, so it may be a wall or the floor."}


def test_a_score_is_trusted_no_further_than_the_checks_that_bear_on_it():
    tracking = {"key": "hand", "label": "Hand tracking", "status": ESTIMATED, "affects_score": False, "text": "Tracked for 80% of the test."}
    rows = [result("a", "2026-03-01T10:00:00", score=24.05), result("b", "2026-03-08T10:00:00", score=20.0, checks=[TABLE, tracking])]
    score = compare(rows)["groups"][0]["rows"][0]
    # The detector read 20 s; the table check says that reading may be wrong, so it is not compared.
    assert score["values"][1]["status"] == UNRELIABLE and score["values"][1]["value"] == 20.0
    assert score["values"][1]["reasons"] == [TABLE["text"]]  # a check that does not bear on the score is not among them
    assert score["change"] == [None, None]
    # A check that found something less grave leaves the score comparable, as an estimate.
    rows[1]["quality"]["items"] = [{**TABLE, "status": ESTIMATED}]
    score = compare(rows)["groups"][0]["rows"][0]
    assert score["values"][1]["status"] == ESTIMATED and score["change"][1] == {"absolute": -4.05, "percent": -16.8}


def test_a_request_among_the_checks_on_a_score_is_given_as_a_fact():
    check = {"key": "task_check", "label": "Test", "status": ESTIMATED, "affects_score": True, "asks": True,
             "text": "The hand at the pegs was recognized as the left one at 3 events. Please check whether both hands were used."}
    side = {"key": "table", "label": "Table", "status": UNRELIABLE, "affects_score": True, "asks": True,
            "text": f"{TABLE['text']} Check that the cameras see the table top."}
    rows = [result("a", "2026-03-01T10:00:00", score=24.05), result("b", "2026-03-08T10:00:00", score=20.0, checks=[check, side])]
    score = compare(rows)["groups"][0]["rows"][0]
    # Read beside other recordings, and in the note, a reason keeps no instruction. The check that makes the score
    # unreliable comes first, as the one reason the app shows with an unreliable value.
    assert score["values"][1]["reasons"] == [
        f"{TABLE['text']} The software asked for a check that the cameras see the table top.",
        "The hand at the pegs was recognized as the left one at 3 events. The software asked for a check of whether both hands were used."]


def test_an_item_says_a_reason_again_when_it_is_that_reason_followed_by_its_request():
    why = "Two people's hands worked at the board; the larger was taken as the patient's."
    assert says_again({"text": f"{why} Please check who did the test."}, why)
    assert says_again({"text": f"{why} Check that the cameras see the table top."}, why)
    # Something more than its request after the reason, a reason that only begins the sentence, or no request at all.
    assert not says_again({"text": f"{why} The board moved. Please check who did the test."}, why)
    assert not says_again({"text": f"{why} Please check who did the test."}, "Two people's hands worked at the board;")
    assert not says_again({"text": why}, why)
    # A reason that a compared score shares with a check is listed once, with the check.
    who = {"key": "task_check", "label": "Test", "status": ESTIMATED, "affects_score": True, "asks": True, "text": f"{why} Please check who did the test."}
    rows = [result("a", "2026-03-01T10:00:00", score=24.05), result("b", "2026-03-08T10:00:00", score=20.0, checks=[who])]
    rows[1]["task"]["outcome"]["reasons"] = ["The start is taken from the first reach toward the board.", why]
    assert compare(rows)["groups"][0]["rows"][0]["values"][1]["reasons"] == [
        "The start is taken from the first reach toward the board.", f"{why} The software asked for a check of who did the test."]


def test_what_makes_a_score_as_doubtful_as_it_is_comes_first():
    start = "The start is taken from the first reach toward the board."
    moved = {"key": "task_note", "label": "Test", "status": ESTIMATED, "affects_score": True, "text": "The board was moved at 12 s."}
    rows = [result("a", "2026-03-01T10:00:00", score=24.05), result("b", "2026-03-08T10:00:00", score=20.0, status=ESTIMATED, checks=[moved, TABLE])]
    rows[1]["task"]["outcome"]["reasons"] = [start]
    # A check worse than the reading of the test comes before its reasons; one no worse, after them.
    assert compare(rows)["groups"][0]["rows"][0]["values"][1]["reasons"] == [TABLE["text"], start, moved["text"]]
    # A reason the detector put first, as what makes the score unreliable, keeps its place where a check repeats it.
    unsure = "The cameras could not tell when the hand brought the last peg to the dish."
    asked = {"key": "task_check", "label": "Test", "status": ESTIMATED, "affects_score": True, "asks": True,
             "text": f"{unsure} Please check that the last peg was back then."}
    rows[1]["task"]["outcome"].update(status=UNRELIABLE, reasons=[unsure, start])
    rows[1]["quality"]["items"] = [moved, asked]
    assert compare(rows)["groups"][0]["rows"][0]["values"][1]["reasons"] == [
        f"{unsure} The software asked for a check that the last peg was back then.", start, moved["text"]]


def test_with_one_camera_what_it_costs_is_said_once_by_the_cameras_item():
    alone = {"key": "cameras", "label": "Cameras", "status": ESTIMATED, "affects_score": True,
             "text": "Only one camera was recorded. Hand positions come from its depth sensor alone and are less exact."}
    start = "The hand was at the pegs for 0.7 s before it took the first peg away."
    seen_once = "Only one camera saw the hand at the dish when the test started and ended, so that could not be checked against a second view."
    on_board = "Only one camera saw the board, so no peg event could be confirmed by a second view."
    placed = {"pegs_placed": count(9.0, "pegs", ESTIMATED, on_board)}
    rows = [result("a", "2026-03-01T10:00:00", score=24.05),
            result("b", "2026-03-08T10:00:00", score=20.0, status=ESTIMATED, checks=[alone], counts=placed, cameras=1)]
    rows[1]["task"]["outcome"]["reasons"] = [start, seen_once]
    out = compare(rows)["groups"][0]["rows"]
    assert out[0]["values"][1]["status"] == ESTIMATED and out[0]["values"][1]["reasons"] == [start, alone["text"]]
    # A score that is an estimate only because of the single camera still says why.
    rows[1]["task"]["outcome"]["reasons"] = [seen_once]
    assert compare(rows)["groups"][0]["rows"][0]["values"][1]["reasons"] == [alone["text"]]
    # A count is not given the checks, and keeps its own reason.
    assert next(row for row in out if row["key"] == "count.pegs_placed")["values"][1]["reasons"] == [on_board]
    # With two cameras, what one of them alone saw is a reason of its own, whatever the cameras item says.
    rough = {**alone, "text": "The two cameras agree only roughly on where the hand is."}
    rows[1] = result("b", "2026-03-08T10:00:00", score=20.0, status=ESTIMATED, checks=[rough])
    rows[1]["task"]["outcome"]["reasons"] = [seen_once]
    assert compare(rows)["groups"][0]["rows"][0]["values"][1]["reasons"] == [seen_once, rough["text"]]


def test_scores_defined_differently_are_not_compared_and_the_comparison_says_why():
    rows = [result("a", "2026-03-01T10:00:00", task="BBT", score=47.0, unit="blocks", label="Blocks in 60 s"),
            result("b", "2026-03-08T10:00:00", task="BBT", score=26.0, unit="blocks", label="Blocks in 30 s"),
            result("c", "2026-03-15T10:00:00", task="BBT", score=50.0, unit="blocks", label="Blocks in 60 s")]
    out = compare(rows)
    assert [(g["outcome_label"], [r["id"] for r in g["recordings"]]) for g in out["groups"]] == [("Blocks in 60 s", ["a", "c"]),
                                                                                                ("Blocks in 30 s", ["b"])]
    # Each score keeps its own name, and only those counted the same way are compared.
    assert [g["rows"][0]["label"] for g in out["groups"]] == ["Blocks in 60 s", "Blocks in 30 s"]
    assert out["groups"][0]["rows"][0]["change"] == [None, {"absolute": 3.0, "percent": 6.4}]
    assert out["notes"] == ['Box and Blocks Test, right hand: the score is "Blocks in 60 s" in some recordings and "Blocks in 30 s" in '
                            "others. These are different scores, so each recording is compared only with those scored the same way."]


def test_a_measure_taken_from_another_point_of_the_hand_is_not_compared():
    rows = [result("a", "2026-03-01T10:00:00", measures=[("peak_speed", 0.62, MEASURED, "wrist")]),
            result("b", "2026-03-08T10:00:00", measures=[("peak_speed", 0.75, ESTIMATED, "center of the palm")]),
            result("c", "2026-03-15T10:00:00", measures=[("peak_speed", 0.66, MEASURED, "wrist")])]
    out = compare(rows)
    speed = next(row for row in out["groups"][0]["rows"] if row["key"] == "peak_speed")
    assert speed["points"] == ["wrist", "center of the palm", "wrist"]
    assert speed["change"][1] is None and speed["change"][2] == {"absolute": 0.04, "percent": 6.5}
    assert out["notes"] == ["Movement measures were taken from the wrist in a, c; from the center of the palm in b. The two points move "
                            "differently, so measures taken from one are not compared with measures taken from the other."]
    # Two values taken from the palm are compared with each other.
    palm = [result(name, day, measures=[("peak_speed", number, ESTIMATED, "center of the palm")])
            for name, day, number in (("a", "2026-03-01T10:00:00", 0.70), ("b", "2026-03-08T10:00:00", 0.77))]
    speed = next(row for row in compare(palm)["groups"][0]["rows"] if row["key"] == "peak_speed")
    assert speed["change"][1] == {"absolute": 0.07, "percent": 10.0}


def test_the_functional_dexterity_test_is_compared_by_its_total_with_penalties_too():
    rows = [result("a", "2026-03-01T10:00:00", task="FDT", score=23.01, label="Time to turn all pegs",
                   counts={"total_with_penalties_s": count(23.01, "s"), "penalty_board_touch": count(0.0, "times")}),
            result("b", "2026-03-08T10:00:00", task="FDT", score=21.0, label="Time to turn all pegs",
                   counts={"total_with_penalties_s": count(36.0, "s"), "penalty_board_touch": count(3.0, "times")})]
    rows_out = compare(rows)["groups"][0]["rows"]
    total = next(row for row in rows_out if row["key"] == "count.total_with_penalties_s")
    # The test is scored as the time plus penalties: the total has the score's direction and is on the first screen.
    assert (total["better"], total["headline"]) == ("lower", True)
    assert total["change"][1] == {"absolute": 12.99, "percent": 56.5}
    penalty = next(row for row in rows_out if row["key"] == "count.penalty_board_touch")
    assert (penalty["better"], penalty["headline"]) == (None, False)


def test_the_clinicians_own_score_is_compared_beside_the_softwares():
    rows = [result("a", "2026-03-01T10:00:00", score=24.05, review={"clinician_score": {"value": 22.0, "unit": "s", "method": "stopwatch"}}),
            result("b", "2026-03-08T10:00:00", score=21.0, review={"clinician_score": {"value": 27.5, "unit": "s", "method": "stopwatch"}}),
            result("c", "2026-03-15T10:00:00", score=20.0)]
    score, own = compare(rows)["groups"][0]["rows"][:2]
    assert score["key"] == "score" and score["change"][1]["absolute"] == -3.05
    assert (own["key"], own["label"], own["better"], own["base"]) == ("clinician_score", "Clinician's own score", "lower", 0)
    assert own["values"][2] is None and own["change"] == [None, {"absolute": 5.5, "percent": 25.0}, None]
    # Without an own score in any recording there is no such row.
    assert "clinician_score" not in [row["key"] for row in compare(rows[2:])["groups"][0]["rows"]]


def test_counts_that_describe_the_recording_rather_than_the_patient_are_marked():
    counts = lambda carried, single: {"transfers_in_recording": count(carried, "blocks"), "single_channel": count(single, "blocks"),  # noqa: E731
                                      "fingertips_did_not_cross": count(0.0, "blocks")}
    rows = [result("a", "2026-03-01T10:00:00", task="BBT", score=47.0, unit="blocks", counts=counts(48.0, 2.0)),
            result("b", "2026-03-08T10:00:00", task="BBT", score=45.0, unit="blocks", counts=counts(95.0, 9.0))]
    marked = {row["key"]: row["diagnostic"] for row in compare(rows)["groups"][0]["rows"]}
    assert marked == {"score": False, "count.transfers_in_recording": True, "count.single_channel": True,
                      "count.fingertips_did_not_cross": False}


def test_a_measure_row_gives_what_each_recordings_value_rests_on():
    rows = [result("a", "2026-03-01T10:00:00", measures=[("opening_max_relative", 50.0, MEASURED)]),
            # A measure written without a detail, and a recording without the measure.
            result("b", "2026-03-08T10:00:00", measures=[("opening_max_relative", 48.0, MEASURED)]), result("c", "2026-03-15T10:00:00")]
    rows[0]["measures"][0]["detail"] = "The hand measured 172 mm in this recording."
    row = next(row for row in compare(rows)["groups"][0]["rows"] if row["key"] == "opening_max_relative")
    assert row["details"] == ["The hand measured 172 mm in this recording.", "", ""]
