"""The RTMPose wrapper's guards, with stand-ins for the two networks; no model files are needed."""

import numpy as np
import pytest

from ue_assess.pose.hand_models import N_KEYPOINTS, RTMPoseHands, _overlap

IMAGE = np.zeros((480, 848, 3), np.uint8)


def rtmpose(boxes, max_hands=2):
    """The wrapper with a box detector that finds ``boxes`` and a keypoint network that records the boxes it is given."""
    model = object.__new__(RTMPoseHands)
    given = []
    model._detector = lambda image: [np.array(box, dtype=float) for box in boxes]

    def keypoints(image, bboxes):
        given.append([np.asarray(box).tolist() for box in bboxes])
        # Each hand's keypoints at its box's corner, with scores above one, as the network may return.
        return np.array([np.tile(box[:2], (N_KEYPOINTS, 1)) for box in bboxes]), np.full((len(bboxes), N_KEYPOINTS), 1.3)

    model._pose = keypoints
    model._max_hands = max_hands
    return model, given


def test_no_box_means_no_hand():
    # Given no box, the keypoint network would look at the whole image and find a hand in the tabletop.
    model, given = rtmpose(boxes=[])
    assert model.detect(IMAGE, 0.0, seeds=[]) == []
    assert given == []


def test_boxes_from_the_other_model_are_tried_where_the_detector_has_none():
    own = (100.0, 100.0, 200.0, 200.0, 0.8)
    model, given = rtmpose(boxes=[own], max_hands=2)
    seeds = [np.array([110.0, 105.0, 205.0, 210.0]), np.array([500.0, 300.0, 600.0, 400.0]), np.array([700.0, 50.0, 800.0, 150.0])]
    hands = model.detect(IMAGE, 0.0, seeds)
    # The seed on the detector's own box is left out, and the list is cut at the most hands asked for.
    assert given == [[list(own[:4]), seeds[1].tolist()]]
    assert [hand.seeded for hand in hands] == [False, True]
    assert [hand.keypoints[0].tolist() for hand in hands] == [[100.0, 100.0], [500.0, 300.0]]
    assert all((hand.scores <= 1.0).all() for hand in hands)


def test_overlap_is_intersection_over_union():
    square = np.array([0.0, 0.0, 2.0, 2.0])
    assert _overlap(square, square) == 1.0
    assert _overlap(square, np.array([3.0, 3.0, 4.0, 4.0])) == 0.0
    # Shifted by half its width: shares 2 of the 6 square units the two cover.
    assert _overlap(square, np.array([1.0, 0.0, 3.0, 2.0])) == pytest.approx(1.0 / 3.0)
