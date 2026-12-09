from ai.detector import Detection, HelmetStatus
from ai.hybrid import fuse
from backend.temporal import TrackState


def test_unverified_never_becomes_rider():
    head = Detection(None, (20, 8, 32, 23), HelmetStatus.NO_HELMET, .9)
    fused, unverified = fuse([], [head], [(0, 0, 50, 100)])
    assert not fused
    assert len(unverified) == 1 and unverified[0].rider_hint


def test_fusion_recovers_and_refuses_conflict():
    p = Detection(7, (0, 0, 50, 100), HelmetStatus.UNKNOWN, .8)
    head = Detection(None, (20, 8, 32, 23), HelmetStatus.NO_HELMET, .9)
    recovered, unverified = fuse([p], [head])
    assert recovered[0].helmet_status == HelmetStatus.NO_HELMET and not unverified
    p = Detection(7, p.xyxy, HelmetStatus.HELMET, .8)
    conflict, _ = fuse([p], [head])
    assert conflict[0].helmet_status == HelmetStatus.UNKNOWN
    states = TrackState("test", .45, 2)
    for n in (1, 2):
        assert states.observe(conflict[0], n, n, n*200)[1] is None
