from ai.v4_context import (
    area,
    overlap_fraction,
    head_matches_group,
    vehicle_matches_group,
)

GROUP = (100, 100, 300, 400)


def test_valid_box():
    assert area(GROUP) == 60000


def test_invalid_box():
    assert area((100, 100, 50, 50)) == 0


def test_overlap():
    assert overlap_fraction(
        (120, 120, 160, 160), GROUP
    ) == 1.0


def test_valid_rider_head():
    assert head_matches_group(
        (150, 110, 190, 160), GROUP
    )


def test_unrelated_head():
    assert not head_matches_group(
        (400, 100, 450, 150), GROUP
    )


def test_head_too_low():
    assert not head_matches_group(
        (150, 350, 190, 390), GROUP
    )


def test_valid_motorcycle_context():
    assert vehicle_matches_group(
        (120, 240, 280, 390), GROUP
    )


def test_unrelated_vehicle():
    assert not vehicle_matches_group(
        (400, 240, 580, 390), GROUP
    )
