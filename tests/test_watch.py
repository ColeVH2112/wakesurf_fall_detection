"""watch.py in a session: everybody who rides has an alarm of their own, and nobody is taken for somebody else.

A scene is a list of (seconds, people in the picture). The picture is 1280 x 720.
"""

import math
import random

import pytest

from wakesurf_fall_detection import Detection, DetectionSession, RiderState, SessionSettings

H, W, FPS = 720, 1280, 15
RIDER, SWIMMER = (600.0, 200.0, 700.0, 400.0), (620.0, 300.0, 660.0, 330.0)


def person(box, p=0.97):
    return Detection(xyxy=tuple(map(float, box)), conf=0.8, cls="person", rider=p)


def shifted(box, dx=0.0, dy=0.0):
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def session(fps=FPS, **evidence):
    s = SessionSettings.from_config({"decision": {"logic": "evidence"}, "evidence": evidence})
    return DetectionSession(s, fps=fps, frame_height=H, frame_width=W)


def play(scene, fps=FPS, **evidence):
    sess, frames = session(fps, **evidence), []
    for seconds, people in scene:
        frames += [people] * round(seconds * fps)
    return [sess.step(i / fps, people) for i, people in enumerate(frames)]


def over(seconds, fps, people):
    """A scene in which people move. people(t) is who is in the picture t seconds into it."""
    return [(1 / fps, people(i / fps)) for i in range(round(seconds * fps))]


def alarms(scene, fps=FPS, **evidence):
    return [e.t for s in play(scene, fps, **evidence) for e in s.events if e.kind == "rider_down"]


def fall(t, fps=FPS):
    """The alarm of a fall at t: 0.7 s later, give or take the frames."""
    return pytest.approx(t + 0.7, abs=0.1 + 1 / fps)


# ------------------------------------------------------------------ other people who look like riders

OTHERS = {
    "stern": [(620, 420, 780, 718)],
    "stern, feet visible for a second": [(620, 420, 780, 705)],
    "stern, feet visible": [(900, 420, 1060, 700)],
    "beside the rider": [(720, 210, 820, 410)],
    "as big, elsewhere": [(150, 200, 250, 400)],
    "twice as big": [(950, 150, 1150, 550)],
    "another boat": [(1100, 180, 1120, 230)],
    "three of them": [(720, 210, 820, 410), (150, 200, 250, 400), (900, 420, 1060, 700)],
}


@pytest.mark.parametrize("fps", [2, 3, 5, FPS, 30])
@pytest.mark.parametrize("who", OTHERS)
@pytest.mark.parametrize("p", [0.55, 0.97])
def test_nobody_else_can_hide_a_fall(who, p, fps):
    # They are there first and stay, the rider is up from 4 to 9 s and then in the water.
    then = [person(b, p) for b in OTHERS[who]]
    first = [person((*b[:3], 718), p) if "second" in who else person(b, p) for b in OTHERS[who]]
    for down in (person(SWIMMER, 0.02), None):
        scene = [(1, then), (3, first), (5, [person(RIDER), *first]), (4, [*([down] if down else []), *first])]
        assert alarms(scene, fps) == [fall(9, fps)]


@pytest.mark.parametrize("fps", [3, FPS])
@pytest.mark.parametrize("closest", [15, 30, 60])
def test_somebody_who_crossed_the_rider_cannot_hide_a_fall(closest, fps):
    # They come over from the right within 2 s until the boxes overlap, stay for 2 s and go back.
    n = 2 * fps
    way = [closest + (260 - closest) * i / n for i in range(n)]
    path = [*reversed(way), *[closest] * n, *way]
    scene = [(2, [person(RIDER), person(shifted(RIDER, 260))]),
             *[(1 / fps, [person(RIDER), person(shifted(RIDER, x))]) for x in path], (4, [person(shifted(RIDER, 260))])]
    assert alarms(scene, fps) == [fall(8, fps)]


@pytest.mark.parametrize("fps", [3, FPS])
def test_somebody_in_front_of_the_rider_cannot_hide_a_fall(fps):
    # They come over from the right and are still there, half over the rider, when the rider falls.
    n = 2 * fps
    way = [(1 / fps, [person(RIDER), person(shifted(RIDER, 260 - 230 * i / n))]) for i in range(n)]
    beside = person(shifted(RIDER, 30))
    assert alarms([(2, [person(RIDER)]), *way, (1, [person(RIDER), beside]), (4, [beside])], fps) == [fall(5, fps)]


def test_somebody_who_appears_where_the_rider_was_long_ago_cannot_hide_a_fall():
    way = [(1 / FPS, [person(shifted(RIDER, 30 * i))]) for i in range(FPS)]
    scene = [(2, [person(RIDER)]), *way, (2, [person(shifted(RIDER, 450))]), (4, [person(RIDER)])]
    assert alarms(scene) == [fall(5)]


def test_somebody_far_away_who_may_be_up_does_not_slow_the_alarm_down():
    assert alarms([(3, [person(RIDER)]), (4, [person((1100, 180, 1200, 380), 0.45)])]) == [fall(3)]


@pytest.mark.parametrize("fps", [3, FPS])
@pytest.mark.parametrize("before, after", [
    ((720, 210, 820, 410), (720, 210, 820, 410)),  # beside the rider
    ((640, 560, 780, 718), (640, 430, 780, 718)),  # sits at the stern, right below the rider
])
def test_somebody_who_stands_up_as_the_rider_falls_cannot_hide_it(before, after, fps):
    scene = [(5, [person(RIDER), person(before, 0.1)]), (4, [person(after, 0.9)])]
    assert alarms(scene, fps) == [fall(5, fps)]


@pytest.mark.parametrize("fps", [3, FPS])
@pytest.mark.parametrize("box", [(560, 330, 590, 390), (720, 60, 920, 600), (300, 430, 480, 718)])
def test_somebody_who_comes_into_the_picture_as_the_rider_falls_cannot_hide_it(box, fps):
    # Far smaller, far bigger, and at the stern out of the rider's way.
    assert alarms([(5, [person(RIDER)]), (4, [person(box)])], fps) == [fall(5, fps)]


def test_random_people_who_keep_to_themselves_never_hide_a_fall():
    rng = random.Random(4)
    for _ in range(120):
        fps, places = rng.choice((5, FPS)), []
        for x in rng.sample(range(5), rng.randint(0, 4)):  # one column of the picture each, the rider has the middle
            h = rng.uniform(40, 330)
            x, y = 65 + 200 * x + 350 * (x > 1), rng.uniform(h, 760)
            places.append(((x, y - h, x + h * rng.uniform(0.3, 0.5), min(y, 719.0)), rng.choice((0.05, 0.3, 0.6, 0.9, 0.98))))
        size, end = rng.uniform(80, 260), rng.uniform(4, 8)
        ride, y = [], rng.uniform(size + 20, 600)
        for i in range(round((end + 4) * fps)):
            y = min(max(y + rng.gauss(0, 0.05) * size, size + 20), 600)
            up = person((620, y - size, 620 + size * 0.45, y), rng.uniform(0.8, 0.99))
            boxes = [up] if i < end * fps and rng.random() > 0.05 else []
            ride.append((1 / fps, boxes + [
                person(shifted(b, rng.gauss(0, 2), rng.gauss(0, 2)), p) for b, p in places if rng.random() > 0.05]))
        got = [t for t in alarms(ride, fps) if t > end - 0.3]
        assert got and got[0] <= end + 1.4, (fps, places, size, end, got)


# ------------------------------------------------------------------ who is who when somebody moves

# Somebody beside the rider who looks a little like one: never watched, but good enough to
# keep the clock of a fallen rider quiet if they are taken for them.
BESIDE = (740, 210, 820, 410)


@pytest.mark.parametrize("fps", [3, 5, FPS, 30])
@pytest.mark.parametrize("dx", [-50, 50, 90])
def test_a_camera_that_jerks_at_the_fall_does_not_mix_people_up(dx, fps):
    scene = [(6, [person(RIDER), person(BESIDE, 0.55)]), (5, [person(shifted(BESIDE, dx), 0.55)])]
    assert alarms(scene, fps) == [fall(6, fps)]


@pytest.mark.parametrize("fps", [3, 5, FPS])
def test_somebody_who_walks_about_beside_the_rider_cannot_hide_a_fall(fps):
    # One box width beside the rider up to four, and back.
    def beside(t):
        return person(shifted(RIDER, 100 + abs(200 * t % 600 - 300)), 0.55)

    scene = over(10, fps, lambda t: ([person(RIDER)] if t < 6 - 1e-9 else []) + [beside(t)])
    assert alarms(scene, fps) == [fall(6, fps)]


@pytest.mark.parametrize("fps", [10, FPS, 30])
def test_somebody_who_walks_through_the_place_of_a_fallen_rider_cannot_hide_the_fall(fps):
    scene = over(10, fps, lambda t: ([person(RIDER)] if t < 6 - 1e-9 else []) + [
        person(shifted(RIDER, 200 * (min(t, 7.5) - 6.4)), 0.55)])
    assert alarms(scene, fps) == [fall(6, fps)]


@pytest.mark.parametrize("fps", [5, FPS, 30])
@pytest.mark.parametrize("before", [0, 1, 3])
def test_somebody_who_is_lost_for_a_frame_is_not_the_falling_rider(before, fps):
    # They sit beside the rider, look like one from 4 s on, and have no box in one of the frames after the fall.
    seat, falling = (840, 210, 930, 400), person((600, 280, 700, 400), 0.3)
    other, down = person(seat, 0.7), person(SWIMMER, 0.03)
    scene = [(4, [person(RIDER), person(seat, 0.05)]), (2, [person(RIDER), other]), (before / fps, [falling, other]),
             (1 / fps, [falling]), (1 / fps, [falling, other]), (4, [down, other])]
    # The falling rider's score is not 0, so their doubt runs up a little slower.
    assert alarms(scene, fps) == [pytest.approx(6.8 + (before + 2) * 0.4 / fps, abs=0.1 + 1 / fps)]


def test_somebody_new_who_is_lost_for_a_frame_at_the_fall_cannot_hide_it():
    beside = person(BESIDE, 0.55)
    scene = [(4, [person(RIDER)]), (0.4, [person(RIDER), beside]), (1 / FPS, []), (4, [beside])]
    assert alarms(scene) == [fall(4.4)]


@pytest.mark.parametrize("hidden", [0.8, 1.2, 5])
def test_somebody_who_was_out_of_sight_when_the_rider_fell_cannot_hide_it(hidden):
    beside = person(shifted(RIDER, 190), 0.55)
    scene = [(3, [person(RIDER), beside]), (hidden, [person(RIDER)]), (0.2, []), (5, [beside])]
    assert alarms(scene) == [fall(3 + hidden)]


@pytest.mark.parametrize("fps", [3, 5, FPS])
@pytest.mark.parametrize("p", [0.4, 0.45])
def test_somebody_the_rider_check_is_unsure_about_does_not_slow_the_alarm_down(p, fps):
    # Beside the rider and just as sure to ride until then, or in front of the rider's legs.
    beside, legs = shifted(RIDER, 190), (610, 295, 680, 400)
    assert alarms([(6, [person(RIDER), person(beside)]), (1, [person(beside, p)])], fps)[0] == fall(6, fps)
    assert alarms([(6, [person(RIDER), person(legs, p)]), (5, [person(legs, p)])], fps) == [fall(6, fps)]


@pytest.mark.parametrize("fps", [3, 5, FPS])
def test_a_rider_who_passes_in_front_of_somebody_bigger_is_still_watched(fps):
    # They swing over in 0.3 s and ride there for 6 s, inside the other one's box.
    big = person((600, 130, 800, 610), 0.55)
    scene = over(14, fps, lambda t: [big] + (
        [person((x := 500 + 170 * min(1.0, max(0.0, (t - 4) / 0.3)), 300, x + 45, 410))] if t < 10 - 1e-9 else []))
    assert alarms(scene, fps) == [fall(10, fps)]


@pytest.mark.parametrize("fps", [3, 5, FPS])
def test_somebody_with_two_boxes_beside_the_rider_cannot_hide_a_fall(fps):
    # Whole and from the waist up, a little more than a body length away.
    whole, half = person((840, 200, 940, 400)), person((840, 200, 940, 300))
    assert alarms([(6, [person(RIDER), whole, half]), (4, [whole, half])], fps) == [fall(6, fps)]


@pytest.mark.parametrize("fps", [3, 5, FPS])
def test_a_rider_who_moves_beside_somebody_seated_keeps_their_box(fps):
    seated = person((720, 300, 800, 410), 0.1)
    there = [person(shifted(RIDER, 90, -20)), seated]
    assert alarms([(3, [person(RIDER), seated]), (3, there), (4, [seated])], fps) == [fall(6, fps)]


@pytest.mark.parametrize("fps, pace", [(3, 0.7), (5, 1.0), (FPS, 2.1), (30, 2.1)])
def test_a_rider_may_carve_over_a_place_that_somebody_has_left(fps, pace):
    # They left 2 s ago. With few frames per second a rider who crosses their place faster
    # than this can lose the box to them, which is a false alarm.
    for dx in (100, 150, 200):
        gone = person(shifted(RIDER, dx), 0.55)
        scene = [(3, [person(RIDER), gone]), (2, [person(RIDER)]),
                 *over(4, fps, lambda t: [person(shifted(RIDER, 150 - 150 * math.cos(pace * t)))])]
        assert alarms(scene, fps) == []


def test_a_rider_who_comes_back_is_not_taken_for_somebody_who_left_long_ago():
    # They stood close behind the rider. The picture jumps for a moment and the rider is nearly where they were.
    behind = person(shifted(RIDER, 45), 0.55)
    scene = [(3, [person(RIDER), behind]), (2, [person(RIDER)]), (0.2, [person(shifted(RIDER, 120))]),
             (3, [person(shifted(RIDER, 25))]), (4, [])]
    assert alarms(scene) == [fall(8.2)]


def test_a_box_near_the_swimmer_but_far_from_the_ride_is_somebody_else():
    # The fallen rider keeps a box and drifts off. Then somebody appears in reach of that box only.
    drift = [(1 / FPS, [person(shifted(RIDER, 30 * i), 0.1)]) for i in range(1, 7)]
    far = person(shifted(RIDER, 460), 0.55)
    assert alarms([(4, [person(RIDER)]), *drift, (4, [far])]) == [pytest.approx(4.8, abs=0.15)]


def test_a_rider_is_looked_for_further_away_than_anybody_else():
    # Both are out of sight for a moment, and the rider is back closer to the other one's place.
    other = person(shifted(RIDER, 400), 0.55)
    scene = [(3, [person(RIDER), other]), (0.3, []), (3, [person(shifted(RIDER, 230))]), (4, [])]
    assert alarms(scene) == [fall(6.3)]


@pytest.mark.parametrize("fps", [5, FPS])
def test_a_quick_step_toward_somebody_who_cannot_be_seen_does_not_lose_the_rider(fps):
    # They have been out of sight for 2 s, or they were sitting and the rider is in front of them now.
    for before in ([(2, [person(RIDER), person(shifted(RIDER, 230), 0.55)]), (2, [person(RIDER)])],
                   [(4, [person(RIDER), person((800, 300, 900, 410), 0.1)])]):
        scene = [*before, (3, [person(shifted(RIDER, 130))]), (4, [])]
        assert alarms(scene, fps) == [fall(7, fps)]


def test_a_camera_that_was_out_does_not_widen_the_search():
    # Out for 10 s, and the rider falls meanwhile. Somebody else stands four body lengths away.
    sess, far = session(), person((1180, 200, 1280, 400), 0.9)
    events = [e for i in range(3 * FPS) for e in sess.step(i / FPS, [person(RIDER)]).events]
    events += [e for i in range(2 * FPS) for e in sess.step(13 + i / FPS, [far]).events]
    assert [e.t for e in events if e.kind == "rider_down"] == [pytest.approx(13.2, abs=0.2)]


# ------------------------------------------------------------------ the stern


def test_somebody_cut_off_at_the_bottom_is_not_watched_at_once():
    # The next rider on the swim platform, board in hand: looks like a rider, cut off by the picture.
    platform, unsure = person((560, 420, 700, 716)), person((560, 420, 700, 716), 0.75)
    for scene in ([(3, [platform])], [(20, [unsure])], [(2, [platform]), (2, [unsure])] * 5):
        steps = play(scene)
        assert steps[-1].state == RiderState.IDLE and not any(s.events for s in steps)
    # The same person clear of the bottom edge arms the alarm, and so does everybody with the edge rules off.
    assert play([(3, [person((560, 400, 700, 696))])])[-1].state == RiderState.RIDING
    assert play([(3, [platform])], edge_margin=0.0)[-1].state == RiderState.RIDING


@pytest.mark.parametrize("fps", [3, 5, FPS])
def test_a_rider_who_is_always_cut_off_is_watched_after_a_few_seconds(fps):
    # The camera points too high.
    rider = person((560, 420, 700, 718))
    assert alarms([(5, [rider]), (4, [])], fps) == [fall(5, fps)]
    assert alarms([(5, [rider]), (4, [])], fps, steady_s=6.0) == []
    ended = [e.t for s in play([(5, [rider]), (9, [])], fps) for e in s.events if e.kind == "recovery_complete"]
    assert ended == [pytest.approx(5 + 6, abs=0.1 + 1 / fps)]  # counted from the last riding, as for anybody


@pytest.mark.parametrize("fps", [3, 5, 8, FPS])
def test_a_cut_off_rider_who_carves_is_watched_too(fps):
    # A body length per second from side to side.
    scene = over(10, fps, lambda t: [person(shifted((600, 470, 700, 718), 130 * math.sin(1.9 * t)))])
    assert alarms([*scene, (4, [])], fps) == [fall(10, fps)]


def test_a_cut_off_rider_is_watched_as_soon_when_the_frames_come_in_packets():
    # Five frames within 20 ms, then nothing for a third of a second.
    sess, times = session(), [k / 3 + 0.005 * i for k in range(30) for i in range(5)]
    cut = person((560, 420, 700, 718))
    started = [e.t for t in times for e in sess.step(t, [cut]).events if e.kind == "riding_started"]
    assert started == [pytest.approx(3.0 + 0.8, abs=0.4)]


def test_somebody_who_stood_at_the_stern_during_the_ride_is_not_watched_after_the_fall():
    stern = (560, 420, 700, 716)
    scene = [(8, [person(shifted(RIDER, 300)), person(stern, 0.9)]), (4, [person(stern, 0.7)]), (4, [])]
    assert alarms(scene) == [fall(8)]


def test_person_cut_off_at_the_bottom_can_keep_a_ride_going():
    # A camera that zooms in on the rider cuts the legs off.
    whole, cut = person((560, 300, 700, 690)), person((540, 250, 740, 720))
    steps = play([(2, [whole]), (5, [cut])])
    assert steps[-1].state == RiderState.RIDING and steps[-1].primary.xyxy == cut.xyxy
    assert steps[-1].features.edge_gap == pytest.approx(250 / 720)  # the bottom is not an edge to swing out of
    assert not any(e.kind == "rider_down" for s in steps for e in s.events)


def test_the_next_rider_at_the_stern_cannot_hide_a_fall():
    # Board in hand, cut off by the bottom edge and in reach of the rider: much bigger, of
    # the rider's own size, or slowly standing up in between.
    ride, swimmer = person(RIDER), person(SWIMMER, 0.02)

    def stern(height):
        return person((620, 718 - height, 800, 718))

    rising = [(1 / FPS, [stern(250.0 + 14.0 * k)]) for k in range(10)]
    for before, after in [
        ([], [(4, [stern(388)])]),  # stands up at the moment of the fall
        ([], [*rising, (4, [stern(388)])]),  # slowly
        ([(4, [stern(388)])], [(4, [stern(388)])]),  # 4 s earlier
        ([*rising, (3, [stern(388)])], [(4, [stern(388)])]),
        ([(4, [stern(200)])], [(4, [stern(200)])]),
        ([(4, [stern(290)])], [(4, [stern(290)])]),
    ]:
        t = 6.0 - sum(d for d, _ in before)
        scene = [(t, [ride]), *[(d, [ride, *who]) for d, who in before], *[(d, [swimmer, *who]) for d, who in after]]
        assert alarms(scene) == [fall(6)]


@pytest.mark.parametrize("rider, top, bottom", [
    (RIDER, 330, 712), (RIDER, 330, 662), ((600, 420, 700, 620), 510, 706)])
@pytest.mark.parametrize("flicker", [0, 1, 5, 9, 14])
def test_a_box_at_the_stern_that_wavers_cannot_hide_a_fall(rider, top, bottom, flicker):
    # For one frame the detector sees the feet of the person at the stern in the picture.
    ride, swimmer = person(rider), person(SWIMMER, 0.02)
    stern, whole = person((640, top, 815, 718)), person((640, top, 815, bottom))
    one = 1 / FPS
    scene = [(2, [ride]), (2, [ride, stern]), *[(one, [swimmer, stern])] * flicker, (one, [swimmer, whole]),
             (4, [swimmer, stern])]
    assert alarms(scene) == [fall(4)]


@pytest.mark.parametrize("fps", [3, FPS])
@pytest.mark.parametrize("rider, stern, together", [
    ((600, 330, 740, 640), (610, 400, 760, 718), 0.4),  # the rider right behind them: half of the boxes is the same
    ((600, 330, 740, 640), (610, 400, 760, 718), 3),
    ((600, 330, 740, 640), (610, 400, 760, 705), 0.4),  # with the feet just in the picture
    ((600, 330, 740, 640), (610, 400, 760, 705), 3),
    ((600, 350, 740, 650), (640, 430, 800, 718), 0),  # a third of the boxes: may even stand up as the rider falls
    ((600, 350, 740, 650), (640, 430, 800, 718), 0.4),
    ((600, 350, 740, 650), (640, 430, 800, 718), 3),
])
def test_somebody_at_the_stern_in_front_of_the_rider_cannot_hide_a_fall(rider, stern, together, fps):
    scene = [(3, [person(rider)]), (together, [person(rider), person(stern)]), (4, [person(stern)])]
    assert alarms(scene, fps) == [fall(3 + round(together * fps) / fps, fps)]


def test_the_stern_is_out_of_reach_for_a_rider_who_was_near_it_or_out_of_sight():
    # The rider's feet were half a body length above the bottom edge.
    near, stern = person((600, 420, 700, 620)), person((620, 518, 760, 718))
    assert alarms([(3, [near]), (1, [near, stern]), (4, [stern])]) == [fall(4)]
    # The camera drops out for 4 s. The rider falls meanwhile and somebody stands at the stern.
    s, stern = session(), person((620, 428, 760, 718))
    events = [e for i in range(3 * FPS) for e in s.step(i / FPS, [person(RIDER)]).events]
    events += [e for i in range(3 * FPS) for e in s.step(7.0 + i / FPS, [person(SWIMMER, 0.02), stern]).events]
    assert [e.t for e in events if e.kind == "rider_down"] == [pytest.approx(7.3, abs=0.3)]


def test_somebody_near_the_bottom_edge_is_not_watched_beside_a_rider():
    near = person((900, 420, 1060, 700))
    assert alarms([(2, [person(RIDER)]), (3, [person(RIDER), near]), (3, [person(RIDER)])]) == []
    # With nobody else up they are: this could be the rider.
    assert alarms([(3, [near]), (3, [])]) == [fall(3)]


def test_the_next_rider_does_not_arm_the_alarm_right_after_a_fall():
    steps = play([(3, [person(RIDER)]), (2, []), (3, [person((620, 428, 760, 718))]), (3, [])])
    assert [e.kind for s in steps for e in s.events if e.kind in ("riding_started", "rider_down")] == [
        "riding_started", "rider_down"]


def test_a_rider_cut_off_at_the_bottom_is_picked_up_again_after_an_alert():
    whole, cut = person((560, 300, 700, 690)), person((560, 330, 700, 718))
    for again in (cut, person((760, 330, 900, 718))):  # hidden for a moment, then up again, there or elsewhere
        assert alarms([(2, [whole]), (2, [cut]), (1.5, []), (1.2, [again]), (3, [])]) == [fall(4), fall(6.7)]


# ------------------------------------------------------------------ one rider, odd boxes


@pytest.mark.parametrize("fps", [3, FPS])
@pytest.mark.parametrize("rider, odd", [
    ((600, 340, 700, 540), [(600, 340, 700, 420)]),  # from the waist up, in one frame
    ((600, 340, 700, 540), [(600, 340, 700, 460)]),
    ((600, 490, 700, 690), [(600, 490, 700, 590)]),  # near the bottom edge
    ((560, 330, 700, 718), [(560, 330, 700, 540)]),  # cut off by it
    ((500, 0, 680, 400), [(520, 0, 650, 110)]),  # the head out of the picture
    ((600, 340, 700, 540), [(600, 340, 700, 540), (600, 340, 700, 430)]),  # both boxes
    ((600, 340, 700, 540), [(600, 340, 700, 540), (420, 200, 900, 640)]),  # and a giant one
    ((600, 340, 700, 540), []),
])
def test_an_odd_box_does_not_lose_the_rider(rider, odd, fps):
    whole = (560, 300, 700, 690) if rider[3] == 718 else rider  # somebody cut off is watched only after a while
    scene = [(2, [person(whole)]), (1, [person(rider)]), (1 / fps, [person(b, 0.9) for b in odd]),
             (5, [person(rider)]), (4, [])]
    # A rider whose head is out of the picture gets more time to come back.
    assert alarms(scene, fps) == [fall(8 + (1.3 if rider[1] == 0 else 0), fps)]


@pytest.mark.parametrize("fps", [2, 3, 5, FPS])
def test_a_picture_that_jumps_by_a_body_length_does_not_lose_the_rider(fps):
    high = (600, 300, 680, 460)
    assert alarms([(3, [person(high)]), (3, [person(shifted(high, 0, 160))]), (4, [person(high)])], fps) == []


def test_a_shaking_camera_does_not_lose_a_rider_near_the_bottom_edge():
    # The picture jumps by a third of the rider's height, and the board leaves it every other frame.
    high, low = person((290, 135, 560, 590)), person((310, 260, 580, 716))
    scene = [(2, [high]), *[(1 / FPS, [low]), (1 / FPS, [high])] * FPS, (3, [low]), (3, [])]
    assert alarms(scene) == [fall(7)]


@pytest.mark.parametrize("down", [0, 6, 12, 25])
def test_a_rider_near_the_bottom_edge_may_move_and_come_down_a_little(down):
    # A slow computer: a body length per second sideways, and the feet reach the bottom zone on the way.
    def carve(t):
        box = shifted((300, 480, 390, 690), 190 * min(max(0, t - 3), 3), down if t > 3.1 else 0)
        return [person(box)] if t < 6 else []
    assert alarms(over(10, 5, carve), 5) == [fall(6, 5)]


def test_a_rider_near_the_bottom_edge_may_move_sideways():
    # A few frames per second, a camera that zooms in: the next box does not overlap the last one.
    left, right = (300, 420, 420, 690), (440, 440, 560, 718)
    assert alarms([(3, [person(left)]), *[(1 / 3, [person(right)]), (1 / 3, [person(left)])] * 9, (4, [])], 3) == [fall(9, 3)]
    clear, cut = person((600, 420, 740, 705)), person((760, 430, 900, 718))  # 15 pixels above the edge, then cut off
    assert alarms([(3, [clear]), (0.2, []), (3, [cut]), (4, [])]) == [fall(6.2)]


def test_a_rider_cut_off_at_the_bottom_who_slides_sideways_is_not_lost():
    # The score is low while they cross half a body length, so the box does not overlap the last clear one.
    slide = [(1 / FPS, [person((300 - 26 * i, 440, 560 - 26 * i, 720), 0.4)]) for i in range(8)]
    scene = [(2, [person((300, 420, 600, 700))]), (1, [person((300, 440, 560, 718), 0.9)]), *slide,
             (3, [person((80, 420, 330, 720), 0.7)]), (3, [])]
    assert alarms(scene) == [fall(6.53)]


def test_a_rider_whose_head_is_out_of_the_picture_is_not_lost():
    # The camera points too low. The box shrinks to a strip at the top edge, then the legs are back.
    strips = [(1 / FPS, [person((800, 0, 850, y), 0.9)]) for y in (100, 64, 45, 40)]
    scene = [(2, [person((800, 0, 870, 160))]), *strips, (0.2, []), (4, [person((840, 0, 890, 117))]), (4, [])]
    assert alarms(scene) == [fall(6.47 + 1.3)]


def test_rider_who_moves_between_two_detections_still_counts():
    moved = person((900, 200, 1000, 400))  # 1.5 box sizes away
    steps = play([(3, [person(RIDER)]), (0.4, []), (2, [moved])])
    assert steps[-1].state == RiderState.RIDING and steps[-1].primary.xyxy == moved.xyxy
    assert not any(e.kind == "rider_down" for s in steps for e in s.events)


def test_somebody_new_in_the_one_frame_that_lost_the_rider_cannot_hide_a_fall():
    new = person((760, 220, 870, 440))
    assert alarms([(3, [person(RIDER)]), (1 / FPS, [new]), (1.4, [person(RIDER), new]), (4, [new])]) == [fall(4.47)]


@pytest.mark.parametrize("fps", [5, FPS])
@pytest.mark.parametrize("seconds", [0.2, 0.6, 3])
@pytest.mark.parametrize("then", [(700, 190, 884, 342), (680, 104, 884, 342)])
def test_two_boxes_that_turn_out_to_be_one_rider_do_not_alarm(then, seconds, fps):
    # The head and the legs get a box each for a moment, and then only the legs have one, or all of the rider.
    whole, head, legs = person((680, 104, 884, 342)), person((680, 104, 884, 260)), person((700, 190, 884, 342))
    scene = [(2, [whole]), (0.4, [head, legs]), (seconds, [person(then)]), (4, [])]
    assert alarms(scene, fps) == [fall(2.4 + seconds, fps)]


def test_a_rider_with_two_boxes_is_one_person():
    whole, legs = person((600, 200, 700, 400)), person((605, 290, 695, 400), 0.9)
    assert alarms([(3, [whole, legs]), (3, [whole]), (4, [])]) == [fall(6)]
    # The clearer of the two boxes says how well they ride.
    assert alarms([(3, [person((600, 200, 700, 400), 0.55), legs]), (4, [])]) == [fall(3)]
    # The camera points too high: one box is cut off, the other ends at the waist.
    whole, waist = person((560, 330, 700, 718)), person((562, 331, 699, 560))
    assert alarms([(6, [whole, waist]), (3, [whole]), (4, [])]) == [fall(9)]


def test_a_rider_in_pieces_during_a_hard_turn_is_one_person():
    # Real boxes: Lake Conroe at 2034.6 s, both arms out, two boards' lengths to the left in 0.4 s.
    turn = [[(742, 169, 866, 391)], [(741, 158, 851, 396)],
            [(749, 176, 854, 389), (739, 139, 810, 258), (739, 137, 787, 243)],
            [(730, 204, 876, 370), (648, 121, 821, 259), (646, 121, 824, 367)],
            [(648, 103, 854, 251), (648, 104, 861, 335), (713, 103, 853, 246)], [(666, 56, 875, 301)]]
    scene = [(3, [person(turn[0][0])]), *[(1 / FPS, [person(b) for b in boxes]) for boxes in turn],
             (3, [person(turn[-1][0])]), (4, [])]
    assert alarms(scene) == [fall(6.4)]


PIECES = {  # real boxes with their scores, frame by frame
    # Spray beside the rider passes for somebody, then half the rider does, and the next whole box is closer to that half.
    "Big Sandy Lake at 1042.3 s": [
        [(466, 254, 533, 383, 0.97), (528, 248, 557, 352, 0.79)], [(464, 257, 557, 385, 0.98)], [(458, 271, 566, 391, 0.95)],
        [(468, 267, 556, 386, 0.98)], [(470, 266, 574, 403, 0.98)], [(493, 254, 594, 404, 0.98)],
        [(504, 280, 552, 390, 0.76), (519, 246, 595, 344, 0.69)],
        [(509, 275, 561, 385, 0.89), (514, 234, 596, 387, 0.99), (532, 235, 597, 355, 0.94)],
        [(524, 212, 611, 375, 0.98)], [(528, 208, 610, 369, 0.98)]],
    # The legs and the upper body in one frame, whole boxes and the upper half after that.
    "Alexandria at 16.9 s": [
        [(366.4, 155.0, 516.5, 430.6, 0.98)], [(382.6, 271.3, 484.9, 425.2, 0.98), (399.7, 146.6, 538.4, 225.6, 0.93)],
        [(390.3, 143.0, 547.7, 352.9, 0.98)], [(399.0, 131.2, 559.7, 344.0, 0.98)],
        [(404.3, 120.4, 563.7, 336.8, 0.98), (407.6, 120.8, 562.2, 271.0, 0.98)], [(408.3, 110.1, 547.5, 305.8, 0.98)],
        [(410.7, 104.7, 534.1, 291.6, 0.98), (408.5, 104.3, 545.1, 363.2, 0.98)], [(411.8, 98.3, 539.6, 342.5, 0.98)],
        [(410.5, 89.8, 530.2, 346.0, 0.98)]],
}


@pytest.mark.parametrize("where", PIECES)
def test_a_piece_of_the_rider_does_not_take_over(where):
    ride = [[person(b[:4], b[4]) for b in boxes] for boxes in PIECES[where]]
    scene = [(3, ride[0][:1]), *[(1 / FPS, boxes) for boxes in ride], (3, ride[-1]), (4, [])]
    assert alarms(scene) == [fall(6 + len(ride) / FPS)]


@pytest.mark.parametrize("fps", [FPS, 30])
def test_somebody_who_comes_across_is_not_a_piece_of_the_rider(fps):
    # They come into view beside the rider 0.2 s before the fall and are in front of them as they go under.
    def cross(t):
        x = max(620, 730 - 300 * max(0, t - 4.8))
        rider = [person(RIDER)] if t < 5 else [person((600, 210, 700, 400), 0.3)] if t < 5.4 else []
        return [*rider, *([person((x, 180, x + 70, 290), 0.7)] if t >= 4.8 else [])]
    assert alarms(over(10, fps, cross), fps)[:1] == [pytest.approx(5.7 + 0.4 * 0.4, abs=0.1 + 1 / fps)]


@pytest.mark.parametrize("fps", [FPS, 30])
def test_somebody_who_has_been_there_for_a_while_is_not_a_piece_of_the_rider(fps):
    # 0.8 s before the fall the rider touches somebody bigger, who has a box in two of three frames, and moves in front of them.
    def meet(t):
        rider = shifted(RIDER, 60 * min(max(0, t - 4.2), 0.8) / 0.8)
        shown = t >= 5 or t >= 4.2 and round((t - 4.2) * fps) % 3 != 2
        return [*([person(rider)] if t < 5 else []), *([person((690, 60, 920, 440), 0.7)] if shown else [])]
    assert alarms(over(10, fps, meet), fps)[:1] == [fall(5, fps)]


def test_a_new_box_beside_the_rider_does_not_take_the_next_one():
    # Spray beside the rider passes for a person in one frame, and the rider makes a quick step over it.
    spray, moved = person((705, 300, 765, 400), 0.9), person((690, 220, 790, 420))
    assert alarms([(3, [person(RIDER)]), (1 / FPS, [person(RIDER), spray]), (3, [moved]), (4, [])]) == [fall(6.07)]


def test_a_box_that_is_not_up_where_the_rider_was_does_not_hold_the_rider_back():
    # The board, say, at the place the rider has just left.
    scene = [(3, [person(RIDER)]), (3, [person(shifted(RIDER, 70)), person(RIDER, 0.1)]), (4, [person(RIDER, 0.1)])]
    assert alarms(scene) == [fall(6)]


def test_an_unsure_moment_with_two_boxes_makes_no_second_person():
    # The rider crouches, and the box is closer to the one of their upper half.
    unsure = [person(RIDER, 0.4), person((600, 200, 700, 290), 0.3)]
    scene = [(3, [person(RIDER)]), (1, unsure), (3, [person((600, 180, 700, 290))]), (4, [])]
    assert alarms(scene) == [fall(7)]


def test_a_rider_who_swings_out_and_back_is_known_by_the_place_before():
    # Somebody on the other side of them is out of sight for a moment, and closer than where the rider was last.
    other = person(shifted(RIDER, -70), 0.55)
    scene = [(3, [person(RIDER), other]), (0.2, [person(shifted(RIDER, 200)), other]), (3, [person(shifted(RIDER, 45))]), (4, [])]
    assert alarms(scene) == [fall(6.2)]


@pytest.mark.parametrize("fps", [5, FPS, 30])
def test_an_unsure_moment_beside_somebody_seated_does_not_lose_the_rider(fps):
    # In the same frame there is no box for whoever sits there.
    seated = person((720, 290, 800, 400), 0.1)
    scene = [(3, [person(RIDER), seated]), (1 / fps, [person(RIDER, 0.4)]), (3, [person(RIDER), seated]), (4, [seated])]
    assert alarms(scene, fps) == [fall(6 + 1 / fps, fps)]


@pytest.mark.parametrize("fps", [5, FPS, 30])
@pytest.mark.parametrize("x", [720, 760, 800, 840])
def test_the_second_box_of_a_passenger_is_not_the_rider(x, fps):
    # As the rider falls, somebody seated beside them gets two boxes: whole, not up, and from the waist up, just about up.
    seat = (x, 210, x + 90, 400)
    scene = [(5, [person(RIDER), person(seat, 0.1)]), (0.2, [person(seat, 0.1)]),
             (4, [person(seat, 0.45), person((x, 210, x + 90, 330), 0.6)])]
    assert alarms(scene, fps) == [fall(5, fps)]


def test_boxes_without_a_size_do_no_harm():
    dot = person((640, 300, 640, 300), 0.7)
    assert alarms([(3, [person(RIDER)]), (0.3, [person(RIDER), dot]), (2, [person(RIDER)]), (4, [])]) == [fall(5.3)]


def test_a_box_that_is_not_up_does_not_take_the_rider_away():
    # The legs have a second box that says nobody is up, and for a moment the lower half is all there is.
    legs, half = person((605, 310, 695, 400), 0.2), person((600, 290, 700, 400), 0.9)
    scene = [(3, [person(RIDER), legs]), (1, [half]), (3, [person(RIDER)]), (4, [])]
    assert alarms(scene) == [fall(7)]


def test_an_unsure_moment_does_not_alarm():
    unsure = person(RIDER, 0.4)
    assert alarms([(3, [person(RIDER)]), (1.5, [unsure]), (3, [person(RIDER)]), (4, [])]) == [fall(7.5)]


def test_a_rider_who_moves_and_crouches_at_once_is_not_lost():
    crouched = person((740, 280, 830, 400))
    assert alarms([(3, [person(RIDER)]), (0.3, []), (3, [crouched]), (4, [])]) == [fall(6.3)]


def test_a_rider_who_is_half_out_of_the_picture_is_not_lost():
    # For a second only a strip of the rider is left at the edge, with a box that says nobody is up.
    out, strip = person((0, 230, 58, 391)), person((0, 275, 33, 338), 0.02)
    back = [(1 / FPS, [person((6 * i, 150 - i, 71 + 8 * i, 321 - i))]) for i in range(FPS)]
    scene = [(2, [person((60, 200, 160, 400))]), (0.5, [out]), (0.5, []), (0.5, [strip]), *back,
             (3, [person((90, 136, 190, 307))]), (4, [])]
    assert alarms(scene) == [fall(7.5)]


def test_a_rider_who_moves_fast_is_watched_from_the_start():
    # Three frames per second, 0.8 body lengths from one to the next, so no two boxes overlap.
    way = [(1 / 3, [person(shifted(RIDER, x))]) for x in (0, 160, 320, 480, 320, 160, 0, -160, -320, -160)]
    assert alarms([*way, (4, [])], 3) == [fall(10 / 3, 3)]


def test_the_likeliest_rider_in_reach_is_the_one_who_moved():
    moved, bigger = person((730, 210, 830, 410)), person((420, 120, 570, 420), 0.55)
    scene = [(3, [person(RIDER)]), (0.2, []), (3, [moved, bigger]), (3, [moved]), (4, [])]
    assert alarms(scene) == [fall(9.2)]


def test_after_a_moment_without_boxes_a_box_goes_to_whoever_is_nearer():
    other = (760, 200, 860, 400)
    start = [(0.5, [person(other)]), (1.4, [person(RIDER), person(other, 0.55)]), (0.2, [])]
    assert alarms([*start, (3, [person(shifted(RIDER, 60, 20))]), (4, [])]) == [fall(5.1)]
    assert alarms([*start, (4, [person(shifted(other, -60, 20), 0.55)])]) == [fall(1.9)]


def test_a_broken_probability_does_not_hide_a_fall():
    broken = person((500, 200, 560, 380), float("nan"))
    assert alarms([(3, [person(RIDER)]), (3, [broken, person(RIDER)]), (3, [broken])]) == [fall(6)]


# ------------------------------------------------------------------ several riders


def test_two_people_who_ride_have_an_alarm_each():
    left, right = person((300, 200, 400, 400)), person((800, 200, 900, 400))
    steps = play([(3, [left, right]), (3, [right]), (3, [])])
    assert [(e.kind, round(e.t, 1)) for s in steps for e in s.events if e.kind in ("riding_started", "rider_down")] == [
        ("riding_started", 0.8), ("rider_down", fall(3)), ("riding_started", fall(3)), ("rider_down", fall(6))]
    both = [e.t for s in play([(3, [left, right]), (3, [])]) for e in s.events if e.kind == "rider_down"]
    assert both == [fall(3)]  # both at once are one alarm


def test_a_second_person_needs_clearer_riding_or_more_of_it():
    shore = person((1000, 180, 1030, 260), 0.65)
    scene = [(2, [person(RIDER)]), (2.5, [person(RIDER), shore]), (3, [person(RIDER)])]
    assert alarms(scene) == []
    assert alarms(scene, second_p=0.6) == alarms(scene, steady_s=1.0) == [fall(4.5)]
    assert alarms([(3, [shore]), (3, [])]) == [fall(3)]  # on their own they are watched


def test_riding_on_and_off_is_not_steady():
    on, off = person((1000, 180, 1030, 260), 0.65), person((1000, 180, 1030, 260), 0.3)
    scene = [(2, [person(RIDER)]), *[(1, [person(RIDER), on]), (1, [person(RIDER), off])] * 5]
    assert alarms([*scene, (1, [person(RIDER), on]), (3, [person(RIDER)])]) == []


def test_a_rider_who_is_never_very_clear_is_watched_beside_somebody_who_is():
    # Somebody on the platform scores higher and was there first.
    other = person((1000, 180, 1060, 380), 0.97)
    assert alarms([(2, [other]), (5, [other, person(RIDER, 0.7)]), (4, [other])]) == [fall(7)]


def test_whoever_is_closest_to_an_alarm_is_shown():
    left, right = person((300, 200, 400, 400), 0.99), person((800, 200, 900, 400), 0.9)
    steps = play([(3, [left, right]), (0.5, [left])])
    assert steps[2 * FPS].primary.xyxy == left.xyxy  # the clearest rider
    now = steps[-1]
    assert now.state == RiderState.FALL_SUSPECTED and now.primary is None
    assert now.features.doubt == pytest.approx(0.5, abs=0.08) and now.features.riding == 0.0
    assert [t.xyxy for t in now.tracks] == [left.xyxy]


def test_a_bigger_bystander_who_scores_lower_is_not_shown_as_the_rider():
    bystander = person((60, 150, 280, 380), 0.7)  # a jet-ski driver, say
    steps = play([(3, [person(RIDER), bystander])])
    assert all(s.primary.xyxy == RIDER for s in steps)


def test_people_are_forgotten():
    rng, sess = random.Random(1), session()
    for i in range(120 * FPS):
        boxes = [(x := rng.uniform(0, 1100), y := rng.uniform(0, 500), x + 60, y + 150) for _ in range(4)]
        sess.step(i / FPS, [person(b, rng.random()) for b in boxes])
        assert len(sess.watch.people) < 120
    for i in range(120 * FPS, 135 * FPS):
        sess.step(i / FPS, [])
    assert sess.watch.people == [] and sess.machine.state == RiderState.IDLE
