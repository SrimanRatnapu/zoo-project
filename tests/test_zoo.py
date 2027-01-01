import numpy as np
import pytest

from zookeepers import camera_fx
from zookeepers.spec import BEHAVIORS
from zookeepers.zoo import motions, plan
from zookeepers.zoo.rig import V, solve

PLACE = motions.Place(V(0, 0, 0), 0.0, 2.5, 2.6)


def test_every_behavior_has_a_motion():
    assert set(motions.MAKERS) == set(BEHAVIORS)


@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_hands_and_feet_reach_their_targets(behavior):
    misses = []
    for seed in range(12):
        act = motions.make(behavior, seed, PLACE)
        for fn in act.poses:
            for t in np.linspace(0, 9, 19):
                p = fn(t)
                J, R = solve(p, 1.0)
                assert all(np.isfinite(j).all() for j in J.values())
                for k, l in p.limbs.items():
                    end = J[("wrist_" if "hand" in k else "ankle_") + k[-1]]
                    misses.append(np.linalg.norm(end - l.target))
    assert np.mean(np.array(misses) < 0.04) > 0.95, np.percentile(misses, [50, 90, 99])


@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_movement_is_smooth_and_above_ground(behavior):
    for seed in range(8):
        for fn in motions.make(behavior, seed, PLACE).poses:
            last = None
            for t in np.arange(0, 6, 0.05):
                J, _ = solve(fn(t), 1.0)
                now = np.stack([J[k] for k in sorted(J)])
                assert now[:, 2].min() > -0.06
                if last is not None:
                    assert np.linalg.norm(now - last, axis=1).max() < 0.45, (seed, t)
                last = now


def test_planted_feet_do_not_slide():
    for seed in range(6):
        fn = motions.make("walking", seed, PLACE).poses[0]
        for t in np.arange(0, 5, 0.1):
            a, b = fn(t), fn(t + 0.02)
            assert sum(np.allclose(a.limbs[k].target, b.limbs[k].target, atol=1e-9) for k in a.limbs) >= 1


def test_plans_repeat_and_keep_chimps_apart():
    for seed in range(25):
        a, b = plan.make_plan(seed), plan.make_plan(seed)
        assert a == b and a.parts
        assert plan.ClipPlan.from_dict(a.to_dict()) == a
        who = [c for p in a.parts for c in p.chimps]
        assert len(who) == len(set(who))
        assert a.camera not in plan.TEST_ONLY_CAMERAS
    assert plan.make_plan(3, split="test").camera in plan.TEST_ONLY_CAMERAS


@pytest.mark.parametrize("behavior", BEHAVIORS)
def test_any_behavior_can_be_requested(behavior):
    got = [behavior in [p.behavior for p in plan.make_plan(s, must=behavior).parts] for s in range(4)]
    assert sum(got) >= 3


def test_boxes_follow_the_lens_bend():
    """Bend an image with a white square and check the moved box still fits it."""
    img = np.zeros((360, 640, 3), np.uint8)
    box = [420, 60, 500, 150]
    img[box[1]:box[3], box[0]:box[2]] = 255
    look = camera_fx.Look(height=360, bend=0.2, soft=0, trail=0, noise=0, wash=0, stamp=False)
    out = camera_fx.apply([img], look, 4)[0].mean(2) > 90
    ys, xs = np.nonzero(out)
    assert np.allclose(camera_fx.bend_box(box, 0.2, 640, 360), [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], atol=4)


def test_most_clips_show_what_they_are_about():
    good = 0
    for s in range(20):
        p = plan.make_plan(s, must="eating", seconds=4)
        tracks = [x for q in p.parts for x in plan._track(q.act(), 4)]
        n = len(p.parts[0].chimps)
        good += plan.seen(plan.ENCLOSURES[p.enclosure], p.camera, p.aim, p.fov, tracks[:n], tracks[n:]) > 0.6
    assert good >= 17


def test_poor_cameras_leave_less_detail():
    sharp, poor = camera_fx.Look(soft=0.2, noise=0.008), camera_fx.Look(soft=1.1, noise=0.08)
    assert sharp.usable(40) == 40 and poor.usable(40) < 28


def test_bend_reports_what_leaves_the_picture():
    top = [300, 0, 340, 30]
    whole, kept = camera_fx.bend_box(top, 0.2, 640, 360, clip=False), camera_fx.bend_box(top, 0.2, 640, 360)
    assert whole[1] < 0 == kept[1]
