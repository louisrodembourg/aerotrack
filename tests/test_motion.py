"""Camera-motion compensation: the estimate on known motions, the Kalman state it moves, and
what it is for: keeping identities when the camera pans faster than the boxes are wide."""

import cv2
import numpy as np
import pytest

from aerotrack.track.bytetrack import ByteTrack
from aerotrack.track.kalman import KalmanBoxFilter, xyah_to_xyxy, xyxy_to_xyah
from aerotrack.track.motion import IDENTITY, CameraMotion
from aerotrack.track.pipeline import TrackingPipeline

H, W = 360, 640


def _ground(seed: int = 0) -> np.ndarray:
    """A textured plane larger than the frame, standing for the ground seen from above."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 256, (150, 200, 3), dtype=np.uint8)
    return cv2.resize(coarse, (1600, 1200), interpolation=cv2.INTER_CUBIC)


def _view(ground: np.ndarray, m: np.ndarray) -> np.ndarray:
    """What the camera sees when ground pixel p appears at m(p) in the image."""
    return cv2.warpAffine(ground, m, (W, H))


def _similarity(angle: float, scale: float, tx: float, ty: float) -> np.ndarray:
    c, s = scale * np.cos(angle), scale * np.sin(angle)
    return np.array([[c, -s, tx], [s, c, ty]])


def _then(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    return (np.r_[b, [[0, 0, 1]]] @ np.r_[a, [[0, 0, 1]]])[:2]


@pytest.mark.parametrize(("angle", "scale", "tx", "ty"), [
    (0, 1, 14.0, -9.0), (0.03, 1, 5.0, 2.0), (0, 1.03, -6.0, 4.0), (-0.02, 0.98, 8.0, 8.0)])
def test_camera_motion_is_recovered(angle, scale, tx, ty):
    ground = _ground()
    first = _similarity(0, 1, -400, -300)
    step = _similarity(angle, scale, tx, ty)
    motion = CameraMotion()
    np.testing.assert_array_equal(motion(_view(ground, first)), IDENTITY)  # nothing before it
    m = motion(_view(ground, _then(step, first)))
    corners = np.array([[0, 0], [W, 0], [0, H], [W, H]], dtype=float)
    err = corners @ (m - step)[:, :2].T + (m - step)[:, 2]
    assert np.abs(err).max() < 0.5  # pixels, in the frame's corners


def test_camera_motion_gives_up_rather_than_guess():
    motion = CameraMotion()
    flat = np.full((H, W, 3), 90, np.uint8)  # no corner to follow (fog, black frame)
    for img in (flat, flat, _view(_ground(), _similarity(0, 1, -400, -300)), flat):
        np.testing.assert_array_equal(motion(img), IDENTITY)


def test_kalman_warp_moves_boxes_velocities_and_uncertainty():
    kf = KalmanBoxFilter()
    mean, cov = kf.initiate(xyxy_to_xyah(np.array([100.0, 50, 140, 130])))
    mean[4:] = [3.0, 0.0, 0.0, 1.0]
    m = _similarity(np.pi / 2, 2.0, 10.0, 20.0)  # quarter turn, twice as close
    w_mean, w_cov = (x[0] for x in kf.warp(mean[None], cov[None], m))
    np.testing.assert_allclose(w_mean[:2], m[:, :2] @ mean[:2] + m[:, 2])
    np.testing.assert_allclose(w_mean[2:], [mean[2], 2 * mean[3], 0, 6, 0, 2], atol=1e-12)
    np.testing.assert_allclose(np.diag(w_cov)[[0, 3, 7]], 4 * np.diag(cov)[[1, 3, 7]])
    same = kf.warp(mean[None], cov[None], IDENTITY)
    np.testing.assert_allclose(same[0][0], mean)
    np.testing.assert_allclose(same[1][0], cov)


def _panning_flight(frames: int = 40):
    """Small parked cars, a camera that jerks by up to 30 px between frames, exact detections:
    every identity change comes from the association alone."""
    rng = np.random.default_rng(1)
    ground = _ground(1)
    cars = np.stack(np.meshgrid(np.arange(560, 960, 80), np.arange(420, 640, 60)), -1).reshape(-1, 2)
    offset = np.array([-450.0, -350.0])
    for _ in range(frames):
        offset += rng.uniform(-30, 30, 2)
        offset = np.clip(offset, [-520, -400], [-400, -300])
        img = _view(ground, _similarity(0, 1, *offset))
        xy = cars + offset
        ok = ((xy > 0) & (xy + 16 < [W, H])).all(1)
        dets = np.c_[xy, xy + [20, 16], np.full((len(xy), 2), [0.9, 0])]
        yield img, dets[ok], np.flatnonzero(ok)


def _identity_changes(make_motion) -> int:
    current = {}
    pipe = TrackingPipeline(lambda img: current["dets"], ByteTrack, {0}, make_motion=make_motion)
    last: dict[int, int] = {}
    changes = 0
    for img, dets, cars in _panning_flight():
        current["dets"] = dets
        for *box, tid, _, _ in pipe.step(img):
            car = cars[np.abs(dets[:, :4] - box).sum(1).argmin()]
            changes += last.setdefault(car, tid) != tid
            last[car] = tid
    return changes


def test_compensation_keeps_identities_through_camera_jerks():
    plain, compensated = _identity_changes(None), _identity_changes(CameraMotion)
    assert plain >= 10  # the scene is hard enough to show the failure
    assert compensated == 0


def test_warp_applies_to_lost_and_unconfirmed_tracks():
    shift = _similarity(0, 1, 50.0, 0.0)
    box = np.array([[100.0, 100, 120, 120, 0.9, 0]])
    t = ByteTrack()
    t.update(box)
    t.update(np.zeros((0, 6)), shift)  # lost while the camera moves
    out = t.update(box + [100, 0, 100, 0, 0, 0], shift)
    assert out[0, 4] == 1  # found again under the same id
    t.update(np.r_[box + [100, 0, 100, 0, 0, 0], [[400.0, 200, 420, 220, 0.9, 0]]])  # a new one
    out = t.update(np.r_[box + [150, 0, 150, 0, 0, 0], [[450.0, 200, 470, 220, 0.9, 0]]], shift)
    assert sorted(out[:, 4]) == [1, 2]
    np.testing.assert_allclose(xyah_to_xyxy(t.tracked[1].mean[:4]), [450, 200, 470, 220], atol=0.5)


def test_cpp_tracker_refuses_camera_motion():
    from aerotrack.eval.track_harness import make_motion_factory

    assert make_motion_factory({}, {"type": "bytetrack-cpp"}) is None  # off by default
    assert make_motion_factory({"camera_motion": True}, {"type": "bytetrack"})().downscale == 2
    with pytest.raises(SystemExit):
        make_motion_factory({"camera_motion": True}, {"type": "bytetrack-cpp"})
