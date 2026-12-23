"""Camera motion between consecutive frames, so that the tracker does not mistake the drone's
own movement for the objects'.

ByteTrack's Kalman filter works in image coordinates: when the camera pans, every track is
predicted where the object would be had the camera stood still. `CameraMotion` estimates the
similarity transform (rotation, scale, translation) that carries the previous frame onto the
current one, and the tracker moves its predictions by it before matching them.

Method and settings are those of BoT-SORT's sparse optical flow (Aharon et al., 2022): corners
of the previous frame followed by pyramidal Lucas-Kanade on a half-size grey image, then a
RANSAC fit, which leaves out the corners that sit on moving objects. They were taken as
published, not tuned on VisDrone.
"""

from __future__ import annotations

import cv2
import numpy as np

IDENTITY = np.eye(2, 3)


class CameraMotion:
    def __init__(self, downscale: int = 2, max_corners: int = 1000, min_inliers: int = 12) -> None:
        self.downscale, self.max_corners, self.min_inliers = downscale, max_corners, min_inliers
        self._prev: tuple[np.ndarray, np.ndarray | None] | None = None  # grey image, corners

    def __call__(self, img_bgr: np.ndarray) -> np.ndarray:
        """2 x 3 matrix taking pixel coordinates of the previous frame to this one. Identity on
        the first frame, and whenever too few corners agree: a wrong correction would move
        every track at once, no correction leaves plain ByteTrack."""
        h, w = img_bgr.shape[:2]
        grey = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        if self.downscale > 1:
            grey = cv2.resize(grey, (w // self.downscale, h // self.downscale))
        prev, self._prev = self._prev, (grey, cv2.goodFeaturesToTrack(
            grey, self.max_corners, qualityLevel=0.01, minDistance=1, blockSize=3))
        if prev is None or prev[0].shape != grey.shape or prev[1] is None:
            return IDENTITY.copy()
        moved, found, _ = cv2.calcOpticalFlowPyrLK(prev[0], grey, prev[1], None)
        found = found.ravel() == 1
        if found.sum() < self.min_inliers:
            return IDENTITY.copy()
        # RANSAC draws from OpenCV's global generator: seeded, so a frame pair always gives
        # the same transform, whatever ran before it.
        cv2.setRNGSeed(0)
        m, inliers = cv2.estimateAffinePartial2D(prev[1][found], moved[found], method=cv2.RANSAC)
        if m is None or inliers.sum() < self.min_inliers:
            return IDENTITY.copy()
        m[:, 2] *= self.downscale  # rotation and scale do not depend on the image size
        return m
