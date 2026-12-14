"""2D constant-velocity Kalman filter + sparse optical flow tracker for CoC troops & heroes."""

from __future__ import annotations

import math

import cv2
import numpy as np

from farmbot.geometry import Point


class Kalman2D:
    """Lightweight 4-state `[x, y, vx, vy]` Kalman filter in pixel space."""

    def __init__(
        self,
        process_pos_var: float = 12.0,
        process_vel_var: float = 28.0,
        meas_var: float = 36.0,
        max_speed: float = 55.0,
    ) -> None:
        self.process_pos_var = process_pos_var
        self.process_vel_var = process_vel_var
        self.meas_var = meas_var
        self.max_speed = max_speed
        self.x: np.ndarray | None = None  # shape (4, 1)
        self.P: np.ndarray = np.eye(4, dtype=np.float64) * 400.0
        self.last_t: float | None = None

    @property
    def initialized(self) -> bool:
        return self.x is not None

    def position(self) -> Point | None:
        if self.x is None:
            return None
        return round(float(self.x[0, 0])), round(float(self.x[1, 0]))

    def velocity(self) -> tuple[float, float]:
        if self.x is None:
            return 0.0, 0.0
        return float(self.x[2, 0]), float(self.x[3, 0])

    def predict(self, now: float) -> Point | None:
        """Advance state forward to ``now`` using constant-velocity dynamics."""
        if self.x is None or self.last_t is None:
            return None
        dt = max(0.0, min(6.0, float(now - self.last_t)))
        self.last_t = float(now)
        if dt <= 1e-6:
            return self.position()

        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.96, 0.0],
                [0.0, 0.0, 0.0, 0.96],
            ],
            dtype=np.float64,
        )
        Q = np.diag([
            self.process_pos_var * dt,
            self.process_pos_var * dt,
            self.process_vel_var * dt,
            self.process_vel_var * dt,
        ])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self._clamp_speed()
        return self.position()

    def update(self, x: float, y: float, now: float, *, max_jump: float | None = None) -> tuple[Point, bool]:
        """Incorporate an observation `(x, y)` at `now`, returning `(estimated_pt, accepted)`."""
        if self.x is None or self.last_t is None:
            self.x = np.array([[float(x)], [float(y)], [0.0], [0.0]], dtype=np.float64)
            self.P = np.diag([25.0, 25.0, 120.0, 120.0])
            self.last_t = float(now)
            return (round(x), round(y)), True

        self.predict(now)
        z = np.array([[float(x)], [float(y)]], dtype=np.float64)
        pred_pt = (float(self.x[0, 0]), float(self.x[1, 0]))
        jump = math.hypot(float(x) - pred_pt[0], float(y) - pred_pt[1])
        if max_jump is not None and jump > max_jump:
            return self.position() or (round(pred_pt[0]), round(pred_pt[1])), False

        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.eye(2, dtype=np.float64) * self.meas_var
        y_res = z - (H @ self.x)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ y_res)
        self.P = (np.eye(4, dtype=np.float64) - (K @ H)) @ self.P
        self._clamp_speed()
        return self.position() or (round(x), round(y)), True

    def _clamp_speed(self) -> None:
        if self.x is None:
            return
        vx, vy = float(self.x[2, 0]), float(self.x[3, 0])
        spd = math.hypot(vx, vy)
        if spd > self.max_speed and spd > 1e-6:
            scale = self.max_speed / spd
            self.x[2, 0] = vx * scale
            self.x[3, 0] = vy * scale


def flow_step(
    prev_gray: np.ndarray | None,
    cur_gray: np.ndarray | None,
    pt: Point,
    *,
    patch_radius: int = 28,
) -> Point | None:
    """Estimate local `(dx, dy)` displacement around ``pt`` using Lucas-Kanade optical flow."""
    if prev_gray is None or cur_gray is None or prev_gray.shape != cur_gray.shape:
        return None
    h, w = prev_gray.shape[:2]
    cx, cy = int(pt[0]), int(pt[1])
    if not (8 <= cx < w - 8 and 8 <= cy < h - 8):
        return None
    r = max(12, patch_radius)
    x1, y1 = max(0, cx - r), max(0, cy - r)
    x2, y2 = min(w, cx + r), min(h, cy + r)
    if x2 - x1 < 16 or y2 - y1 < 16:
        return None

    roi_prev = prev_gray[y1:y2, x1:x2]
    corners = cv2.goodFeaturesToTrack(roi_prev, maxCorners=16, qualityLevel=0.05, minDistance=4)
    if corners is None or len(corners) == 0:
        return None
    pts0 = corners.astype(np.float32)
    pts0[:, 0, 0] += float(x1)
    pts0[:, 0, 1] += float(y1)

    pts1, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        cur_gray,
        pts0,
        None,
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 12, 0.03),
    )
    if pts1 is None or status is None:
        return None
    good = status.ravel() == 1
    if int(np.count_nonzero(good)) < 2:
        return None
    deltas = (pts1[good] - pts0[good]).reshape(-1, 2)
    # Reject wild outlier flows caused by UI popups or screen shake
    med_dx = float(np.median(deltas[:, 0]))
    med_dy = float(np.median(deltas[:, 1]))
    if math.hypot(med_dx, med_dy) > max(32.0, r * 1.4):
        return None
    return round(cx + med_dx), round(cy + med_dy)


class TroopKalmanTracker:
    """Fuses HP-bar centroid detections with ``Kalman2D`` + LK optical flow fallback."""

    def __init__(self, max_speed: float = 52.0) -> None:
        self.kf = Kalman2D(max_speed=max_speed)
        self._last_obs_t: float | None = None
        self._prev_gray: np.ndarray | None = None

    def step(
        self,
        screen: np.ndarray | None,
        observed: Point | None,
        now: float,
        *,
        max_jump: float,
        max_stale_s: float = 6.5,
    ) -> Point | None:
        cur_gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY) if screen is not None and screen.ndim == 3 else None

        if observed is not None:
            est, accepted = self.kf.update(observed[0], observed[1], now, max_jump=max_jump)
            if accepted:
                self._last_obs_t = float(now)
            if cur_gray is not None:
                self._prev_gray = cur_gray
            return est

        if not self.kf.initialized or self._last_obs_t is None:
            if cur_gray is not None:
                self._prev_gray = cur_gray
            return None
        if now - self._last_obs_t > max_stale_s:
            return None

        pred = self.kf.predict(now)
        if pred is not None and self._prev_gray is not None and cur_gray is not None:
            flowed = flow_step(self._prev_gray, cur_gray, pred)
            if flowed is not None:
                pred, _ = self.kf.update(flowed[0], flowed[1], now, max_jump=max_jump * 0.45)
        if cur_gray is not None:
            self._prev_gray = cur_gray
        return pred
