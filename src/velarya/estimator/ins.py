"""Error-state aided inertial navigation (the flight EDL estimator architecture).

A strapdown IMU (accelerometer + gyro) *propagates* the state at high rate; vision (Head A/B position
fixes), the altimeter, and any velocity sensor (Doppler radar / optical flow) *correct* it as measurement
updates. This is the standard aided-INS used for planetary EDL: inertial carries the state through the
gaps where absolute map-matching is weak (e.g. the low-altitude terminal phase, per the render-and-compare
accuracy sweep), while the vision fixes bound the inertial drift and observe the biases.

Nominal state (16): position p(3), velocity v(3), attitude quaternion q(4, wxyz, body->nav),
accelerometer bias b_a(3), gyro bias b_g(3).
Error state (15): dp(3), dv(3), dtheta(3, small-angle), db_a(3), db_g(3) — the EKF runs on the error
state (Sola, "Quaternion kinematics for the error-state Kalman filter").

Nav frame is local ENU (x=East, y=North, z=Up), matching the renderer/DTM frame; gravity points -z.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

MARS_G = 3.7278  # m/s^2 surface gravity


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    """Body->nav rotation from a wxyz quaternion."""
    w, x, y, z = q / (np.linalg.norm(q) + 1e-12)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quat_mult(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_from_rotvec(theta: np.ndarray) -> np.ndarray:
    """Small/finite rotation vector -> quaternion (wxyz)."""
    ang = float(np.linalg.norm(theta))
    if ang < 1e-9:
        return np.array([1.0, 0.5 * theta[0], 0.5 * theta[1], 0.5 * theta[2]])
    axis = theta / ang
    return np.array([np.cos(ang / 2), *(np.sin(ang / 2) * axis)])


@dataclass
class IMUNoise:
    """IMU error model (continuous PSDs). Defaults ≈ a decent tactical-grade descent IMU."""

    accel_noise: float = 0.02        # m/s^2 / sqrt(Hz)
    gyro_noise: float = 0.0015       # rad/s / sqrt(Hz)
    accel_bias_rw: float = 5e-4      # m/s^2 / sqrt(s) bias random walk
    gyro_bias_rw: float = 1e-5       # rad/s / sqrt(s)


@dataclass
class ErrorStateINS:
    """15-error-state aided INS. Propagate on IMU; update on position/velocity/altimeter."""

    p: np.ndarray                    # (3,) position, nav frame
    v: np.ndarray                    # (3,) velocity, nav frame
    q: np.ndarray                    # (4,) attitude quaternion wxyz (body->nav)
    b_a: np.ndarray = field(default_factory=lambda: np.zeros(3))
    b_g: np.ndarray = field(default_factory=lambda: np.zeros(3))
    P: np.ndarray = field(default_factory=lambda: np.eye(15))
    noise: IMUNoise = field(default_factory=IMUNoise)
    g_nav: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -MARS_G]))

    # ---- propagation ----
    def predict(self, accel_meas: np.ndarray, gyro_meas: np.ndarray, dt: float) -> None:
        """Strapdown propagation with one IMU sample (specific force + angular rate, body frame)."""
        self._condition()                                     # bound P before propagation matmul
        R = quat_to_rot(self.q)
        f = np.asarray(accel_meas, float) - self.b_a          # bias-corrected specific force
        w = np.asarray(gyro_meas, float) - self.b_g           # bias-corrected angular rate
        a_nav = R @ f + self.g_nav                            # inertial acceleration in nav frame
        # nominal integration (position uses the 0.5 a dt^2 term for accuracy)
        self.p = self.p + self.v * dt + 0.5 * a_nav * dt * dt
        self.v = self.v + a_nav * dt
        self.q = quat_mult(self.q, quat_from_rotvec(w * dt))
        self.q = self.q / (np.linalg.norm(self.q) + 1e-12)
        # error-state transition (continuous A -> discrete F = I + A dt)
        A = np.zeros((15, 15))
        A[0:3, 3:6] = np.eye(3)                               # dp' = dv
        A[3:6, 6:9] = -R @ skew(f)                            # dv' <- attitude error
        A[3:6, 9:12] = -R                                     # dv' <- accel bias
        A[6:9, 6:9] = -skew(w)                                # dtheta' (body frame)
        A[6:9, 12:15] = -np.eye(3)                            # dtheta' <- gyro bias
        F = np.eye(15) + A * dt
        # process noise
        n = self.noise
        Q = np.zeros((15, 15))
        Q[3:6, 3:6] = np.eye(3) * (n.accel_noise**2 * dt)
        Q[0:3, 0:3] = np.eye(3) * (n.accel_noise**2 * dt**3 / 3.0)
        Q[6:9, 6:9] = np.eye(3) * (n.gyro_noise**2 * dt)
        Q[9:12, 9:12] = np.eye(3) * (n.accel_bias_rw**2 * dt)
        Q[12:15, 12:15] = np.eye(3) * (n.gyro_bias_rw**2 * dt)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            self.P = F @ self.P @ F.T + Q
        self._condition()

    def _condition(self, cap: float = 1e9) -> None:
        """Symmetrize and cap variance growth in weakly-observable subspaces (numerical safeguard).

        Position-only aiding leaves attitude-yaw and gyro biases weakly observable, so their variance
        would grow without bound (and overflow) — the cap keeps the filter numerically stable without
        touching the observed (position/velocity) states, and flags where more sensors are needed.
        The cap (1e9 => ~31 km / ~31 km/s sigma) is loose enough that the position/velocity uncertainty
        can legitimately grow through an IMU-only entry blackout — essential so the filter is NOT
        overconfident and correctly ACCEPTS the recovery fix (e.g. MARCONI) once aiding returns.
        """
        self.P = 0.5 * (self.P + self.P.T)
        if not np.all(np.isfinite(self.P)):
            self.P = np.nan_to_num(self.P, nan=cap, posinf=cap, neginf=0.0)
        d = np.diag(self.P).copy()
        over = d > cap
        if over.any():
            s = np.ones(15)
            s[over] = np.sqrt(cap / np.maximum(d[over], 1e-12))
            self.P = self.P * np.outer(s, s)

    # ---- measurement updates (linear in the error state) ----
    def _update(self, H: np.ndarray, innov: np.ndarray, R_meas: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            S = H @ self.P @ H.T + R_meas
            K = self.P @ H.T @ np.linalg.solve(S, np.eye(S.shape[0]))
            dx = K @ innov
            Id = np.eye(15)
            self.P = (Id - K @ H) @ self.P @ (Id - K @ H).T + K @ R_meas @ K.T  # Joseph form
        self._condition()
        self._inject(dx)
        return dx

    def _inject(self, dx: np.ndarray) -> None:
        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        self.q = quat_mult(self.q, quat_from_rotvec(dx[6:9]))
        self.q = self.q / (np.linalg.norm(self.q) + 1e-12)
        self.b_a = self.b_a + dx[9:12]
        self.b_g = self.b_g + dx[12:15]

    def update_position(self, pos_m: np.ndarray, cov3: np.ndarray) -> np.ndarray:
        H = np.zeros((3, 15))
        H[:, 0:3] = np.eye(3)
        return self._update(H, np.asarray(pos_m, float) - self.p, np.asarray(cov3, float))

    def update_velocity(self, vel_ms: np.ndarray, cov3: np.ndarray) -> np.ndarray:
        """Velocity fix — Doppler radar altimeter or optical-flow velocimetry."""
        H = np.zeros((3, 15))
        H[:, 3:6] = np.eye(3)
        return self._update(H, np.asarray(vel_ms, float) - self.v, np.asarray(cov3, float))

    def update_altimeter(self, altitude_m: float, sigma_m: float) -> np.ndarray:
        H = np.zeros((1, 15))
        H[0, 2] = 1.0
        return self._update(H, np.array([altitude_m - self.p[2]]), np.array([[sigma_m**2]]))

    def update_range(self, beacon_pos: np.ndarray, range_m: float, sigma_m: float) -> np.ndarray:
        """Pseudorange update to a beacon at a known position (MARCONI relay-constellation ranging)."""
        d = self.p - np.asarray(beacon_pos, float)
        r_pred = float(np.linalg.norm(d))
        u = d / (r_pred + 1e-9)                 # d(range)/d(pos) = line-of-sight unit vector
        H = np.zeros((1, 15))
        H[0, 0:3] = u
        return self._update(H, np.array([range_m - r_pred]), np.array([[sigma_m**2]]))

    def update_sun(self, sun_body_meas: np.ndarray, sun_nav: np.ndarray, sigma_rad: float) -> np.ndarray:
        """Sun-sensor update: constrains 2 attitude DOF (pitch/roll about the sun line)."""
        s_nav = np.asarray(sun_nav, float) / (np.linalg.norm(sun_nav) + 1e-12)
        s_pred = quat_to_rot(self.q).T @ s_nav                 # predicted sun in body
        H = np.zeros((3, 15))
        H[:, 6:9] = skew(s_pred)  # d(s_body)/d(theta_body)
        innov = np.asarray(sun_body_meas, float) - s_pred
        return self._update(H, innov, np.eye(3) * sigma_rad**2)

    def update_attitude(self, q_meas: np.ndarray, sigma_rad: float) -> np.ndarray:
        """Star-tracker update: full 3-DOF attitude (observes yaw)."""
        q = self.q / (np.linalg.norm(self.q) + 1e-12)
        qc = np.array([q[0], -q[1], -q[2], -q[3]])             # conjugate (inverse for unit q)
        dq = quat_mult(qc, np.asarray(q_meas, float))          # q_nom^-1 * q_meas -> error quat
        dtheta = 2.0 * dq[1:] * np.sign(dq[0] if dq[0] != 0 else 1.0)
        H = np.zeros((3, 15))
        H[:, 6:9] = np.eye(3)
        return self._update(H, dtheta, np.eye(3) * sigma_rad**2)

    # ---- convenience ----
    @property
    def position(self) -> np.ndarray:
        return self.p

    @property
    def velocity(self) -> np.ndarray:
        return self.v

    @property
    def pos_sigma(self) -> np.ndarray:
        return np.sqrt(np.clip(np.diag(self.P)[0:3], 0, None))
