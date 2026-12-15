"""Rotations, poses and camera projection.

Conventions (from the official Segments.ai sample-format documentation):
  * quaternions are (qx, qy, qz, qw) rotation quaternions;
  * camera extrinsics map the camera frame to the ego frame (translation + rotation), in the declared camera convention;
  * OpenGL camera: +X right, +Y up, +Z backwards (-Z is the look-at direction); OpenCV camera: +X right, +Y down, +Z forward;
  * ego pose maps ego coordinates to world coordinates.
Internally projection works in the OpenCV camera frame.
"""
import math

import numpy as np

from . import distortion as dist

GL_TO_CV = np.diag([1.0, -1.0, -1.0])  # its own inverse: flips Y and Z


def quat_norm(q) -> float:
    return math.sqrt(sum(float(c) ** 2 for c in q))


def quat_to_matrix(q, normalise: bool = True) -> np.ndarray:
    x, y, z, w = (float(c) for c in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n == 0 or not math.isfinite(n):
        raise ValueError("Quaternion has zero or non-finite length.")
    if normalise:
        x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_quat(R: np.ndarray) -> tuple[float, float, float, float]:
    """Inverse of quat_to_matrix (used by tests); returns (qx, qy, qz, qw) with qw >= 0."""
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    q = (x, y, z, w)
    return q if w >= 0 else tuple(-c for c in q)


def ego_to_world(points: np.ndarray, position, quat) -> np.ndarray:
    return np.asarray(points, float) @ quat_to_matrix(quat).T + np.asarray(position, float)


def world_to_ego(points: np.ndarray, position, quat) -> np.ndarray:
    return (np.asarray(points, float) - np.asarray(position, float)) @ quat_to_matrix(quat)


class CameraModel:
    """A calibrated camera: K, camera-to-ego extrinsics, declared convention and distortion."""

    def __init__(self, K, t_cam_in_ego, q_cam_in_ego, convention: str = "OpenGL",
                 distortion_model: str | None = None, coefficients: dict | None = None):
        self.K = np.asarray(K, float)
        self.t = np.asarray(t_cam_in_ego, float)
        R = quat_to_matrix(q_cam_in_ego)
        self.R_cv_to_ego = R @ GL_TO_CV if convention.lower() == "opengl" else R
        self.convention = convention
        self.distortion_model = distortion_model
        self.coefficients = coefficients or {}

    def look_direction_ego(self) -> np.ndarray:
        return self.R_cv_to_ego @ np.array([0.0, 0.0, 1.0])

    def ego_to_camera_cv(self, pts_ego) -> np.ndarray:
        return (np.asarray(pts_ego, float) - self.t) @ self.R_cv_to_ego  # = R^T (p - t)

    def project_ego_points(self, pts_ego, interpretation: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Returns (pixels (N,2), in_front mask). Points behind the camera get NaN pixels."""
        pc = self.ego_to_camera_cv(pts_ego)
        front = pc[:, 2] > 1e-9
        xn = np.where(front, pc[:, 0] / np.where(front, pc[:, 2], 1), np.nan)
        yn = np.where(front, pc[:, 1] / np.where(front, pc[:, 2], 1), np.nan)
        xd, yd = dist.distort(xn, yn, self.distortion_model, self.coefficients, interpretation)
        K = self.K
        u = K[0, 0] * xd + K[0, 1] * yd + K[0, 2]
        v = K[1, 1] * yd + K[1, 2]
        return np.stack([u, v], axis=1), front

    def pixel_rays_ego(self, pixels, interpretation: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Ray origin (camera position in ego) and unit directions in the ego frame."""
        px = np.asarray(pixels, float)
        K = self.K
        yd = (px[:, 1] - K[1, 2]) / K[1, 1]
        xd = (px[:, 0] - K[0, 2] - K[0, 1] * yd) / K[0, 0]
        xn, yn = dist.undistort(xd, yd, self.distortion_model, self.coefficients, interpretation)
        d = np.stack([xn, yn, np.ones_like(xn)], axis=1)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        return self.t.copy(), d @ self.R_cv_to_ego.T
