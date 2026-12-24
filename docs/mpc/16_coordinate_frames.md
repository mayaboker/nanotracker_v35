# Lesson 16 — Coordinate systems and reference frames

## Objectives
Distinguish a physical vector from its coordinate representation, compose rotations, and understand camera extrinsics. Examples use synthetic points and a stationary laboratory camera, not a flight guidance law.

## Theory
A frame is an origin and three basis vectors. A vector can have different coordinates in two frames without changing physically. Let $R_{AB}$ map coordinates from frame B to frame A. Then

$$v_A=R_{AB}v_B,\quad R_{BA}=R_{AB}^T.$$

A proper rotation satisfies $R^TR=I$ and $\det R=1$. For points, origins matter: $p_A=R_{AB}p_B+t_{AB}$. The translation is the origin of B expressed in A. Composition follows the frame indices:

$$R_{AC}=R_{AB}R_{BC},\quad t_{AC}=R_{AB}t_{BC}+t_{AB}.$$

A homogeneous transform packages rotation and translation into a 4×4 matrix with bottom row `[0,0,0,1]`. Translation affects points, not free direction vectors. An active rotation moves a vector; a passive transformation changes the basis in which it is expressed. The matrix can look identical but its interpretation differs.

World, body and optical frames need not share axis conventions. Camera calibration describes the camera's orientation and position relative to another frame. Do not assume the telemetry convention or the camera mounting convention from their names alone.

## Worked example
A laboratory frame B is rotated 90° counterclockwise around the z axis relative to A. Its origin is at (2,0,0) in A. The point (1,0,0) in B is therefore (2,1,0) in A. A direction (1,0,0) maps to (0,1,0), without translation.

## Python lab
```python
import numpy as np
R = np.array([[0,-1,0],[1,0,0],[0,0,1.]])
t = np.array([2.,0,0])
p = np.array([1.,0,0])
q = R @ p + t
assert np.allclose(q,[2,1,0])
assert np.allclose(R.T @ (q-t),p)
assert np.allclose(R.T @ R,np.eye(3))
assert np.isclose(np.linalg.det(R),1)
print(q)
```

## Exercises and solutions
1. Is $R^{-1}=R^T$ true for every matrix? **No**, only orthogonal matrices have this property.
2. Why does transform order matter? **Answer:** rotations generally do not commute, and translations are expressed in specific bases.
3. What is the inverse translation? **Answer:** $-R^Tt$.

## Completion criteria
Explain the direction of each transform and verify a round trip on synthetic points. Treat actual mounting and telemetry conventions as unverified.

