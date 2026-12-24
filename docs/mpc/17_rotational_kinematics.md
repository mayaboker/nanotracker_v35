# Lesson 17 — Rotational kinematics and attitude representation

## Objectives
Understand Euler angles, rotation matrices, unit quaternions, angular velocity and singularities.

## Theory
Attitude describes orientation, not angular velocity. A rotation matrix belongs to SO(3), a three-dimensional manifold embedded in nine matrix entries. Euler angles use three ordered rotations; changing the order changes the result. For the common intrinsic ZYX convention, $R=R_z(\psi)R_y(\theta)R_x(\phi)$. At pitch ±90°, the representation loses one independent coordinate (gimbal lock), even though the physical orientation remains valid.

A quaternion is $q=(w,\mathbf v)$ with $w^2+\|\mathbf v\|^2=1$. A rotation by angle $\alpha$ about unit axis $n$ is represented by $q=(\cos(\alpha/2),n\sin(\alpha/2))$. Both $q$ and $-q$ represent the same orientation. Quaternion multiplication composes rotations; it is not elementwise multiplication.

For a rotating rigid body, angular velocity and Euler angle derivatives are generally different. The relationship depends on attitude and the chosen convention. A constant orientation implies zero angular velocity, but a nonzero attitude does not imply a nonzero rate. Differencing wrapped Euler angles without handling discontinuities can create spurious rates.

## Worked example
A 90° rotation about z has scalar-first quaternion $(\sqrt{2}/2,0,0,\sqrt{2}/2)$. A change from yaw 179° to −179° represents a shortest angular displacement of +2°, not −358°.

## Python lab
```python
import numpy as np
from scipy.spatial.transform import Rotation as Rot
r = Rot.from_euler('z',90,degrees=True)
print(r.as_matrix(),r.as_quat()) # SciPy uses x,y,z,w by default
assert np.allclose(r.apply([1,0,0]),[0,1,0])
assert np.allclose(Rot.from_quat(-r.as_quat()).as_matrix(),r.as_matrix())
d = (np.deg2rad(-179-179)+np.pi)%(2*np.pi)-np.pi
assert np.isclose(np.rad2deg(d),2)
```

## Exercises and solutions
1. Why normalize a quaternion? **Answer:** numerical errors can move it off the unit sphere.
2. Is quaternion subtraction a globally meaningful orientation error? **Answer:** no; sign ambiguity and manifold geometry must be respected.
3. Does attitude telemetry provide instantaneous angular rate? **Answer:** not directly; sampled orientation changes only provide indirect information under additional assumptions.

## Completion criteria
Convert equivalent synthetic rotations between representations and explain the difference between orientation and rate.

