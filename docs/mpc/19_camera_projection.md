# Lesson 19 — Camera projection and calibration

## Objectives
Understand the pinhole model, intrinsics, lens distortion and why pixels are not metric positions.

## Theory
For a synthetic camera with optical axis Z and a point $(X,Y,Z)$ with $Z>0$:

$$u=f_x X/Z+c_x,\qquad v=f_y Y/Z+c_y.$$

The intrinsic matrix is $K=[[f_x,0,c_x],[0,f_y,c_y],[0,0,1]]$. Focal lengths are measured in pixels; principal point coordinates describe where the optical axis meets the image. The principal point need not equal the geometric image center. Extrinsics describe a transform between frames (lesson 16), while intrinsics describe projection within the camera.

Radial and tangential distortion can make the pinhole model inaccurate, especially near image boundaries. Calibration estimates model parameters from known geometry; reprojection error measures the difference between observed and predicted calibration points. Small reprojection error on training images does not guarantee accuracy everywhere.

Depth ambiguity is fundamental: multiplying X, Y and Z by the same positive factor leaves the projection unchanged. An altitude measurement is not generally a measurement of the depth of an arbitrary observed point.

## Worked example
For a synthetic camera with $f_x=f_y=400$ pixels and principal point (320,240), points (1,0.5,5) and (2,1,10) both project to (400,280). Their depths differ by a factor of two.

## Python lab
```python
import numpy as np
K = np.array([[400,0,320],[0,400,240],[0,0,1.]])
points = np.array([[1,.5,5],[2,1,10]])
h = (K @ points.T).T
uv = h[:,:2]/h[:,2:]
assert np.allclose(uv,[[400,280],[400,280]])
print(uv)
```

## Exercises and solutions
1. What happens if a synthetic image is resized by 0.5? **Answer:** focal lengths and principal point coordinates scale by 0.5 under the corresponding pixel-coordinate convention.
2. Is a 40-pixel error always the same physical displacement? **Answer:** no; depth, intrinsics and geometry matter.
3. Why check held-out calibration images? **Answer:** to assess generalization and reveal model mismatch.

## Completion criteria
Explain intrinsics versus extrinsics and demonstrate scale ambiguity with synthetic points. No operational camera calibration is assumed.

