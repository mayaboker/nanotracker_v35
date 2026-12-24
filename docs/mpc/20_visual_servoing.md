# Lesson 20 — Visual servoing fundamentals

## Objectives
Understand image-based versus position-based visual servoing, feature definitions and visual measurement limitations. Practical scope: a fixed laboratory camera and a motorized display stage, with no mobile platform.

## Theory
Visual servoing uses information extracted from images in a feedback loop. IBVS uses image features directly; PBVS uses an estimated spatial pose; hybrid methods combine information from both. A feature vector might contain points, line parameters or region statistics. A feature error is the difference between observed and desired features, not necessarily a physical displacement.

The general measurement model is $s=h(x)$ and a local perturbation is $\delta s\approx J_h\delta x$. The Jacobian describes how small changes in a modeled state affect a measurement. Its rank and conditioning determine which local changes can be distinguished. A feature may disappear, change identity or be corrupted by illumination; a valid numerical measurement is not necessarily a correct observation.

For a stationary bench camera observing a planar display on a motorized linear stage at fixed depth, assume a simplified scalar measurement $s=2x+3$ (arbitrary units). This deliberately removes perspective variation and mobile-camera dynamics. Regulation to a stationary reference can be studied as an ordinary feedback problem on this test fixture.

## Worked example
At stage position x=1, the feature value is 5. A desired feature of 3 corresponds to an error of 2. The feature sensitivity is 2. If the measurement changes by 0.2, this model attributes a 0.1 change to stage position, but that inference fails if the calibration changes.

## Python lab — simulated display stage
```python
x = 1.0
for k in range(20):
    s = 2*x+3
    e = s-3
    u = -.2*e
    x += .5*u # dimensionless bench-stage model
assert abs(x)<.02
print(x)
```
The lab illustrates feedback on a fixed test fixture only. It is not a model of flight or moving-camera target tracking.

## Exercises and solutions
1. Why might a small image error coexist with a large physical uncertainty? **Answer:** projection loses depth and other spatial information.
2. Does a zero feature error establish a safe physical position? **Answer:** no.
3. Why track feature validity separately? **Answer:** stale or incorrect features can produce misleading feedback.

## Completion criteria
Explain IBVS and PBVS, and show feature regulation on the fixed bench-stage example. Identify depth ambiguity and feature-loss risks.

