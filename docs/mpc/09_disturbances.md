# Lesson 09 — Disturbances and model uncertainty

## Objectives
Distinguish process disturbances, measurement error and model mismatch. Understand offset-free and robust MPC.

Actual plant: $x_{k+1}=A_t x_k+B_tu_k+w_k$. Controller uses nominal $A,B$. Feedback corrects prediction errors each sample but cannot guarantee hard constraints under unknown disturbances. If nominal predictions hit a bound, any outward disturbance can violate it.

## Worked example
If the true vehicle accelerates at $0.8u$ due to an actuator gain error, the first nominal prediction for $u=2$ is $[1,2]^T$, but actual state is $[0.8,1.6]^T$. Replanning corrects the state, not the incorrect gain. A persistent acceleration bias can also cause steady-state offset.

Augment a constant disturbance $d_{k+1}=d_k$ with $x_{k+1}=Ax_k+Bu_k+B_dd_k$. Estimate $d$ alongside the state. The steady target must solve $(I-A)x_s-Bu_s=B_dd$ together with output tracking and bounds. For a constant acceleration bias, $B_d=B$, so $u_s=-d$ at rest. This is the basis of offset-free tracking; use a feasible target and penalize deviation from $u_s$ rather than zero if appropriate.

Robust strategies include constraint tightening, tube MPC (nominal prediction plus ancillary feedback and a bounded error set), and scenario/stochastic MPC (probabilistic assumptions). These require explicit uncertainty assumptions.

## Python lab
```python
import numpy as np
from mpc import vehicle,MPC
A,B=vehicle(); c=MPC(A,B,3,np.eye(2),np.array([[.1]]),-2,2)
x=np.zeros(2)
for k in range(25):
    U,_=c.solve(x,[10,0]); u=U[0]
    x=A@x+B@(0.8*u+0.2)
    print(k+1,x)
```
Compare with nominal simulation. Repeat with a one-time disturbance and observe recovery. Add the known bias to predictions by augmenting a constant state as described above.

## Exercises and solutions
1. Is measurement noise the same as process noise? **Answer:** No; measurement noise corrupts observations, process noise changes actual state.
2. Can feedback alone guarantee robust constraint satisfaction? **Answer:** No.
3. If actual acceleration is $u+0.3$, what steady input holds rest? **Answer:** -0.3 m/s².
