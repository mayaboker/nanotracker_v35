# Lesson 15 — Multivariable MPC

## Objectives
Extend MPC to multiple states and control inputs, exploit coupled constraints, and complete a simulation capstone.

Consider a planar point robot with $x=[p_x,v_x,p_y,v_y]^T$ and $u=[a_x,a_y]^T$. Use $A=\operatorname{diag}(A_1,A_1)$ and $B=\operatorname{diag}(B_1,B_1)$ where $A_1,B_1$ are 1D vehicle matrices. The same prediction derivation works without modification. For N=10, F is 40×4, G is 40×20, and H is 20×20. This plant is dynamically decoupled, but constraints can couple its axes.

A componentwise bound $|a_x|,|a_y|\le2$ allows a resultant acceleration of $2\sqrt2$. To enforce an approximate shared budget, use $|a_x|+|a_y|\le2$, equivalent to four linear inequalities with all sign combinations. This is conservative relative to the circular constraint $\|u\|_2\le2$. The circular constraint requires a conic or nonlinear formulation, or a suitable polygon approximation.

## Worked example
For $u=[1.5,1.5]$, each component respects ±2 but the norm is 2.121, so it violates a total acceleration limit of 2. This illustrates why independently controlling each axis can be insufficient.

## Python lab
```python
import numpy as np
from scipy.linalg import block_diag
from mpc import vehicle,MPC
A1,B1=vehicle(.2); A=block_diag(A1,A1); B=block_diag(B1,B1)
c=MPC(A,B,15,np.diag([1,1,1,1]),.1*np.eye(2),-2,2)
x=np.zeros(4); ref=[5,0,3,0]
for k in range(60):
    U,X=c.solve(x,ref); x=A@x+B@U[0]; print(k,x)
```
The lab implements componentwise limits only. To add the shared budget, let `S=np.array([[1,1],[1,-1],[-1,1],[-1,-1]])`; append `np.kron(np.eye(N),S)` to the solver constraint matrix and append lower bounds -infinity and upper bounds 2 for each row in both setup and bounds update. This is an extension exercise, not implemented in the shared class.

## Capstone
Simulate a planar mobile robot point model following a smooth reference trajectory. Add velocity bounds, noisy position observations and a constant disturbance. Compare independent PD against MPC with a coupled acceleration budget. Report tracking RMSE, peak acceleration, constraint violations, settling time where relevant, and p99 solver latency. Plot actual and predicted paths. Separate nominal and disturbed runs. Document sampling period, model assumptions, weights and solver tolerances. Use the estimator from lesson 10 generalized to four states. The model is a point robot, not a full nonholonomic vehicle; do not assume arbitrary lateral acceleration on a wheeled platform.

## Exercises and solutions
1. Why can MIMO MPC outperform separate loops? **Answer:** It can optimize jointly under cross-coupled dynamics and constraints.
2. If N=20, n=6, m=3, what is H size? **Answer:** 60×60.
3. How do you enforce a shared L1 acceleration budget? **Answer:** Add all sign-combination inequalities at every prediction step.

## Further study
Study controllability, observability, LQR, convex optimization, robust invariant sets and nonlinear numerical integration. Useful textbooks: Rawlings, Mayne and Diehl, *Model Predictive Control: Theory, Computation, and Design*; Boyd and Vandenberghe, *Convex Optimization*. For implementation, consult NumPy, SciPy and OSQP documentation for your installed versions.
