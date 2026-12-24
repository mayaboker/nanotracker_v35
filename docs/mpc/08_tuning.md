# Lesson 08 — MPC tuning

## Objectives
Understand horizon, sampling time, weights, scaling and input smoothness.

- $Q$ penalizes state error. Increasing position weight favors rapid tracking; increasing velocity weight encourages braking and slower motion toward a stationary target.
- $R$ penalizes input magnitude. Increasing it generally reduces effort; it is not a direct penalty on changes in commands.
- $N T$ is the prediction duration. Longer horizons can anticipate constraints but increase computational work.
- $T$ determines discretization and control update frequency. Rebuild model and weights appropriately when it changes.

For states with different units, normalize errors by acceptable scales: $Q=\operatorname{diag}(1/e_{p,max}^2,1/e_{v,max}^2)$. This is an initial weighting heuristic, not a universal tuning rule.

## Worked example: command smoothness
To penalize command increments, define $\Delta U=DU-d$, where $D$ is the block first-difference matrix with identity diagonal and negative identity subdiagonal, and $d=[u_{k-1},0,\dots]^T$. Add $\Delta U^T S_b\Delta U$ to cost. Then $H\leftarrow H+2D^TS_bD$, $q\leftarrow q-2D^TS_bd$. Rate bounds are $\Delta U_{min}+d\le DU\le\Delta U_{max}+d$.

## Python lab
```python
import numpy as np
from mpc import demo
for N in [2,3,8]:
    for r in [.01,.1,1.,10.]:
        X,U=demo(N=N,steps=30,R=np.array([[r]]))
        print(N,r,np.mean((X[:,0]-10)**2),np.sum(U**2),
              np.max(np.abs(np.diff(U[:,0]))))
```
Plot the tradeoff between error and effort. Hold other parameters fixed while varying one parameter. Then evaluate combined changes and use a test suite with varying initial states.

## Exercises and solutions
1. If $T=0.1$ and $N=20$, what is prediction duration? **Answer:** 2 seconds.
2. How do you directly limit jerk? **Answer:** Bound $\Delta u/T$ for acceleration input.
3. Does scaling every cost weight by the same positive constant change the exact optimum? **Answer:** No, though numerical conditioning/tolerances may change solver behavior.
