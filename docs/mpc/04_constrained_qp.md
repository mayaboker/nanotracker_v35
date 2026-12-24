# Lesson 04 — Constrained quadratic programming

## Objectives
Express input and state constraints as linear inequalities; understand active sets and KKT conditions.

Standard form: minimize $\frac12 U^THU+q^TU$ subject to $l\le CU\le h$. Input bounds use $C=I$. State bounds become $X_{min}-Fx\le GU\le X_{max}-Fx$. Stack both sets of rows. Unlike input bounds, condensed state-bound right-hand sides change with the current state.

## How a solver finds the answer
Write inequalities as $DU\le b$. The Lagrangian is $L=\frac12U^THU+q^TU+\lambda^T(DU-b)$. The KKT conditions for convex QP are:

- Stationarity: $HU+q+D^T\lambda=0$.
- Primal feasibility: $DU\le b$.
- Dual feasibility: $\lambda\ge0$.
- Complementary slackness: $\lambda_i(D_iU-b_i)=0$.

For a guessed active set $W$, solve

$$\begin{bmatrix}H&D_W^T\\D_W&0\end{bmatrix}\begin{bmatrix}U\\\lambda_W\end{bmatrix}=\begin{bmatrix}-q\\b_W\end{bmatrix}.$$

An active-set solver adds blocking constraints or removes constraints with invalid multipliers until these conditions hold. OSQP instead uses ADMM, alternating a linear-system solve, projection onto bounds, and dual updates until residuals are small. These are different algorithms for the same QP.

## Worked example
For lesson 3 with $-2\le U_i\le2$, test $U=[2,2,-2]^T$. Its gradient is $[-25.6,-2.6,0.6]^T$. At upper bounds the gradient must be nonpositive; at lower bounds it must be nonnegative. Thus all KKT signs hold and strict convexity guarantees the optimum. Multipliers are $25.6,2.6,0.6$ for the three active inequalities.

## Python lab
```python
import numpy as np
from mpc import MPC,vehicle
A,B=vehicle()
c=MPC(A,B,3,np.eye(2),np.array([[.1]]),-2,2)
U,X=c.solve(np.zeros(2),[10,0]); print(U.ravel(),X)
c2=MPC(A,B,3,np.eye(2),np.array([[.1]]),-2,2,[-np.inf,-3],[np.inf,3])
U,X=c2.solve(np.zeros(2),[10,0]); print(U.ravel(),X)
assert np.max(np.abs(X[:,1])) <= 3+1e-5
```

## Exercises and solutions
1. Derive the first velocity bound row. **Answer:** $v_{min}-v_0\le u_0\le v_{max}-v_0$ for $T=1$.
2. Is an infeasible QP evidence of a solver bug? **Answer:** Not necessarily; constraints may conflict.
3. Can an inactive inequality have a positive multiplier? **Answer:** No, by complementary slackness.
