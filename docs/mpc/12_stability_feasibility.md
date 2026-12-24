# Lesson 12 — Stability and recursive feasibility

## Objectives
Understand why successful finite-horizon optimization alone is insufficient for stability guarantees.

For regulation around an admissible equilibrium, write error dynamics $e^+=Ae+B\delta u$. Choose stage cost $\ell=e^TQe+\delta u^TR\delta u$ and terminal cost $V_f=e_N^TPe_N$. A terminal feedback $\delta u=-Ke$ can be derived from the discrete algebraic Riccati equation:

$$P=A^TPA-A^TPB(R+B^TPB)^{-1}B^TPA+Q.$$
$$K=(R+B^TPB)^{-1}B^TPA.$$

The closed-loop terminal cost difference is $V_f((A-BK)e)-V_f(e)=-\ell(e,-Ke)$ for the LQR solution. For constrained MPC, choose a terminal set invariant under this feedback and satisfying constraints. Shifting the previous optimal plan and appending the terminal feedback then provides a feasible candidate at the next step under nominal dynamics. Its cost decreases by at least the stage cost, establishing the usual nominal stability argument under appropriate positive-definiteness and feasibility assumptions.

Our shared code penalizes states 1 through N rather than 0 through N-1. For the standard stability proof use the equivalent objective with weights Q on steps 1 through N-1, terminal P on step N, and omit the fixed current-state term. `Qf=P` implements this convention. Adding P without an invariant terminal set does not alone establish constrained recursive feasibility.

## Worked example and lab
```python
import numpy as np
from scipy.linalg import solve_discrete_are
from mpc import vehicle,MPC
A,B=vehicle(); Q=np.eye(2); R=np.array([[.1]])
P=solve_discrete_are(A,B,Q,R)
K=np.linalg.solve(R+B.T@P@B,B.T@P@A)
print(P,K,np.linalg.eigvals(A-B@K))
c=MPC(A,B,3,Q,R,-2,2,Qf=P)
x=np.zeros(2)
for k in range(15):
    U,_=c.solve(x,[10,0]); x=A@x+B@U[0]; print(x)
```
To enforce terminal equality $x_N=r$, set the last state-bound rows to r (both lower and upper). This is a restrictive invariant terminal set for a feasible equilibrium; too short a horizon may make it infeasible. Soft constraints add nonnegative slack with a penalty; never soften hard safety limits merely to make the optimizer succeed.

## Exercises and solutions
1. Does one successful QP imply future feasibility? **Answer:** No.
2. Why append terminal feedback to a shifted sequence? **Answer:** To construct a feasible plan for the next sample.
3. If velocity is 10 m/s and maximum braking 2 m/s², stopping distance? **Answer:** 25 m under ideal continuous dynamics; a closer hard position limit may already be infeasible.
