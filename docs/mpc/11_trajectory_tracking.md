# Lesson 11 — Reference trajectory tracking

## Objectives
Move from fixed setpoints to time-varying position and velocity references.

At sample k define $r=[r_{k+1}^T,\dots,r_{k+N}^T]^T$. The Hessian is unchanged and $q_k=2G^T\bar Q(Fx_k-r)$. Knowing future references lets MPC anticipate motion. A dynamically consistent reference satisfies $r_{i+1}=Ar_i+Bu_{ref,i}$; otherwise exact tracking may be impossible.

To track feedforward inputs, replace $U^T\bar RU$ with $(U-U_{ref})^T\bar R(U-U_{ref})$. Add $-2\bar RU_{ref}$ to q. This is particularly useful when steady input is nonzero.

## Worked example
For a target moving at 1 m/s with $p_r(t)=t$, at k=5 and N=3 the stacked reference is $[6,1,7,1,8,1]^T$. At perfect tracking with zero acceleration, $Fx=r$, so $q=0$ and $U=0$ is optimal.

## Python lab
```python
import numpy as np
from mpc import vehicle,MPC
A,B=vehicle(); N=5
c=MPC(A,B,N,np.eye(2),np.array([[.1]]),-2,2)
x=np.zeros(2)
for k in range(25):
    t=k+np.arange(1,N+1)
    r=np.column_stack([t,np.ones(N)])
    U,X=c.solve(x,r); x=A@x+B@U[0]
    print(k+1,x,x[0]-(k+1))
```
Try a smooth sinusoidal position reference and derive its velocity and acceleration analytically. Note that continuous sinusoidal samples are not exactly consistent with piecewise constant acceleration; the discrepancy shrinks with sampling interval.

## Exercises and solutions
1. Why include reference velocity? **Answer:** Tracking position alone may allow inappropriate speed.
2. Can the reference demand more acceleration than the bounds? **Answer:** Yes, but tracking will necessarily be imperfect.
3. Which part of QP changes when only reference changes? **Answer:** q; not H or fixed bounds.
