# Lesson 25 — Nonlinear system linearization

## Objectives
Derive local perturbation models with Taylor expansion, discretize a continuous model, and quantify approximation error.

## Theory
For continuous dynamics $\dot x=f(x,u)$, choose a nominal operating point $(\bar x,\bar u)$. A first-order expansion gives

$$f(x,u)\approx f(\bar x,\bar u)+A_c(x-\bar x)+B_c(u-\bar u),$$

where $A_c=\partial f/\partial x$ and $B_c=\partial f/\partial u$. At an equilibrium $f(\bar x,\bar u)=0$; otherwise the affine term cannot be silently dropped when using a fixed operating point. For a dynamically consistent nominal trajectory, subtract its evolution to obtain local perturbation dynamics.

Forward Euler gives $A_d\approx I+TA_c$, $B_d\approx TB_c$. Exact zero-order-hold discretization of a constant linear model uses $A_d=e^{A_cT}$ and $B_d=\int_0^T e^{A_c\tau}B_c\,d\tau$. Linearizing a discrete nonlinear transition directly gives its own discrete Jacobians. These are not necessarily identical to Euler-discretized continuous Jacobians.

## Worked example — pendulum on a laboratory stand
For a normalized pendulum, $\dot\theta=\omega$, $\dot\omega=-\sin\theta-0.2\omega+u$. At the hanging equilibrium $(0,0,0)$:

$$A_c=\begin{bmatrix}0&1\\-1&-0.2\end{bmatrix},\quad B_c=\begin{bmatrix}0\\1\end{bmatrix}.$$

At 0.1 rad the restoring-term approximation error $|\theta-\sin\theta|$ is about 0.000167. At 1 rad it is about 0.159. Local accuracy worsens with distance from the operating point.

## Python lab
```python
import numpy as np
from scipy.linalg import expm

def f(x,u): return np.array([x[1],-np.sin(x[0])-.2*x[1]+u])
x=np.zeros(2); eps=1e-6
A=np.column_stack([(f(x+eps*d,0)-f(x-eps*d,0))/(2*eps) for d in np.eye(2)])
B=((f(x,eps)-f(x,-eps))/(2*eps))[:,None]
assert np.allclose(A,[[0,1],[-1,-.2]])
assert np.allclose(B,[[0],[1]])
M=np.block([[A,B],[np.zeros((1,3))]])
Md=expm(.1*M)
print('Ad',Md[:2,:2],'Bd',Md[:2,2:])
for theta in [.1,.5,1.]: print(theta,abs(theta-np.sin(theta)))
```

## Exercises and solutions
1. Why use a central finite difference? **Answer:** it cancels the first-order truncation error for smooth functions.
2. Is the equilibrium Jacobian valid everywhere? **Answer:** no; approximation error increases with deviations.
3. Why retain an affine term away from equilibrium? **Answer:** the nominal derivative is not zero.

## Completion criteria
Derive analytical Jacobians, verify numerically and plot or tabulate approximation error across operating points. This laboratory pendulum example prepares for lesson 26 on time-varying linear models.

