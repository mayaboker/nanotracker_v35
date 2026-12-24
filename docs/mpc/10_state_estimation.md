# Lesson 10 — State estimation with Kalman filtering

## Objectives
Estimate velocity from noisy position measurements and integrate estimation with MPC.

Use $x_{k+1}=Ax_k+Bu_k+w_k$, $z_k=Cx_k+n_k$, $C=[1,0]$. Assume zero-mean independent noises with covariances $W,V$. The pair $(A,C)$ is observable for nonzero T because $[C;CA]$ has rank 2.

Prediction: $\hat x^- = A\hat x+Bu$, $P^-=APA^T+W$.

Measurement update: $S=CP^-C^T+V$, $K=P^-C^TS^{-1}$, $\hat x=\hat x^-+K(z-C\hat x^-)$.

Use Joseph covariance update $P=(I-KC)P^-(I-KC)^T+KVK^T$ for numerical robustness. Do not confuse estimator covariances with MPC cost weights.

## Worked example
With $\hat x^-=[1,2]^T$, $P^-=I$, $V=0.25$ and $z=0.8$, $K=[0.8,0]^T$. Innovation is -0.2, corrected estimate $[0.84,2]^T$. Velocity is corrected indirectly when the covariance has nonzero position-velocity correlation.

## Python lab
```python
import numpy as np
from mpc import vehicle,MPC
rng=np.random.default_rng(42)
A,B=vehicle(); C=np.array([[1.,0.]])
W=np.diag([.01,.01]); V=np.array([[.25]])
c=MPC(A,B,3,np.eye(2),np.array([[.1]]),-2,2)
x=np.zeros(2); xhat=x.copy(); P=np.eye(2)
for k in range(30):
    U,_=c.solve(xhat,[10,0]); u=U[0]
    x=A@x+B@u+rng.multivariate_normal(np.zeros(2),W)
    z=C@x+rng.normal(0,.5,size=1)
    xp=A@xhat+B@u; Pp=A@P@A.T+W
    K=np.linalg.solve(C@Pp@C.T+V,C@Pp).T
    xhat=xp+K@(z-C@xp)
    M=np.eye(2)-K@C; P=M@Pp@M.T+K@V@K.T
    print(k+1,x,xhat)
```
In a real implementation account for timestamps and input actually applied, and gate invalid measurements. The lab assumes synchronous measurements and known noise covariances.

## Exercises and solutions
1. What happens when V increases? **Answer:** The estimator generally trusts measurements less.
2. Can you estimate velocity from position alone? **Answer:** Yes for this observable dynamic model.
3. Does Kalman filtering guarantee hard state constraints? **Answer:** No; estimation error must be included in robust or probabilistic constraints.
