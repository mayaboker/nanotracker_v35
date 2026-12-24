# Lesson 22 — Discrete-time system identification

## Objectives
Estimate a dynamic model from simulated laboratory data; evaluate one-step and multi-step prediction separately.

## Theory
System identification estimates parameters from input-output observations. For a bench motor or abstract process, a scalar ARX model is $y_{k+1}=ay_k+bu_k+\epsilon_k$. Stack rows $[y_k,u_k]$ into design matrix $\Phi$ and next outputs into $Y$. Least squares solves

$$\hat\theta=\arg\min_\theta\|\Phi\theta-Y\|_2^2.$$

Use a numerically stable least-squares routine, not an explicit inverse. Rank deficiency indicates that parameters cannot be uniquely estimated from the data. Excitation is necessary to distinguish dynamic terms; measurement noise in regressors can bias ordinary least squares. Residuals reveal systematic errors and missing dynamics. Split chronological data into separate training and validation sequences; random row splits can leak correlated information.

One-step prediction uses measured previous outputs. Free-run prediction recursively uses predicted outputs and exposes accumulated errors. An accurate one-step fit is not sufficient proof of good long-horizon prediction.

## Worked example
With noiseless observations $(y,u,y^+)=(0,1,0.3)$ and $(1,0,0.8)$, the model parameters are $b=0.3$ and $a=0.8$. A stable scalar discrete-time model has $|a|<1$.

## Python lab — simulated bench process
```python
import numpy as np
rng = np.random.default_rng(7)
u = rng.normal(size=200)
y = np.zeros(201)
for k in range(200):
    y[k+1]=.8*y[k]+.3*u[k]+rng.normal(0,.01)
Phi=np.column_stack([y[:-1],u])
a,b=np.linalg.lstsq(Phi[:120],y[1:121],rcond=None)[0]
yp=Phi[120:]@np.array([a,b])
free=[y[120]]
for uk in u[120:]: free.append(a*free[-1]+b*uk)
print(a,b,np.sqrt(np.mean((yp-y[121:])**2)))
print('free-run RMSE',np.sqrt(np.mean((np.array(free[1:])-y[121:])**2)))
assert abs(a-.8)<.05 and abs(b-.3)<.05
```

## Exercises and solutions
1. What if all inputs are zero? **Answer:** the input coefficient cannot be estimated from those data.
2. Why use held-out sequences? **Answer:** to test prediction outside the fitting data.
3. Is a fitted model automatically valid in another operating regime? **Answer:** no.

## Completion criteria
Recover the synthetic coefficients, compare prediction errors, and document the assumptions. No airframe identification procedure is included.

