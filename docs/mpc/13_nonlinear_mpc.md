# Lesson 13 — Nonlinear MPC

## Objectives
Replace linear prediction with nonlinear dynamics, understand nonlinear programming and local solutions.

Consider quadratic drag: $\dot p=v$, $\dot v=u-cv|v|$, with $c=0.1$ in consistent SI units. Use a small sampling step and integrate the nonlinear model. The optimal trajectory is now a nonlinear function of U; the resulting problem is generally not a QP.

Single shooting optimizes inputs and simulates states forward. Multiple shooting optimizes inputs and intermediate states, with equality constraints enforcing dynamics. Sequential quadratic programming (SQP) approximates the nonlinear problem locally by QPs and iterates; nonlinear solvers may converge to local optima, or fail. Use warm starts, appropriate scaling, derivatives and solver-status checks.

## Worked example
At $v=4,u=0$, drag acceleration is -1.6 m/s². With Euler integration at $T=0.1$, next velocity is 3.84 m/s. Unlike the linear model, zero input does not preserve speed.

## Python lab: single shooting
```python
import numpy as np
from scipy.optimize import minimize
T=.2; N=15

def f(x,u):
    p,v=x
    return x+T*np.array([v,u-.1*v*abs(v)])

def predict(x,U):
    X=[]
    for u in U:
        x=f(x,u); X.append(x)
    return np.array(X)

def cost(U,x):
    X=predict(x,U)
    return np.sum((X-[10,0])**2)+.1*np.sum(U**2)

x=np.zeros(2); guess=np.zeros(N)
for k in range(60):
    result=minimize(cost,guess,args=(x,),method='SLSQP',
                    bounds=[(-2,2)]*N,options={'maxiter':100,'ftol':1e-7})
    if not result.success:
        raise RuntimeError(result.message)
    x=f(x,result.x[0]); guess=np.r_[result.x[1:],result.x[-1]]
    print(k+1,x)
```
Euler is chosen for simplicity; smaller steps or RK4 improve accuracy. State constraints can be added as nonlinear inequalities evaluated on predicted states. This lab has input bounds only.

## Exercises and solutions
1. Why not use the fixed matrix G? **Answer:** Nonlinear dynamics violate superposition.
2. Why warm start? **Answer:** Consecutive solutions are often similar, so a shifted previous solution can reduce iterations.
3. Is SLSQP guaranteed to find a global optimum? **Answer:** No for a general nonconvex problem.
