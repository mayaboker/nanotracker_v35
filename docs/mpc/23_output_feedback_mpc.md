# Lesson 23 — Output-feedback MPC

## Objectives
Extend the earlier 1D cart from full-state measurement to position-only sensing. Understand estimated-state feedback and its limitations.

## Theory
MPC requires a prediction initial condition, but measurements may contain only a subset of the state. For a known linear model an observer uses the prediction and measurement innovation:

$$\hat x^-_{k+1}=A\hat x_k+Bu_k,\quad \hat x_{k+1}=\hat x^-_{k+1}+L(y_{k+1}-C\hat x^-_{k+1}).$$

The error evolves, in the noiseless model, as $(I-LC)A$ times the previous error. A stable observer requires eigenvalues inside the unit circle. The MPC then uses $\hat x_k$ instead of $x_k$. This is a certainty-equivalent design; estimation error is not explicitly included in the nominal constraints. For unconstrained linear regulation the separation principle provides useful guarantees under standard assumptions, but constrained MPC does not inherit a universal separation guarantee.

## Worked example
With predicted cart state (2,1), measured position 2.4 and observer gain $(0.5,0.2)^T$, innovation is 0.4 and corrected state is (2.2,1.08).

## Python lab — compare full and estimated state on a 1D cart
Uses SciPy only. The cart is not a mobile visual guidance model.
```python
import numpy as np
from scipy.optimize import minimize
A=np.array([[1.,1],[0,1]]); B=np.array([.5,1.]); C=np.array([1.,0])
L=np.array([.7,.2]); N=3
assert max(abs(np.linalg.eigvals((np.eye(2)-np.outer(L,C))@A)))<1

def cost(U,x):
    j=0.
    for u in U:
        x=A@x+B*u
        j+=(x[0]-10)**2+x[1]**2+.1*u*u
    return j

def run(estimated):
    rng=np.random.default_rng(9)
    x=np.zeros(2); xhat=x.copy(); errors=[]
    for k in range(25):
        res=minimize(cost,np.zeros(N),args=(xhat if estimated else x,),bounds=[(-2,2)]*N,method='L-BFGS-B')
        assert res.success,res.message
        u=res.x[0]; x=A@x+B*u
        y=x[0]+rng.normal(0,.1)
        xp=A@xhat+B*u; xhat=xp+L*(y-C@xp)
        errors.append(x[0]-10)
    return np.sqrt(np.mean(np.square(errors)))
print('full-state / estimated-state RMSE',run(False),run(True))
```

## Exercises and solutions
1. Why use the applied input in the observer? **Answer:** otherwise the predicted evolution is inconsistent with the plant.
2. Can an observer recover arbitrary missing states? **Answer:** only where the model and measurements provide adequate information.
3. Do nominal constraints guarantee true state bounds? **Answer:** no, estimation and model errors must be addressed separately.

## Completion criteria
Run both cart cases and explain the performance difference. Repeat with increased measurement noise.

