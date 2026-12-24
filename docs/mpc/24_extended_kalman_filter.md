# Lesson 24 — State estimation beyond the linear Kalman filter

## Objectives
Understand nonlinear prediction, measurement Jacobians, covariance propagation and innovation consistency.

## Theory
For $x_{k+1}=f(x_k,u_k)+w_k$, $z_k=h(x_k)+v_k$, the extended Kalman filter (EKF) propagates a nonlinear mean and a locally linear covariance. Let $F_k=\partial f/\partial x$ at the previous estimate and $H_k=\partial h/\partial x$ at the predicted estimate.

$$\hat x^-=f(\hat x,u),\quad P^-=FPF^T+W$$
$$r=z-h(\hat x^-),\quad S=HP^-H^T+V$$
$$K=P^-H^TS^{-1},\quad \hat x=\hat x^-+Kr.$$

Use the Joseph covariance update $(I-KH)P^-(I-KH)^T+KVK^T$. The EKF approximates uncertainty by a local Gaussian model; strong nonlinearity, poor initialization and incorrect noise models can cause divergence. Normalized innovation squared is $r^TS^{-1}r$, a diagnostic whose expected distribution depends on the assumptions. Differentiating independent noisy measurements amplifies noise: the variance of a first difference divided by T is $2\sigma^2/T^2$.

## Worked example — nonlinear bench sensor
A positive displacement x is measured by $h(x)=x^2$. At predicted x=2, predicted variance 0.25 and measurement variance 1, the Jacobian is 4, S=5, K=0.2. For measurement 5, innovation is 1 and updated x=2.2. Without a positive-domain assumption, x and −x are indistinguishable from this sensor alone.

## Python lab
```python
import numpy as np
rng=np.random.default_rng(5)
x=1.5; xhat=1.; P=.2; W=.001; V=.04
for k in range(50):
    x+=rng.normal(0,np.sqrt(W))
    z=x*x+rng.normal(0,np.sqrt(V))
    xp=xhat; Pp=P+W; H=2*xp
    S=H*Pp*H+V; K=Pp*H/S
    r=z-xp*xp; xhat=xp+K*r
    P=(1-K*H)**2*Pp+K*K*V
    assert P>=0
print('true, estimate, std',x,xhat,np.sqrt(P))
```

## Exercises and solutions
1. Why is an EKF not exactly a linear KF? **Answer:** the mean uses nonlinear functions and covariance uses local derivatives.
2. What happens near x=0 for the square sensor? **Answer:** its first derivative vanishes, reducing local information.
3. Can smaller measurement covariance resolve sign ambiguity? **Answer:** no.

## Completion criteria
Reproduce the scalar update by hand, run the simulation and explain why uncertainty and observability are distinct concepts.

