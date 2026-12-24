# Lesson 03 — Unconstrained optimization

## Objectives
Convert tracking cost into a quadratic form and solve it analytically.

Let $\bar Q=I_N\otimes Q$, $\bar R=I_N\otimes R$, and $r$ denote the stacked reference. Define $e=Fx-r$. Then

$$J=(e+GU)^T\bar Q(e+GU)+U^T\bar RU.$$

Expanding:

$$J=U^T(G^T\bar QG+\bar R)U+2e^T\bar QGU+e^T\bar Qe.$$

Drop the constant term (it does not affect the minimizer):

$$\min_U\frac12 U^THU+q^TU,\quad H=2(G^T\bar QG+\bar R),\quad q=2G^T\bar Qe.$$

The gradient is $HU+q$. At the unconstrained optimum it is zero, hence $U^*=-H^{-1}q$. Use a linear solve, not explicit inversion. If $Q\succeq0,R\succ0$, the Hessian is positive definite and the solution unique.

## Worked example
For the running vehicle with $Q=I_2,R=0.1,N=3$:

$$H=\begin{bmatrix}23.7&13&4.5\\13&9.2&3.5\\4.5&3.5&2.7\end{bmatrix},\quad q=[-90,-40,-10]^T.$$

The unconstrained optimum can exceed acceleration bounds. The optimum is where the gradient vanishes; adding bounds changes that condition.

## Python lab
```python
import numpy as np
from mpc import vehicle,prediction
A,B=vehicle(); F,G=prediction(A,B,3)
H=2*(G.T@G+.1*np.eye(3)); q=2*G.T@(-np.tile([10,0],3))
U=np.linalg.solve(H,-q)
print('U:',U,'gradient:',H@U+q)
print('prediction:',(G@U).reshape(3,2))
print('eigenvalues:',np.linalg.eigvalsh(H))
```

## Exercises and solutions
1. Why discard $e^T\bar Qe$? **Answer:** It is independent of $U$.
2. What happens if reference and current state are zero? **Answer:** $q=0$, $U^*=0$.
3. What if $R=0$? **Answer:** Uniqueness then depends on whether $G^T\bar QG$ is positive definite.
4. Why not clip the unconstrained answer? **Answer:** Off-diagonal Hessian terms couple decisions; clipping one variable changes the optimal values of the others.
