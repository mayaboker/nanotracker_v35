# Lesson 01 — MPC fundamentals

## Objectives
Understand prediction, optimization and feedback; distinguish MPC from PID; derive a discrete vehicle model.

## 1. From reactive to predictive control
PID computes a command from present error, accumulated error and error rate. MPC uses a dynamic model to evaluate candidate future commands and chooses the one with the lowest cost subject to constraints. It still uses feedback: only the first command is applied before measuring again.

```text
reference --> optimizer --> first command --> plant
                 ^                            |
                 +--------- state ------------+
```

## 2. The running example
A vehicle must move from 0 to 10 m and stop. State $x=[p,v]^T$, command $u=a$, sample interval $T=1$ s, acceleration limits $[-2,2]$ m/s². Assuming constant acceleration during each interval, integrate $\dot v=u$ and $\dot p=v$:

$$v_{k+1}=v_k+Tu_k,\qquad p_{k+1}=p_k+Tv_k+\tfrac12 T^2u_k.$$

$$x_{k+1}=Ax_k+Bu_k,\quad A=\begin{bmatrix}1&T\\0&1\end{bmatrix},\quad B=\begin{bmatrix}T^2/2\\T\end{bmatrix}.$$

The reference is $r=[10,0]^T$. A prediction horizon of $N=3$ means three future intervals, not three seconds in general. We choose a cost that trades position error, velocity and acceleration:

$$J=\sum_{i=1}^N[(p_i-10)^2+v_i^2]+0.1\sum_{i=0}^{N-1}u_i^2.$$

Weights encode priorities, not physical energy. Hard bounds restrict allowable commands; the cost only ranks allowable plans.

## 3. Worked example
Starting at rest, acceleration 2 for one second gives $(p,v)=(1,2)$. Repeating gives $(4,4)$. Braking at -2 gives $(7,2)$. Thus MPC can anticipate braking before the target. A prediction is conditional on the assumed commands and model, not a guarantee.

## Python lab
```python
import numpy as np
A = np.array([[1.,1.],[0.,1.]])
B = np.array([.5,1.])
x = np.zeros(2)
for u in [2,2,-2]:
    x = A@x+B*u
    print(x)
```

## Exercises and solutions
1. What happens at $T=0.5$, $x=[1,2]$, $u=-2$? **Answer:** $p=1.75$, $v=1$.
2. Is a cost penalty equivalent to an acceleration limit? **Answer:** No; a penalty discourages large values, a hard bound forbids them.
3. Why include velocity in the state? **Answer:** Position alone cannot predict the next position for a moving vehicle.

Next: express all predicted states as one matrix equation.
