# Lesson 05 — Receding horizon control

## Objectives
Execute the first command only, update the state and repeat; understand feedback and moving horizons.

At each $k$: measure $x_k$, construct $q_k=2G^T\bar Q(Fx_k-r)$, solve QP, apply $u_k=U^*_{0|k}$, repeat. For linear time-invariant dynamics, fixed weights and horizon, $H,F,G$ remain fixed. The predicted future plan may be different every iteration even with perfect dynamics, because new future time enters the horizon.

## Three verified iterations
Using the common vehicle, $T=1,N=3,Q=I,R=0.1$ and input bounds ±2:

| k | measured p,v | q | optimal U | first applied u |
|---|---|---|---|---|
| 0 | 0,0 | -90,-40,-10 | 2,2,-2 | 2 |
| 1 | 1,2 | -25,-6,1 | 2,-1.509135,-1.747419 | 2 |
| 2 | 4,4 | 58,36,14 | -1.394237,-1.685584,-0.676439 | -1.394237 |

At iteration 0, predicted states are $(1,2),(4,4),(7,2)$. At iteration 1 they are approximately $(4,4),(7.245,2.491),(8.863,0.743)$. At iteration 2 they are $(7.303,2.606),(9.066,0.920),(9.648,0.244)$. The actual third state is $(7.303,2.606)$, not $(7,2)$.

```text
k=0: [ 2    2   -2 ]
k=1:      [ 2   -1.509 -1.747 ]
k=2:            [ -1.394 -1.686 -0.676 ]
actual: 2    2    -1.394 ...
```

## Python lab
```python
from mpc import demo
X,U=demo(steps=8)
for k,x in enumerate(X):
    print(k,x, U[k] if k<len(U) else 'end')
```

Expected position at time 8: about 9.99236 m; velocity 0.00830 m/s. No overshoot occurs in this particular example, not a general guarantee.

## Disturbance experiment
If after the first command the measured state is $[0.8,1.6]$ instead of $[1,2]$, use that measurement in $q_1$. MPC corrects the plan; it does not assume that its previous prediction was true.

## Exercises and solutions
1. Why not execute all commands? **Answer:** It would be open-loop during the horizon and unable to react to new information.
2. What changes if hard state constraints are included? **Answer:** The bounds in the QP also depend on current state.
3. Is the prediction horizon a delay? **Answer:** No; the first command is applied immediately after solving.
