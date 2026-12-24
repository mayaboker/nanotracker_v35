# Lesson 07 — PID vs. MPC

## Objectives
Compare tracking, constraints and control effort on identical plants. Do not assume MPC always wins.

For the position controller, use $e=r_p-p$, $\dot e=-v$ for constant reference. A PD controller is a useful PID special case, $u=K_pe-K_dv$. Saturate acceleration to ±2. Integral action can remove constant disturbance bias but requires anti-windup when saturated.

A continuous double integrator with PD has characteristic polynomial $s^2+K_ds+K_p$. Choosing $\omega_n=0.8,\zeta=1$ gives $K_p=0.64,K_d=1.6$. These are starting values, not guaranteed discrete-time optimum.

## Worked example
At $p=4,v=4$, PD gives $0.64(6)-1.6(4)=-2.56$, clipped to -2. MPC gives approximately -1.394 for the lesson 5 settings. Different commands reflect different objectives and horizons.

## Python lab
```python
import numpy as np
from mpc import vehicle, demo
A,B=vehicle(); steps=30
Xm,Um=demo(steps=steps)
x=np.zeros(2); Xp=[x.copy()]; Up=[]
for k in range(steps):
    u=np.clip(.64*(10-x[0])-1.6*x[1],-2,2)
    x=A@x+B[:,0]*u
    Xp.append(x.copy()); Up.append(u)
for name,X,U in [('MPC',Xm,Um),('PD',np.array(Xp),np.array(Up))]:
    print(name,'RMSE',np.sqrt(np.mean((X[:,0]-10)**2)),
          'overshoot',max(0,np.max(X[:,0])-10),'effort',np.sum(U**2))
```
Evaluate settling time using the first sample after which both position error and velocity remain within specified tolerances. For fair comparison tune both controllers on the same objectives, disturbances and constraints, then test on held-out scenarios. A constrained MPC can enforce predicted velocity limits; clipping PD only enforces input bounds.

## Exercises and solutions
1. What does integral windup mean? **Answer:** Integral state accumulates despite actuator saturation, causing delayed recovery.
2. Is lower RMSE always better? **Answer:** Not if it sacrifices constraints, smoothness or safety.
3. Does MPC inherently reject constant bias perfectly? **Answer:** No; offset-free MPC requires suitable disturbance estimation or integral augmentation.
