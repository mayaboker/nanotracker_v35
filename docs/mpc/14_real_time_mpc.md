# Lesson 14 — Real-time MPC

## Objectives
Understand latency budgets, solver choice, warm starts and fault handling.

If T=10 ms, sensing, estimation, optimization, communication and actuation must fit the timing budget. Average latency is insufficient; measure p95, p99, maximum observed latency and deadline misses. A finite benchmark does not prove worst-case execution time.

For linear MPC, condensing reduces optimization variables but often creates dense matrices as horizon grows. Sparse formulations preserve temporal structure. Reuse fixed matrices, solver setup and factorization when possible; update q and bounds only. OSQP provides warm starts; active-set methods may excel for small problems; interior-point solvers can be suitable for larger structured problems. For nonlinear MPC consider SQP and real-time iteration approaches. Select through benchmarking on the actual target, not solver reputation alone.

## Worked example
At 100 Hz with a 10 ms period, if sensing and estimation use 2 ms and communication uses 1 ms, at most 7 ms remain for optimization plus overhead and safety margin. A 9 ms solver call misses this budget despite being under the period alone.

## Python lab
```python
import numpy as np
from time import perf_counter_ns
from mpc import MPC,vehicle
A,B=vehicle(.05)
for N in [5,10,20,40]:
    c=MPC(A,B,N,np.eye(2),np.array([[.1]]),-2,2)
    x=np.zeros(2); times=[]
    for k in range(520):
        ref=[10*np.sin(k/80),0]
        t=perf_counter_ns(); U,_=c.solve(x,ref)
        elapsed=(perf_counter_ns()-t)/1e6
        x=A@x+B@U[0]
        if k>=20: times.append(elapsed)
    print(N,'median,p95,p99,max ms',np.percentile(times,[50,95,99,100]),
          'misses at 5ms',np.sum(np.array(times)>5))
```
This measures optimization and associated Python calculations, not full end-to-end latency. Include startup, infeasible problems, cold/warm starts, load and thermal conditions in deployment testing. On timeout, use a separately verified feasible backup or safe shutdown policy; blindly reusing previous input may violate constraints.

## Exercises and solutions
1. Why reuse solver setup? **Answer:** Avoid repeated allocation, symbolic analysis and often numerical factorization.
2. Does a low median imply deadline compliance? **Answer:** No.
3. Is a shifted previous plan necessarily feasible after disturbance? **Answer:** No; nominal recursive feasibility assumptions may no longer hold.
