# Lesson 06 — Python implementation

## Objectives
Implement condensed MPC from scratch using NumPy for model algebra and OSQP for the numerical QP. The included `mpc.py` is the complete implementation; inspect it while reading.

## Architecture
`vehicle` returns A and B; `prediction` builds F and G; `MPC.__init__` constructs constant matrices and initializes the solver; `solve` updates the changing linear term and bounds; `demo` simulates closed-loop dynamics. The solver uses $\frac12 U^THU+q^TU$ and $l\le CU\le h$.

```text
Initialize once: A,B,N,Q,R -> F,G,H,C -> solver setup
Every sample: x,reference -> q,l,h -> solver update -> solve -> U[0]
```

### Step 1: Construct the model and unconstrained solution
```python
import numpy as np
from mpc import vehicle, prediction
A,B=vehicle(); F,G=prediction(A,B,3)
x=np.zeros(2); ref=np.tile([10,0],3)
H=2*(G.T@G+.1*np.eye(3)); q=2*G.T@(F@x-ref)
print(np.linalg.solve(H,-q))
```
### Step 2: Add a constrained solver
```python
import osqp
from scipy import sparse
s=osqp.OSQP()
s.setup(P=sparse.csc_matrix(np.triu(H)),q=q,
        A=sparse.eye(3,format='csc'),l=np.full(3,-2.),
        u=np.full(3,2.),verbose=False,eps_abs=1e-7,eps_rel=1e-7)
r=s.solve()
assert r.info.status_val==1
print(r.x)
```
Expected approximately `[2,2,-2]`. `P` stores the upper triangular Hessian. Sparse CSC matrices avoid redundant storage.

### Step 3: Execute the feedback loop
```python
from mpc import MPC
c=MPC(A,B,3,np.eye(2),np.array([[.1]]),-2,2)
x=np.zeros(2)
for k in range(15):
    U,X=c.solve(x,[10,0])
    x=A@x+B@U[0]
    print(k+1,x,U[0])
```
Run `python mpc.py` to see position, velocity and command plots. `solve` returns the full predicted plan so you can overlay predictions on actual motion. It raises an exception on non-solved status rather than silently executing a bad command. A physical controller would need a separately validated fallback.

## Exercises and solutions
1. Change N to 10. **Answer:** Pass 10 into `MPC` or `demo`; matrices resize automatically.
2. Add a velocity limit ±3. **Answer:** Pass `xmin=[-np.inf,-3], xmax=[np.inf,3]`.
3. Why update rather than set up the solver every sample? **Answer:** Fixed structure and numerical factorization can be reused, reducing overhead.
