# Lesson 21 — Observability and identifiability

## Objectives
Determine whether hidden states can be recovered from a known dynamic model and output history. Distinguish observability from parameter identifiability.

## Theory
For $x_{k+1}=Ax_k+Bu_k$, $y_k=Cx_k$, subtract known input contributions from successive measurements. Stacking n measurements gives $Y=\mathcal O x_0$, where

$$\mathcal O=\begin{bmatrix}C\\CA\\\vdots\\CA^{n-1}\end{bmatrix}.$$

The pair $(A,C)$ is observable exactly when the matrix has rank n. Full rank means unique reconstruction in the ideal noiseless linear model; a small singular value can still imply poor numerical conditioning. Identifiability asks whether unknown model parameters, rather than just states, can be inferred from the experiment.

For nonlinear systems observability can depend on the operating point and input history. A linearized rank test is not a universal global observability test. A filter cannot create missing information. With only attitude, altitude and visual error, metric feature depth and relative translation are not generally uniquely determined. Adding VIO may improve information but does not automatically establish every relative state.

## Worked example — position-only cart
$A=[[1,1],[0,1]]$, $C=[1,0]$ gives $\mathcal O=[[1,0],[1,1]]$, rank 2. Position measurements of 2 and 5 with no applied input imply initial velocity 3. If instead $A=I$, the second state never influences position and the rank is 1.

## Python lab
```python
import numpy as np
C = np.array([[1.,0]])
for A in [np.array([[1.,1],[0,1]]),np.eye(2)]:
    O = np.vstack([C,C@A])
    print(O,np.linalg.matrix_rank(O),np.linalg.svd(O,compute_uv=False))
A = np.array([[1.,1],[0,1]])
assert np.allclose(np.linalg.solve(np.vstack([C,C@A]),[2,5]),[2,3])
```

## Exercises and solutions
1. Does more data always resolve an unobservable state? **Answer:** no, not for a fixed unobservable linear model.
2. What if sampling interval approaches zero in the cart example? **Answer:** reconstruction from two samples becomes poorly conditioned.
3. Is altitude interchangeable with arbitrary optical depth? **Answer:** no; they measure different geometric quantities.

## Completion criteria
Derive the observability matrix, distinguish rank from conditioning, and explain the limitations of partial measurements.

