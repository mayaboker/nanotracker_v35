# Lesson 02 — Prediction mathematics

## Objectives
Unroll state dynamics, construct prediction matrices and understand their dimensions.

## Derivation
For $x_{k+1}=Ax_k+Bu_k$:

$$x_1=Ax_0+Bu_0$$
$$x_2=A^2x_0+ABu_0+Bu_1$$
$$x_3=A^3x_0+A^2Bu_0+ABu_1+Bu_2.$$

Generally $x_i=A^ix_0+\sum_{j=0}^{i-1}A^{i-1-j}Bu_j$. Stack $X=[x_1^T,\dots,x_N^T]^T$ and $U=[u_0^T,\dots,u_{N-1}^T]^T$. Then $X=Fx_0+GU$ with $F_i=A^i$ and $G_{ij}=A^{i-1-j}B$ for $0\le j<i$, zero otherwise (one-based state rows, zero-based control columns).

For the vehicle at $T=1,N=3$:

$$F=\begin{bmatrix}1&1\\0&1\\1&2\\0&1\\1&3\\0&1\end{bmatrix},\quad G=\begin{bmatrix}.5&0&0\\1&0&0\\1.5&.5&0\\1&1&0\\2.5&1.5&.5\\1&1&1\end{bmatrix}.$$

For $n$ states and $m$ inputs, $F\in\mathbb R^{Nn\times n}$, $G\in\mathbb R^{Nn\times Nm}$. Each column block describes the effect of one future command; causality gives the zero upper blocks.

## Worked example
At $x_0=[1,2]^T$, $U=[2,-1,-2]^T$, the free response is $Fx_0=[3,2,5,2,7,2]^T$. The forced response is $GU=[1,2,2.5,1,2.5,-1]^T$. Therefore $X=[4,4,7.5,3,9.5,1]^T$.

## Python lab
```python
import numpy as np
from mpc import vehicle, prediction
A,B = vehicle()
F,G = prediction(A,B,3)
x = np.array([1.,2.]); U = np.array([2.,-1.,-2.])
X = (F@x+G@U).reshape(3,2)
for i,u in enumerate(U):
    x = A@x+B[:,0]*u
    np.testing.assert_allclose(x,X[i])
print(F,G,X,sep='\n')
```

## Exercises and solutions
1. Find $AB$ and $A^2B$. **Answer:** $[1.5,1]^T$ and $[2.5,1]^T$.
2. For $N=10,n=4,m=2$, find dimensions. **Answer:** $F:40\times4$, $G:40\times20$.
3. Why is $G$ lower block triangular? **Answer:** A future command cannot affect an earlier state.
