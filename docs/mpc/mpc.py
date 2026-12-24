"""Educational condensed linear MPC; no hardware interfaces."""
import numpy as np
from scipy import sparse
import osqp


def vehicle(dt=1.0):
    return np.array([[1., dt], [0., 1.]]), np.array([[dt**2/2], [dt]])


def prediction(A, B, N):
    n, m = B.shape
    F = np.vstack([np.linalg.matrix_power(A, i+1) for i in range(N)])
    G = np.zeros((N*n, N*m))
    for i in range(N):
        for j in range(i+1):
            G[i*n:(i+1)*n, j*m:(j+1)*m] = np.linalg.matrix_power(A, i-j) @ B
    return F, G


class MPC:
    def __init__(self, A, B, N, Q, R, umin, umax, xmin=None, xmax=None, Qf=None):
        self.A, self.B, self.N = A, B, N
        self.n, self.m = B.shape
        self.F, self.G = prediction(A, B, N)
        self.Qb = np.kron(np.eye(N), Q)
        if Qf is not None:
            self.Qb[-self.n:, -self.n:] = Qf
        self.Rb = np.kron(np.eye(N), R)
        self.H = 2*(self.G.T @ self.Qb @ self.G + self.Rb)
        self.lo = np.tile(np.broadcast_to(umin, (self.m,)), N)
        self.hi = np.tile(np.broadcast_to(umax, (self.m,)), N)
        self.xlo = None if xmin is None else np.tile(np.broadcast_to(xmin, (self.n,)), N)
        self.xhi = None if xmax is None else np.tile(np.broadcast_to(xmax, (self.n,)), N)
        if (self.xlo is None) != (self.xhi is None):
            raise ValueError('Supply both state bounds or neither')
        C = np.eye(N*self.m) if self.xlo is None else np.vstack([np.eye(N*self.m), self.G])
        l, u = self.bounds(np.zeros(self.n))
        self.solver = osqp.OSQP()
        self.solver.setup(P=sparse.csc_matrix(np.triu(self.H)), q=np.zeros(N*self.m), A=sparse.csc_matrix(C), l=l, u=u, verbose=False, eps_abs=1e-7, eps_rel=1e-7)

    def bounds(self, x):
        if self.xlo is None:
            return self.lo, self.hi
        return np.r_[self.lo, self.xlo-self.F@x], np.r_[self.hi, self.xhi-self.F@x]

    def linear_term(self, x, ref):
        ref = np.broadcast_to(ref, (self.N, self.n)).reshape(-1)
        return 2*self.G.T @ self.Qb @ (self.F@x-ref)

    def solve(self, x, ref):
        l, u = self.bounds(x)
        self.solver.update(q=self.linear_term(x, ref), l=l, u=u)
        result = self.solver.solve()
        if result.info.status_val != 1:
            raise RuntimeError(f'MPC solve failed: {result.info.status}')
        U = result.x
        return U.reshape(self.N, self.m), (self.F@x+self.G@U).reshape(self.N, self.n)


def demo(N=3, steps=15, dt=1., disturbance=None, Q=None, R=None):
    A, B = vehicle(dt)
    ctl = MPC(A, B, N, np.eye(2) if Q is None else Q, np.array([[.1]]) if R is None else R, -2, 2)
    x = np.zeros(2)
    states, commands = [x.copy()], []
    for k in range(steps):
        U, X = ctl.solve(x, [10, 0])
        u = U[0]
        x = A@x+B@u
        if disturbance is not None:
            x = x + disturbance(k)
        states.append(x.copy()); commands.append(u.copy())
    return np.array(states), np.array(commands)


if __name__ == '__main__':
    import matplotlib.pyplot as plt
    X, U = demo()
    fig, ax = plt.subplots(3, 1, sharex=True)
    ax[0].plot(X[:,0]); ax[0].axhline(10, ls='--'); ax[0].set_ylabel('p [m]')
    ax[1].plot(X[:,1]); ax[1].set_ylabel('v [m/s]')
    ax[2].step(np.arange(len(U)), U[:,0], where='post'); ax[2].set_ylabel('a [m/s²]'); ax[2].set_xlabel('time [s]')
    plt.tight_layout(); plt.show()
