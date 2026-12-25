import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

def gear(f, jac, y0, T, N, order=2, tol=1e-12, start=None):
    t = np.linspace(0, T, N+1)
    h = T/N
    y = np.zeros((N+1, len(y0)))
    y[0] = y0
    count = np.zeros(N, dtype=int)
    for k in range(N):
        if k == 0 and order == 2 and start is not None:
            y[1] = start
            continue
        b, s = y[k], 1.
        if k > 0 and order == 2:
            b, s = (4*y[k]-y[k-1])/3, 2/3
        v = y[k].copy()
        for j in range(31):
            residual = v-b-s*h*f(t[k+1], v)
            if np.max(abs(residual)) <= tol:
                break
            if j == 30:
                raise RuntimeError(f'Нет сходимости на шаге {k+1}')
            matrix = np.eye(len(v))-s*h*jac(t[k+1], v)
            v += np.linalg.solve(matrix, -residual)
        y[k+1] = v
        count[k] = j
    return t, y, count
