def tridiagonal_factor(lower, diagonal, upper):
    pivots = np.array(diagonal, dtype=float, copy=True)
    multipliers = np.zeros(len(lower))
    for j in range(len(lower)):
        if pivots[j] == 0:
            raise ValueError('Нулевой ведущий элемент')
        multipliers[j] = lower[j]/pivots[j]
        pivots[j+1] -= multipliers[j]*upper[j]
    return multipliers, pivots, np.array(upper, copy=True)

def tridiagonal_solve(factor, rhs):
    multipliers, pivots, upper = factor
    result = np.array(rhs, dtype=float, copy=True)
    for j in range(1, len(result)):
        result[j] -= multipliers[j-1]*result[j-1]
    result[-1] /= pivots[-1]
    for j in range(len(result)-2, -1, -1):
        result[j] = (result[j]-upper[j]*result[j+1])/pivots[j]
    return result

def heat_factor(interior, h, coefficient):
    scaled = h*(interior+1)**2
    off_diagonal = np.full(interior-1, -scaled)
    diagonal = np.full(interior, coefficient+2*scaled)
    return tridiagonal_factor(off_diagonal, diagonal, off_diagonal)

def heat_gear(interior, T, N, modes, amplitudes, order=2):
    times = np.linspace(0, T, N+1)
    h = T/N
    values = np.empty((N+1, interior))
    values[0] = heat_reference(interior, [0.], modes, amplitudes, True)[0]
    startup = heat_factor(interior, h, 1.)
    values[1] = tridiagonal_solve(startup, values[0])
    main = heat_factor(interior, h, 1.5) if order == 2 else startup
    for k in range(1, N):
        if order == 2:
            rhs = 2*values[k]-0.5*values[k-1]
        else:
            rhs = values[k]
        values[k+1] = tridiagonal_solve(main, rhs)
    return times, values

