def variable_weights(ratio):
    if ratio <= 0:
        raise ValueError('Оба шага должны быть положительными')
    return np.array([(1+2*ratio)/(1+ratio),
                     -(1+ratio),
                     ratio**2/(1+ratio)])


from dataclasses import dataclass

@dataclass
class Work:
    rhs: int = 0
    jac: int = 0
    solves: int = 0
    backtracks: int = 0

def scaled_norm(value, scale):
    return np.max(np.abs(value)/scale)

def implicit_layer(f, jac, time, rhs_history, coefficient, h, guess,
                   old_value, atol, rtol, work, newton_budget=0.005):
    value = guess.copy()
    identity = np.eye(len(value))
    def residual(point):
        work.rhs += 1
        return coefficient*point-rhs_history-h*f(time, point)

    defect = residual(value)
    for iteration in range(14):
        scale = atol + rtol*np.maximum(abs(value), abs(old_value))
        norm_before = scaled_norm(defect/coefficient, scale)
        if norm_before <= newton_budget:
            return value
        matrix = coefficient*identity-h*jac(time, value)
        work.jac += 1
        correction = np.linalg.solve(matrix, -defect)
        work.solves += 1
        for halving in range(9):
            candidate = value + correction/(2**halving)
            candidate_defect = residual(candidate)
            norm_after = scaled_norm(candidate_defect/coefficient, scale)
            if np.isfinite(norm_after) and norm_after < norm_before:
                value, defect = candidate, candidate_defect
                work.backtracks += halving
                break
        else:
            raise RuntimeError('Не найдена поправка, уменьшающая невязку')
        if norm_after <= newton_budget and scaled_norm(correction/(2**halving), scale) <= newton_budget:
            return value
    raise RuntimeError('Превышено число итераций Ньютона')

def history_step(f, jac, time, y, previous, old_h, h, atol, rtol, work,
                 constant_coefficients=False):
    if previous is None:
        coefficient = 1.
        rhs_history = y
        guess = y
    else:
        ratio = h/old_h
        weights = variable_weights(1. if constant_coefficients else ratio)
        coefficient = weights[0]
        rhs_history = -weights[1]*y-weights[2]*previous
        guess = y + ratio*(y-previous)
    return implicit_layer(f, jac, time+h, rhs_history, coefficient, h,
                          guess, y, atol, rtol, work)

def solve_on_grid(f, jac, y0, times, constant_coefficients=False):
    times = np.asarray(times)
    intervals = np.diff(times)
    if np.any(intervals <= 0):
        raise ValueError('Узлы должны строго возрастать')
    values = np.empty((len(times), len(y0)))
    values[0] = y0
    work = Work()
    for k, h in enumerate(intervals):
        previous = values[k-1] if k else None
        old_h = intervals[k-1] if k else None
        values[k+1] = history_step(f, jac, times[k], values[k], previous,
                                   old_h, h, 1e-12, 1e-12, work,
                                   constant_coefficients)
    return values, work

@dataclass
class AdaptiveResult:
    time: np.ndarray
    values: np.ndarray
    attempts: list
    work: Work

def adaptive_gear(f, jac, y0, T, first_h, atol, rtol, max_attempts=100000):
    if T <= 0 or first_h <= 0 or rtol < 0:
        raise ValueError('Некорректный интервал, шаг или относительный допуск')
    y0 = np.asarray(y0, dtype=float)
    atol = np.broadcast_to(np.asarray(atol, dtype=float), y0.shape)
    if np.any(atol <= 0):
        raise ValueError('Абсолютные допуски должны быть положительными')
    times = [0.]
    values = [y0.copy()]
    attempts = []
    work = Work()
    proposal = first_h
    for attempt in range(max_attempts):
        time, y = times[-1], values[-1]
        h = min(proposal, T-time)
        half = h/2
        if time+half == time or time+half == time+h:
            raise RuntimeError('Шаг неразличим в машинной арифметике')
        startup = len(times) == 1
        previous = None if startup else values[-2]
        old_h = None if startup else time-times[-2]
        # Для стартового сравнения обе половины выполняем методом Эйлера.
        try:
            coarse = history_step(f, jac, time, y, previous, old_h, h, atol, rtol, work)
            middle = history_step(f, jac, time, y, previous, old_h, half, atol, rtol, work)
            fine = history_step(f, jac, time+half, middle,
                                None if startup else y, half, half, atol, rtol, work)
            scale = atol + rtol*np.maximum(abs(y), abs(fine))
            indicator = scaled_norm(fine-coarse, scale)
        except (RuntimeError, np.linalg.LinAlgError):
            indicator = np.inf
        accepted = np.isfinite(indicator) and indicator <= 1.
        attempts.append((time, h, indicator, accepted))
        if accepted:
            end = T if h == T-time else time+h
            times.extend([time+half, end])
            values.extend([middle, fine])
            if end == T:
                return AdaptiveResult(np.array(times), np.array(values), attempts, work)
        exponent = 0.5 if startup else 1/3
        if not np.isfinite(indicator):
            factor = 0.25
        elif indicator == 0:
            factor = 1.5
        else:
            factor = np.clip(0.85*indicator**(-exponent), 0.2, 1.5)
        proposal = h*factor
    raise RuntimeError('Достигнут предел числа попыток')

def attempt_arrays(result):
    time, size, error, accepted = zip(*result.attempts)
    return np.array(time), np.array(size), np.array(error), np.array(accepted)
