"""Optimal control of a particle in a double well.

Find the control Z that brings the particle from the well at -1 to the well
at 1 with the least effort:

    minimise   |Phi(1) - 1|^2 + 1/2 * integral_0^1 Z(t)^2 dt
    subject to dPhi/dt = Phi - Phi^3 + Z,   Phi(0) = -1.

The problem is solved twice, by two methods that share no code:

1. dynamic programming: the Hamilton-Jacobi-Bellman equation

       V_t + min_Z { (Phi - Phi^3 + Z) V_Phi + Z^2 / 2 } = 0,
       V(1, Phi) = |Phi - 1|^2,

   with an upwind scheme, then Z = -V_Phi along the path;

2. Pontryagin's principle: Phi' = Phi - Phi^3 - p, p' = -(1 - 3 Phi^2) p,
   p(1) = 2 (Phi(1) - 1), by shooting on p(0).

Run:  python double_well_control.py
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

START, TARGET, T = -1.0, 1.0, 1.0


def drift(x):
    return x - x**3


def solve_hjb(n, lo=-2.0, hi=2.0, cfl=0.8):
    """Upwind scheme on n space points. Returns x, the times and V(t, x)."""
    x = np.linspace(lo, hi, n)
    h = x[1] - x[0]
    V = (x - TARGET) ** 2
    f = drift(x)
    speed = np.abs(f).max() + 2 * (hi - lo)          # bound on |drift + Z|
    steps = int(np.ceil(T * speed / (cfl * h)))
    dt = T / steps
    table = np.empty((steps + 1, n))
    table[-1] = V
    for k in range(steps - 1, -1, -1):
        right = np.empty(n)
        left = np.empty(n)
        right[:-1] = (V[1:] - V[:-1]) / h
        left[1:] = right[:-1]
        right[-1], left[0] = left[-1], right[0]
        # best control among those that move the particle to the right ...
        Zr = np.maximum(-right, -f)
        cost_r = (f + Zr) * right + Zr**2 / 2
        # ... and among those that move it to the left
        Zl = np.minimum(-left, -f)
        cost_l = (f + Zl) * left + Zl**2 / 2
        V = V + dt * np.minimum(cost_r, cost_l)
        table[k] = V
    return x, np.linspace(0, T, steps + 1), table


def path_from_value(x, times, table):
    """Optimal path with the feedback Z = -V_Phi, by the midpoint method."""
    grad = np.gradient(table, x, axis=1)
    phi = np.empty(len(times))
    Z = np.empty(len(times))
    phi[0] = START
    for k in range(len(times) - 1):
        dt = times[k + 1] - times[k]
        Z[k] = -np.interp(phi[k], x, grad[k])
        mid = phi[k] + dt / 2 * (drift(phi[k]) + Z[k])
        Zm = -np.interp(mid, x, (grad[k] + grad[k + 1]) / 2)
        phi[k + 1] = phi[k] + dt * (drift(mid) + Zm)
    Z[-1] = -np.interp(phi[-1], x, grad[-1])
    return phi, Z


def cost(times, phi, Z):
    return (phi[-1] - TARGET) ** 2 + np.trapezoid(Z**2, times) / 2


def extremal(p0, dense=False):
    """Solution of Pontryagin's equations with p(0) = p0."""
    rhs = lambda t, u: [drift(u[0]) - u[1], -(1 - 3 * u[0] ** 2) * u[1], u[1] ** 2 / 2]
    return solve_ivp(rhs, (0, T), [START, p0, 0.0], rtol=1e-11, atol=1e-12, dense_output=dense)


def pontryagin(p_min=-8.0, p_max=2.0, n=400):
    """All extremals with p(0) in [p_min, p_max], the cheapest one first."""
    def end(p0):
        y = extremal(p0).y[:, -1]
        return y[1] - 2 * (y[0] - TARGET)
    grid = np.linspace(p_min, p_max, n)
    val = np.array([end(p) for p in grid])
    roots = [brentq(end, a, b, xtol=1e-13) for a, b, va, vb in
             zip(grid[:-1], grid[1:], val[:-1], val[1:]) if va * vb < 0]
    out = []
    for p0 in roots:
        s = extremal(p0, dense=True)
        out.append(((s.y[0, -1] - TARGET) ** 2 + s.y[2, -1], p0, s))
    return sorted(out, key=lambda r: r[0])


if __name__ == "__main__":
    sols = pontryagin()
    best, p0, s = sols[0]
    print("Pontryagin's principle")
    print(f"  extremals found          {len(sols)}")
    print(f"  least cost               {best:.10f}")
    print(f"  control at time 0        {-p0:.10f}")
    print(f"  position at time 1       {s.y[0, -1]:.10f}")
    print("\nDynamic programming, upwind scheme")
    print("  points   V(0, -1)     error      rate    cost of the path   largest distance")
    previous = None
    for n in (101, 201, 401, 801, 1601):
        x, times, table = solve_hjb(n)
        value = np.interp(START, x, table[0])
        err = abs(value - best)
        rate = "" if previous is None else f"{np.log2(previous / err):6.2f}"
        phi, Z = path_from_value(x, times, table)
        gap = np.abs(phi - s.sol(times)[0]).max()
        print(f"  {n:5d}   {value:.6f}   {err:.2e}  {rate:>6}   {cost(times, phi, Z):.6f}           {gap:.2e}")
        previous = err
