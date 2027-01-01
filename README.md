# Optimal control of a particle in a double well

The equation $d\Phi/dt = \Phi - \Phi^3$ has two stable rest points, $-1$ and $1$, separated by an unstable one at $0$. Left alone, a particle that starts at $-1$ stays there. This repository computes the force that takes it out of this well and toward the other one in one unit of time, with the least effort.

Problems of this kind describe the most probable way in which a system with weak noise passes from one stable state to another.

## The problem

```math
\min_Z \; \left|\Phi(1)-1\right|^2+\frac12\int_0^1 Z(t)^2\,dt,
\qquad \frac{d\Phi}{dt}=\Phi-\Phi^3+Z(t), \qquad \Phi(0)=-1 .
```

The value function $V(t,\Phi)$ is the least cost from the position $\Phi$ at time $t$. It solves the Hamilton-Jacobi-Bellman equation

```math
\partial_t V+\min_Z\left\{(\Phi-\Phi^3+Z)\,\partial_\Phi V+\tfrac12 Z^2\right\}=0,
\qquad V(1,\Phi)=|\Phi-1|^2 ,
```

and the optimal control is $Z=-\partial_\Phi V$.

## Two methods

The problem is solved twice, by two methods that share no code.

1. **Dynamic programming.** The equation for $V$ is solved backward in time with an upwind scheme: the difference in $\Phi$ is taken on the side from which the particle comes. The path then follows $Z=-\partial_\Phi V$.
2. **Pontryagin's principle.** The pair $(\Phi,p)$ solves $\Phi'=\Phi-\Phi^3-p$ and $p'=-(1-3\Phi^2)p$ with $p(1)=2(\Phi(1)-1)$. The program searches for all the values $p(0)$ that satisfy the final condition and keeps the one of least cost.

## Results

<p align="center"><img src="figure.png" width="720" alt="Level curves of the value function with the optimal path, the optimal control by two methods, and their difference"></p>

(a) Level curves of the value function, with the optimal path from $-1$ and paths without control. (b) The optimal control by the two methods. (c) The difference between the two methods, multiplied by $10^3$.

<p align="center"><img src="surface.png" width="640" alt="The value function as a surface, with the optimal path"></p>

The same value function as a surface. The optimal path goes down from the start, in the well at $-1$, to the position reached at time 1.

Pontryagin's principle gives one extremal, with cost 1.5469598711. The control starts at 1.4219 and the particle reaches 0.4455 at time 1. It passes the barrier at 0 and stops before 1, because the last part of the way would cost more than it saves.

The upwind scheme converges to the same value, with the expected order 1:

| Space points | $V(0,-1)$ | Error | Order | Largest distance between the two paths |
|---:|---:|---:|---:|---:|
| 101 | 1.578761 | 3.2e-02 | | 6.7e-03 |
| 201 | 1.563156 | 1.6e-02 | 0.97 | 3.1e-03 |
| 401 | 1.555134 | 8.2e-03 | 0.99 | 1.5e-03 |
| 801 | 1.551066 | 4.1e-03 | 0.99 | 7.4e-04 |
| 1601 | 1.549018 | 2.1e-03 | 1.00 | 3.7e-04 |

## Files

| File | Contents |
|:---|:---|
| `double_well_control.py` | the two methods and their comparison |
| `figure.py` | draws `figure.png` and `surface.png` |
| `plotstyle.py` | the look of the figures |
| `control_problem.ipynb` | first version of the computation, 2022 |

## How to run

```
pip install numpy scipy matplotlib
python double_well_control.py
python figure.py
```

The first program takes about 15 seconds and prints the table above.

## See also

[HJB-Upwind-Scheme](https://github.com/Abdoulaye2210/HJB-Upwind-Scheme): the same scheme for a general drift and with noise, tested against an exact solution.

## License

© 2026 Abdoulaye Thiam. The programs, the data, the tables and the figures of this repository are under the [Creative Commons Attribution 4.0 International license](https://creativecommons.org/licenses/by/4.0/) (CC BY 4.0), see the file `LICENSE`. Everybody may use, change and share them, on the condition that the author is named.

## Author

Abdoulaye Thiam, Department of Mathematics, Allen University, Columbia, South Carolina, USA. [ORCID 0009-0009-0731-0718](https://orcid.org/0009-0009-0731-0718)
