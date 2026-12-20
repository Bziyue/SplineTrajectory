# Library architecture

`SplineTrajectory.hpp` owns the physical representation and the interpolation algorithms.
Each extension includes only that public library header. A coefficient callback connects
`SplineOptimizer.hpp` and `SplineConvexHull.hpp` through a borrowed gradient view.
`SplineBSpline.hpp` accepts any model implementing the reset and lower-triangle accumulation
protocol. `SplineBandedGN.hpp` accepts ordinary or staged objectives. The
[capture adapter](bspline.md#acceptance-and-diagnostics) connects them by template substitution.
The interpolation factorization and banded arrowhead factorization remain independent.

Both parameterizations use the same time map, effective boundary order, evaluation result
and finite differences. They retain different quadrature rules. Each waypoint span has
K + 1 samples. The B-spline basis merges shared knots and evaluates the right-hand state,
which matters for segment-dependent or discontinuous densities.

```text
External solver
  └─ SplineOptimizer::evaluate
       ├─ decision maps → physical input → SplineND::update → PPolyND
       ├─ integral, sample and coefficient costs
       │    └─ optional Bezier workspace → coefficient and duration partials
       ├─ SplineND::backward → physical gradients
       ├─ analytic energy and parameter costs → physical gradients
       └─ map pullbacks and decision costs → solver gradient
```

## Interpolation and storage

For a degree `d = 2m − 1` spline, the polynomial on piece `i` uses local seconds
`0 ≤ t ≤ Tᵢ`. The coefficient matrix stores one spatial row per power in ascending order.
The scalar objective minimized during interpolation is

```math
p_i(t)=\sum_{k=0}^{d} c_{ik} t^k, \qquad
E=\sum_i \int_0^{T_i} \left\|p_i^{(m)}(t)\right\|^2\,dt.
```

Each piece uses the positions and the first `m − 1` derivatives at both ends as Hermite
data. The positions and exterior derivatives are prescribed. Interior derivatives are
shared by neighboring pieces. Stationarity with respect to each interior derivative
couples only the adjacent pieces, giving a block tridiagonal system.

| Degree | Integrand | Unknowns per interior knot | Implementation in [SplineTrajectory.hpp](../include/SplineTrajectory.hpp) |
| --- | --- | --- | --- |
| 3 | Squared acceleration | Velocity | `SplineKernel<DIM, 3>` uses scalar elimination |
| 5 | Squared jerk | Velocity, acceleration | `KnotEquations<DIM, 5>` supplies the 2 × 2 blocks |
| 7 | Squared snap | Velocity, acceleration, jerk | `KnotEquations<DIM, 7>` supplies the 3 × 3 blocks |

The quintic and septic kernels share the factor cache and substitution schedule.
Each specialization defines its own endpoint formulas, coefficient reconstruction,
energy and adjoint terms. The factors apply to every spatial coordinate. For fixed
dimension and degree, construction, storage and the coefficient adjoint scale linearly
with the segment count.

`SplineData` owns the physical input and published polynomial. A successful update
with unchanged durations can reuse the factors even when the positions change. If the
first changed duration has index `j`, the block solver can reuse factors for interior knots
strictly before `j` while the numerical strategy stays unchanged. The right-hand side
still depends on the new positions. A topology or strategy change requires new factors.
The [normalized pivoted solver](numerical_notes.md#choosing-a-knot-solver) reuses its
factorization only for an unchanged duration vector.

## Coefficient adjoint

Let `x` contain physical waypoints, durations and prescribed endpoint derivatives.
Let `z` collect the free knot derivatives, with `A(x) z = b(x)` and `C = H(z, x)`
the Hermite reconstruction. For a scalar cost with coefficient partials `G`, differentiating
the system eliminates the need to solve separately for every input coordinate.

```math
A^\mathsf{T}\lambda = H_z^\mathsf{T}G, \qquad
dJ = \partial_x J\,dx + \langle G,H_x\,dx\rangle
     + \langle\lambda,db-(dA)z\rangle.
```

The first term holds coefficients fixed. In particular, the independent energy partial
for duration `Tᵢ` equals the squared norm of the minimized derivative evaluated at the
right endpoint of piece `i`. The total duration gradient also includes the coefficient
response. The [energy API](trajectory.md#energy-and-adjoints) evaluates that total
directly from endpoint terms. The [refined solve](numerical_notes.md#equilibration-and-the-adjoint-polynomial)
combines the reconstruction and knot contributions before evaluating endpoint forces.

## Quadrature and physical time

For one segment of duration `T`, let `qₖ = Tᵏ cₖ` and `u` be a fixed unit-interval
node. A derivative of order `r` has physical value `yᵣ = T⁻ʳ q⁽ʳ⁾(u)`.
A trapezoidal weight `w` on the unit interval contributes `T w L` for integrand `L`.
Let `gᵣ` be its unweighted state partial and `Lₜ` its explicit absolute-time partial.

At fixed normalized coefficients, the local duration contribution of one node is

```math
w\left(L-\sum_r r\langle g_r,y_r\rangle\right) + T w u L_t.
```

After summing the nodes, let `Qₖ` denote the accumulated partial for `qₖ`.
`publishIntegralPartials` converts the result to physical coefficient partials and
adds the remaining local duration term once per segment.

```math
G_k = T^k Q_k, \qquad
\Delta g_T = T^{-1}\sum_{k=1}^{d} k\langle Q_k,q_k\rangle.
```

Every earlier duration shifts this segment's start time. A reverse sum propagates
`T w Lₜ` to those durations and the trajectory start. The
[callback contract](optimizer.md#integral-costs) assigns quadrature weights to the
optimizer. A [Bezier coefficient cost](convex_hull.md#basis-conversion) adds its own
independent partials before the same spline adjoint. An exactly zero coefficient
gradient skips the adjoint and retains direct time contributions.

## Workspace lifetimes

| Owner | Reusable state | Invalidation |
| --- | --- | --- |
| `SplineND` | Physical data, polynomial, factors and derivative buffers | A failed update withdraws the polynomial. Storage remains available for retry. |
| `SplineOptimizer` | `PreparedData` holds layout and quadrature. `WorkingState` holds the trial. `EvaluationBuffers` holds partials and samples. | A rejected trial clears the output gradient. Failed preparation requires another successful preparation. |
| Bezier workspace | Shared immutable transform and private mutable controls or scratch rows | A new topology requires preparation. The next update replaces borrowed controls. |

The [basic solver example](../examples/basic_optimizer.cpp) saves an owning curve after
reevaluating the accepted vector. The [constraint example](../examples/convex_hull_optimizer.cpp)
prepares derivative workspaces once and adds leaf partials to the coefficient callback.
