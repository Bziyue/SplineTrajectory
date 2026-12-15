# Numerical notes

## Conditioning

Use consistent spatial and time units. Very short segments or large duration ratios increase
roundoff sensitivity in high-order splines. Scale optimization variables and choose minimum
durations appropriate to the planning task.

### Choosing a knot solver

For positive durations, let R be the longest duration divided by the shortest. Cubic splines
use the scalar tridiagonal solve throughout. Quintic and septic splines select one strategy
for both construction and the coefficient adjoint when the durations change.

For a pair of adjacent pieces, divide the longest duration by the **larger** duration of
the pair. Let P be the largest such ratio over the mesh. A single short piece can increase
R without increasing P. The following thresholds are rounded.

| Spline | Direct LDLT | Equilibrated LDLT with residual correction | Normalized pivoted band |
| --- | ---: | ---: | ---: |
| Quintic | R < 23.00 | 23.00 ≤ R < 8192 and P < 406.37 | R ≥ 8192 or P ≥ 406.37 |
| Septic | R < 4.34 | 4.34 ≤ R < 222.86 and P < 36.76 | R ≥ 222.86 or P ≥ 36.76 |

These rounded thresholds estimate roundoff amplification. For degree d and double precision
epsilon ε, the block estimate is ε R^(d−2). Multiplying it by 2 d! R estimates the effect on the
highest derivative jump. The block solve applies two corrections when the latter estimate
reaches √ε. For isolated short pieces the pivoted band takes over at ε R^(d−2) ≥ ε^(1/4).
Adjacent short pieces can amplify input rounding at their shared knot, so the band also takes
over at ε P^(d−2) ≥ √ε. Only the intermediate range requires an extra scan for adjacent pieces.
For example, the septic meshes (1, 1/64, 1) and (1, 1/64, 1/64) have the same R. The first
uses equilibrated LDLT and the second uses the pivoted band.

The pivoted band uses `long double` internally and costs more per segment. Its storage is
reserved when the segment count changes. No solver clips durations or changes the input time
axis. Inputs, intermediate powers and outputs must stay in the representable range of their
respective types. These thresholds do not guarantee an error bound for arbitrary inputs.

### Equilibration and the adjoint polynomial

At each interior knot, let D contain the diagonal entries of the local Hessian block and
let S = D^(−1/2). The factorization scales the diagonal block on both sides by S and the
coupling to the previous physical block on the left by S. This makes the local diagonal
entries one before elimination. Converting the small factors back to physical coordinates
once lets construction, the adjoint and both residual corrections use the same substitutions.
The blocks remain 2 × 2 for quintics and 3 × 3 for septics.

Equilibration alone cannot prevent cancellation between local coefficient partials and
the knot response. The refined path combines them in a piecewise polynomial q before
evaluating the endpoint forces. For degree d = 2m − 1 and a coefficient partial g[k],
the jump in derivative d − k of q at the start of each piece is

```math
q^{(d-k)}(0^+) - q_{\mathrm{prev}}^{(d-k)}(T_{\mathrm{prev}}) =
(-1)^{m+k} g[k] / k!, \qquad 1 \le k \le d.
```

Each piece ends at zero adjoint position. The high-index seeds (k ≥ m) determine the
left Hermite data. The remaining seeds prescribe jumps in the higher derivatives, so the
residual sweeps can reuse the primal knot equations. The constant coefficient partial g[0]
acts directly on the left waypoint. Clamped endpoints have their own derivative terms.

For a polynomial variation v of degree at most d, the bilinear form

```math
B(q,v) = \sum_{k=0}^d (-1)^{m+k} q^{(d-k)} v^{(k)}
```

is constant on a piece because consecutive terms cancel on differentiation. Summing its
endpoint differences gives the coefficient pullback. A moving right endpoint contributes
−B(q,p′) to the duration gradient of a piece p. Evaluating this expression at the left
endpoint uses the stored coefficients directly. The refined path reserves one adjoint
polynomial in place of the former knot residual buffer when the segment count changes.

## Short-segment stress case

The saved septic-spline case
[`super_esdf_small_05_short_segment.candidate`](../benchmarks/planners/data/super_esdf_small_05_short_segment.candidate)
has a shortest duration of about 0.017 s. The `planner_super_short_segment` regression
evaluates this fixed decision vector with the frozen SUPER MINCO implementation, the direct
spline adapter and the structured optimizer. It checks the relative cost, gradient and
coefficient differences against limits of `1e-8`, `2e-7` and `2e-8`, respectively.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPLINE_BUILD_BENCHMARKS=ON
cmake --build build --target benchmark_super_planner --parallel
./build/benchmarks/planners/benchmark_super_planner \
  --data benchmarks/planners/data --output build/short-segment \
  --case esdf_small_05 \
  --candidate benchmarks/planners/data/super_esdf_small_05_short_segment.candidate --validate-only
```

The replay writes `checks.csv` and returns a nonzero exit code on a failed comparison.
Gradient error uses the infinity norm of the difference divided by the larger of one
and the reference gradient infinity norm. The fixed replay leaves `fd_relative` at zero.
Finite differences run only on perturbed candidates in the regular planner tests.
Agreement on this vector does not bound the error on other meshes.

## Solver results

Inspect the solver's termination status, rebuild its final vector with `update(x)`, and evaluate
the planning constraints. Save the accepted trajectory with `copyPolynomial()` for sampling.

Soft penalties trade constraint violations against cost. Convex-hull bounds cover an entire
piece when all controls satisfy the same convex constraint. For nonconvex ESDF free space,
use trajectory collision checks to assess the complete path.

Construction and evaluation report invalid or nonfinite results through `Status`.
Compiler settings are described in [build and integration](building.md).
