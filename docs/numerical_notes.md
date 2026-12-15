# Numerical notes

## Conditioning

Use consistent spatial and time units. Very short segments or large duration ratios increase
roundoff sensitivity in high-order splines. Scale optimization variables and choose minimum
durations appropriate to the planning task.

### Choosing a knot solver

For positive durations, let R be the longest duration divided by the shortest. Cubic splines
use the scalar tridiagonal solve throughout. Quintic and septic splines select one strategy
for both construction and the coefficient adjoint when the durations change.

| Spline | Block LDLT | LDLT with residual correction | Normalized pivoted band |
| --- | ---: | ---: | ---: |
| Quintic | R < 23.00 | 23.00 ≤ R < 406.37 | R ≥ 406.37 |
| Septic | R < 4.34 | 4.34 ≤ R < 36.76 | R ≥ 36.76 |

These rounded thresholds estimate roundoff amplification. For degree d and double precision
epsilon ε, the block estimate is ε R^(d−2). Multiplying it by 2 d! R estimates the effect on the
highest derivative jump. The block solve applies a correction when the latter estimate reaches
√ε. When the block estimate itself reaches √ε, both passes switch to normalized interpolation
equations with partial pivoting. This avoids subtracting large local and adjoint terms in
the physical Hermite map. Accurate coefficients alone do not imply an accurate pullback.

The pivoted band uses `long double` internally and costs more per segment. Its storage is
reserved when the segment count changes. No solver clips durations or changes the input time
axis. Inputs, intermediate powers and outputs must stay in the representable range of their
respective types. These thresholds do not guarantee an error bound for arbitrary inputs.

## Short-segment stress case

The saved septic-spline case
[`super_esdf_small_05_short_segment.candidate`](../benchmarks/planners/data/super_esdf_small_05_short_segment.candidate)
has a shortest duration of about 0.017 s and reproduces a known gradient disagreement between
SplineTrajectory and MINCO. Use the following command to inspect costs, coefficients and
gradients at that candidate:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPLINE_BUILD_BENCHMARKS=ON
cmake --build build --target benchmark_super_planner --parallel
./build/benchmarks/planners/benchmark_super_planner \
  --data benchmarks/planners/data --output build/short-segment \
  --case esdf_small_05 \
  --candidate benchmarks/planners/data/super_esdf_small_05_short_segment.candidate --validate-only
```

The replay reports all backends and returns nonzero when comparisons fail.

## Solver results

Inspect the solver's termination status, rebuild its final vector with `update(x)`, and evaluate
the planning constraints. Save the accepted trajectory with `copyPolynomial()` for sampling.

Soft penalties trade constraint violations against cost. Convex-hull bounds cover an entire
piece when all controls satisfy the same convex constraint. For nonconvex ESDF free space,
use trajectory collision checks to assess the complete path.

Construction and evaluation report invalid or nonfinite results through `Status`.
Compiler settings are described in [build and integration](building.md).
