# Benchmarks

The benchmarks compare spline kernels and complete trajectory optimization. All implementations
in each comparison use the same inputs and compiler settings. Results use C++17, Eigen and
Release optimization; **native** adds CPU-specific optimization with `-march=native`, while
**generic** uses the compiler's default target. The README shows native results.

## Single-core regression check

[check_performance.py](../benchmarks/check_performance.py) records 32 median latencies in
microseconds per call. The [reference file](../benchmarks/baselines/9700x-gcc15-native.json)
was measured on one logical CPU of a Ryzen 7 9700X with GCC 15.2, Eigen 3.4 and native
Release flags. A local baseline provides a comparison for a different build or machine.

| Cases | Workload | Measured operation |
| ---: | --- | --- |
| 18 | Cubic, quintic and septic splines in 3D, 32 and 128 segments | Cached update, full refactorization and adjoint |
| 4 | Septic optimizer, 32 and 128 segments, 16 intervals per segment | Cost and gradient with position-only or position-through-jerk integration |
| 6 | Bezier conversion, 64 segments, degrees 3, 5 and 7 | Workspace update and additive adjoint |
| 4 | Joint kinematics, sparse leaves and certified constraints | Joint update, joint adjoint, sparse adjoint and fused leaf cost with adjoint |

The kernel benchmark alternates the first duration between 1.1 and 1.2 seconds to
invalidate every cached factor. The other durations stay at 1.2 seconds. The cached
and adjoint measurements use a uniform mesh. Kernel and optimizer results use the
median of 15 batches of 2,000 and 1,500 calls respectively. Bezier results use the
median of nine batches with adaptive iteration counts.

The following Linux commands select one available CPU for both measurements.
The second build uses the candidate sources and the same build configuration.
The script requires a single-configuration Release build and Python 3.7 or later.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPLINE_BUILD_BENCHMARKS=ON -DSPLINE_NATIVE_ARCH=ON
cmake --build build --parallel 2
cpu=$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
taskset -c "$cpu" python3 benchmarks/check_performance.py build --record build/baseline.json

# After the source change
cmake --build build --parallel 2
taskset -c "$cpu" python3 benchmarks/check_performance.py build --check build/baseline.json
```

Recording requires a new file. Comparison rejects mismatched processor, build metadata
or case sets. A latency increase above the default 10% threshold returns a nonzero exit
code. `--max-regression` changes the threshold in percent. CPU frequency, power limits and
other workloads can affect sub-microsecond measurements. Repeated runs under comparable
load help distinguish persistent changes from noise. CTest checks the comparator with
synthetic data so correctness tests remain independent of host speed.

## Spline kernels

Construction and gradient tests cover cubic, quintic and septic splines at **25 sizes from
4 to 10,000 segments**, with three sets of 3D waypoints and positive, nonuniform durations.
The [README plots](../README.md#spline-kernels-minco-and-large_scale_traj_optimizer) compare
SplineTrajectory with GCOPTER MINCO and `large_scale_traj_optimizer`.

| Operation | SplineTrajectory | MINCO | large_scale |
| --- | --- | --- | --- |
| Construction | `update` | `setParameters` | `generate` |
| General adjoint | `backward` | `propogateGrad` | — |
| Energy gradients | `energyDurationGradient` + `energyWaypointGradient` | Energy partials + `propogateGrad` | `getGradT` + `getGradInnerP` |

Measurements use repeated calls with prepared workspaces and report the median of repeated
batches for each input, then the median across inputs. Construction times the interpolation
step; gradient operations start from the constructed spline. Large_scale's trajectory export
is a separate operation, and its gradient-return allocations are included in gradient timings.

SplineTrajectory computes analytic energy gradients directly. MINCO propagates energy partials
through an adjoint. The energy-gradient plot compares quintic/septic Spline with MinJerk/MinSnap.
Spline gradients include all waypoint positions; common gradient comparisons cover interior
waypoints and segment durations.

At **10,000 segments**, times are **µs/call**:

| Degree | Construction: Spline / MINCO / large_scale (µs) | Adjoint: Spline / MINCO (µs) | Energy gradients: Spline / large_scale (µs) |
| ---: | ---: | ---: | ---: |
| 3 | 135.704 / 523.994 / — | 143.256 / 334.539 | — |
| 5 | 214.582 / 1123.240 / 602.896 | 212.217 / 561.306 | 20.367 / 185.747 |
| 7 | 333.401 / 2027.357 / 1267.267 | 358.002 / 905.576 | 22.884 / 275.796 |

Large_scale provides quintic and septic implementations. Cubic energy gradients are outside
the plotted comparison. Numerical checks compare energy, coefficients and common gradients;
their maximum relative differences from MINCO are `3.25e-12`, `6.98e-14` and `1.29e-11`.
Relative differences use `max(1, reference L∞ norm)` as denominator.

## Planner comparisons

Each project uses 72 saved problems: corridor and ESDF families, with 12 cases at each of
4, 12 and 32 segments. GCOPTER uses quintic minimum jerk; SUPER uses septic minimum snap.
Within each project, the backends share decision variables, geometry, costs, initial guesses,
quadrature and the project's L-BFGS settings.

- **MINCO**: the project's original backend.
- **Direct**: SplineTrajectory interpolation and gradients with the original quadrature and maps.
- **Optimizer**: SplineTrajectory with `SplineOptimizer` cost components and parameterization.

Each row reports the median across 12 case medians. Evaluation uses three rounds of nine
300-call batches; solving uses three repetitions. Timing covers objective evaluation or the
solver loop, with input preparation and result inspection performed separately.

### Native

| Project | Problem | Segments | Cost + gradient, MINCO / Direct / Optimizer (µs) | Solve, MINCO / Direct / Optimizer (ms) |
| --- | --- | ---: | ---: | ---: |
| GCOPTER | Corridor | 4 | 7.204 / 6.834 / 5.893 | 0.336 / 0.323 / 0.274 |
| GCOPTER | Corridor | 12 | 21.487 / 20.265 / 17.602 | 4.804 / 4.482 / 3.963 |
| GCOPTER | Corridor | 32 | 57.016 / 53.811 / 46.872 | 30.261 / 29.623 / 25.056 |
| GCOPTER | ESDF | 4 | 7.218 / 6.858 / 6.331 | 0.829 / 0.788 / 0.711 |
| GCOPTER | ESDF | 12 | 21.518 / 20.306 / 19.003 | 3.375 / 3.177 / 2.949 |
| GCOPTER | ESDF | 32 | 57.131 / 53.763 / 49.500 | 32.517 / 30.895 / 29.390 |
| SUPER | Corridor | 4 | 7.887 / 7.194 / 5.754 | 0.308 / 0.270 / 0.211 |
| SUPER | Corridor | 12 | 23.512 / 21.386 / 17.029 | 8.125 / 7.575 / 5.412 |
| SUPER | Corridor | 32 | 62.772 / 56.940 / 44.880 | 60.795 / 57.230 / 44.637 |
| SUPER | ESDF | 4 | 7.919 / 7.135 / 5.694 | 2.857 / 2.195 / 2.170 |
| SUPER | ESDF | 12 | 23.748 / 21.250 / 16.967 | 5.416 / 4.913 / 3.990 |
| SUPER | ESDF | 32 | 63.220 / 56.503 / 45.159 | 49.105 / 45.243 / 38.576 |

### Generic

| Project | Problem | Segments | Cost + gradient, MINCO / Direct / Optimizer (µs) | Solve, MINCO / Direct / Optimizer (ms) |
| --- | --- | ---: | ---: | ---: |
| GCOPTER | Corridor | 4 | 8.052 / 7.506 / 6.162 | 0.380 / 0.346 / 0.290 |
| GCOPTER | Corridor | 12 | 24.195 / 22.462 / 18.381 | 5.516 / 5.175 / 4.408 |
| GCOPTER | Corridor | 32 | 63.789 / 59.720 / 48.930 | 38.059 / 36.445 / 31.243 |
| GCOPTER | ESDF | 4 | 7.867 / 7.347 / 6.137 | 0.860 / 0.796 / 0.683 |
| GCOPTER | ESDF | 12 | 23.490 / 21.838 / 18.234 | 3.661 / 3.364 / 2.849 |
| GCOPTER | ESDF | 32 | 62.500 / 58.395 / 48.439 | 35.507 / 34.045 / 30.486 |
| SUPER | Corridor | 4 | 8.134 / 7.244 / 6.413 | 0.306 / 0.272 / 0.238 |
| SUPER | Corridor | 12 | 24.114 / 21.432 / 18.890 | 8.565 / 7.399 / 6.840 |
| SUPER | Corridor | 32 | 64.595 / 57.166 / 50.121 | 73.289 / 65.841 / 60.687 |
| SUPER | ESDF | 4 | 7.995 / 7.166 / 6.813 | 2.757 / 2.064 / 2.257 |
| SUPER | ESDF | 12 | 23.863 / 21.244 / 20.120 | 5.405 / 4.888 / 4.539 |
| SUPER | ESDF | 32 | 63.397 / 56.199 / 52.318 | 54.178 / 45.731 / 42.621 |

### Planner validation

Initial and perturbed candidate checks compare costs, gradients and coefficients at the same
decision vector. Maximum gradient differences are `4.13e-14` for GCOPTER and `2.21e-13` for
SUPER; central-difference errors are below `1.3e-6`.

Solve timings use each backend's returned solution. All runs reported successful or stopped
solver codes. Under the corpus's trajectory-agreement thresholds, native Optimizer and MINCO
solutions agree in 67/72 GCOPTER cases and 61/72 SUPER cases. The
[short-segment regression](numerical_notes.md#short-segment-stress-case) measures backend
agreement at a single fixed decision vector independently of the solver trajectory.

## Run the benchmarks

Build from the repository root:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSPLINE_BUILD_BENCHMARKS=ON
cmake --build build --parallel
python3 benchmarks/planners/run_benchmarks.py --mode run \
  --build build --output build/planner-results
python3 benchmarks/planners/summarize.py build/planner-results
```

Add `-DSPLINE_NATIVE_ARCH=ON` to enable CPU-specific optimization. Kernel, sampling and
convex-hull benchmark executables are available in `build/benchmarks/`.

| Source | Coverage |
| --- | --- |
| [Kernel comparisons](../benchmarks/kernels/) | Cubic/quintic/septic MINCO and minimum-jerk/snap kernels |
| [benchmark_kernel.cpp](../benchmarks/benchmark_kernel.cpp) | Construction and adjoints |
| [benchmark_optimizer.cpp](../benchmarks/benchmark_optimizer.cpp) | Objective evaluation and solver callback overhead |
| [benchmark_sampling.cpp](../benchmarks/benchmark_sampling.cpp) | Direct and sequential sampling |
| [benchmark_convex_hull_basis.cpp](../benchmarks/benchmark_convex_hull_basis.cpp) | Basis conversion, subdivision and gradients |
| [Planner corpus](../benchmarks/planners/README.md) | Saved inputs, backend configuration and result files |

GCOPTER and SUPER source revisions are recorded in the [upstream manifest](../benchmarks/planners/upstream/manifest.json).
The large_scale comparison uses the bundled [minimum-jerk and minimum-snap implementations](../include/large_scale_traj_optimizer/).

## Single-threaded optimizer solve check

Each cell compares `aed10db` / `cf1e611`. The [optimizer benchmark](../benchmarks/benchmark_optimizer.cpp)
used the GCOPTER L-BFGS header, 3D septic splines, 16 integration steps and no sample recording.
The integral penalized position alone (order 0) or position through jerk (order 3). Times are
medians of 21 solves pinned to one core on a Ryzen 7 9700X with GCC 15.2 and
`-O3 -DNDEBUG -march=native -fno-fast-math`. To repeat, set `BENCH_LBFGS_HEADER` to the
GCOPTER header path, compile once per `BENCH_DERIVATIVE_ORDER` and run each binary with `21 solve`.

| Order | Segments | Solve (µs) | Iterations | Evaluations | Final cost | Gradient ∞-norm | Return code |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 2 | 15.49 / 14.09 | 24 / 24 | 27 / 27 | 1.877384 / 1.877384 | 1.06e-5 / 1.06e-5 | 1 / 1 |
| 0 | 8 | 868.67 / 609.82 | 420 / 356 | 471 / 391 | 5.874966 / 5.875072 | 0.0947 / 0.2584 | 1 / 1 |
| 0 | 32 | 5373.75 / 4616.80 | 500 / 500 | 552 / 538 | 141.2491 / 141.8843 | 168.97 / 123.17 | -1008 / -1008 |
| 3 | 2 | 27.63 / 27.75 | 29 / 29 | 32 / 32 | 1.981028 / 1.981028 | 1.78e-4 / 1.78e-4 | 1 / 1 |
| 3 | 8 | 1067.68 / 1095.88 | 341 / 347 | 369 / 382 | 6.319322 / 6.319067 | 0.5105 / 0.1901 | 1 / 1 |
| 3 | 32 | 7491.95 / 7582.60 | 500 / 500 | 533 / 547 | 141.7883 / 142.9711 | 112.63 / 66.47 | -1008 / -1008 |

Code 1 means the relative cost change met the stopping criterion. Neither version reached
the gradient tolerance. Both 32-segment cases exhausted the iteration budget (code -1008).
Rounding changes can alter the line search and the number of evaluations. The 8-segment
position solve saved 80 evaluations, while the jerk solve took 13 more. Compare fixed
candidates separately when measuring the cost of a single evaluation.

## Bezier workspace comparisons

The [raw timings](convex_hull_benchmark.csv) come from the native
[`benchmark_convex_hull_basis` executable](../benchmarks/benchmark_convex_hull_basis.cpp).
Pass an output CSV path as its first argument. Each row reports the median of nine timed
batches on one core of the Ryzen 7 9700X. Preparation is outside the timed loop for workspace
updates and additive adjoints. The `forward` rows include workspace construction.

The last six rows use 32 nonuniform 3D septic segments with one subdivision. The
`kinematics` rows cover all three physical derivatives through order 2, with 1,344 controls
in total. The `sparse` rows use position partials on every eighth leaf, with the other rows
zeroed for the dense reference. Selection and cost evaluation are outside the timed region.

| Operation | Reference (µs) | Alternative (µs) |
| --- | ---: | ---: |
| Update position, velocity and acceleration | 1.830 independent | 1.069 joint |
| Add all three adjoints | 1.940 independent | 1.310 joint |
| Add position adjoint at 12.5% activity | 0.637 dense | 0.137 active leaves |

## Changing-duration evaluation check

A separate single-core check compares `aed10db` / `8bb0cc1` using the same processor and
native compiler settings as the solve check. The 32-segment 3D septic problem uses the
optimizer benchmark's waypoints and quadratic integrand, energy weight 0.01 and duration
weight 0.2. Evaluations alternate between the initial vector and a copy with
`0.03 * sin(i + 1)` added to duration coordinate i. Each number is the median of three
runs, each using the median of nine 500-call batches. The numbers include the complete
objective and gradient evaluation with sample recording disabled.

| Highest integral derivative | 16 steps (µs) | 64 steps (µs) |
| --- | ---: | ---: |
| Position | 6.094 / 5.347 | 13.844 / 8.493 |
| Velocity | 7.423 / 7.369 | 18.934 / 16.974 |
| Acceleration | 9.001 / 9.314 | 24.944 / 24.378 |
| Jerk | 10.123 / 10.190 | 29.378 / 27.765 |
| Snap | 11.938 / 11.427 | 36.062 / 32.696 |

The 16-step acceleration case took 3.5% longer and the jerk case took 0.7% longer in this
run. At 64 steps, the largest reduction was 38.7% for the position-only integrand. The
eight-node position kernel requires a position-only integral at preparation and no recording.
