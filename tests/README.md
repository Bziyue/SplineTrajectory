# Tests

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
(cd build && ctest --output-on-failure)
```

| Directory / CTest label | Coverage |
| --- | --- |
| `trajectory/` / `trajectory` | Polynomials, sampling, boundary orders, exact insertion, scaling, residuals and inverse chord length |
| `gradients/` / `gradients` | Energy, waypoint, duration and boundary derivatives, including nonuniform meshes and solver transitions |
| `optimizer/` / `optimizer` | Objective composition, maps, workspace and numerical failures |
| `convex_hull/` / `convex_hull` | Cold storage estimates, checked conversion, derivative bounds, subdivision and adjoints |
| `bspline/` / `bspline` | Independent log-duration projection, capture budgets, physical time, merged quadrature, energy, arrowhead solves and staged GN retries |
| `compile/` / `compile` | Public headers, callback signatures, English/Chinese README programs and API-page programs |
| `support/` | Shared checks and allocation counters |
| `../examples/` / `examples` | Runnable examples and objective gradients |

Run a category with `ctest -L`, or a test with `ctest -R`:

```sh
(cd build && ctest -L optimizer --output-on-failure)
(cd build && ctest -L examples --output-on-failure)
(cd build && ctest -R test_sampler --output-on-failure)
(cd build && ctest -L docs --output-on-failure)
```

Assertion-dependent checks remain enabled in Release; numerical-failure tests also exercise normal Release semantics. Performance measurements are in
[benchmarks](../docs/benchmarks.md) and are enabled separately.

Optimizer allocation checks cover prepared success and rejected-candidate recovery for all three
spline families, using both standard heap counters and Eigen's runtime no-malloc guard.

The B-spline, banded GN and hull tests guard hot operations with both allocation counters.
They compare direct and replayed models, exercise capacity exhaustion and recovery, and verify
that rejected trials preserve the accepted model. The compile fixture checks all five headers.

The API-page check also validates anchors, local assets and repository links without network access.
Mark each complete HTML program with `pre[data-example="unique-name"]` so it is compiled and run.

## Portability and numerical regression

The [verification workflow](../.github/workflows/verify.yml) builds the C++17 consumers in
Release mode with GCC and Clang on Linux x86-64 and ARM64. The default target uses each
compiler's portable instruction set. Set `SPLINE_NATIVE_ARCH=ON` for a separate check of
CPU-specific vectorization on a deployment machine.

`test_nonuniform_gradients` checks rational reference values, solver changes and time scaling
with nonzero endpoint derivatives. With `SPLINE_BUILD_BENCHMARKS=ON`, the
`planner_super_short_segment` test also replays the
[saved MINCO comparison](../docs/numerical_notes.md#short-segment-stress-case).

For cross builds, `CMAKE_CROSSCOMPILING_EMULATOR` supplies the command and arguments
needed to execute target binaries. The README and API checks pass the same command to
their generated programs. For example, a Linux ARM64 toolchain can set
`-DCMAKE_CROSSCOMPILING_EMULATOR="qemu-aarch64;-L;/usr/aarch64-linux-gnu"` when that
directory contains the target runtime.
