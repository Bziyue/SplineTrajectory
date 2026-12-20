# Examples

Build from the repository root:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target examples --parallel
./build/examples/basic_optimizer
./build/examples/corridor_optimizer
./build/examples/esdf_optimizer
./build/examples/dynamics_optimizer
./build/examples/convex_hull_optimizer
./build/examples/bspline_banded_gn
```

| Source | Demonstrates |
| --- | --- |
| [trajectory_sampling.cpp](trajectory_sampling.cpp) | Create a spline, sample position/velocity/acceleration and evaluate energy gradients |
| [basic_optimizer.cpp](basic_optimizer.cpp) | Minimum jerk plus total duration |
| [corridor_optimizer.cpp](corridor_optimizer.cpp) | Segment-specific boxes and sampled speed/acceleration penalties |
| [esdf_optimizer.cpp](esdf_optimizer.cpp) | ESDF queries, obstacle gradients and derivative limits |
| [dynamics_optimizer.cpp](dynamics_optimizer.cpp) | Time allocation with fixed waypoints and velocity/acceleration limits |
| [convex_hull_optimizer.cpp](convex_hull_optimizer.cpp) | Bezier control-point bounds with coefficient and time adjoints |
| [parameterized_optimizer.cpp](parameterized_optimizer.cpp) | Custom coordinate maps, auxiliary variables and an objective gradient check |
| [bspline_banded_gn.cpp](bspline_banded_gn.cpp) | Free time, local curvature capture and staged banded GN |

The examples use quintic splines in two and three dimensions.
The library also supports other dimensions and spline families.

## Add your own objective

An objective is a user-defined holder of callable members. Each cost implements `operator()`.
Use `options.duration_weight` for linear total-duration cost, `parameter` for other duration
costs, `integral` for pointwise state costs, and `coefficient` for polynomial or convex-hull costs.
Both built-in weights default to zero; set `energy_weight` explicitly for smoothness. Each callback adds its partials to
the supplied gradient; SplineOptimizer handles the interpolation and decision-variable chain.

The waypoint examples prepare their optimizers before calling the shared
[L-BFGS driver](support/OptimizationExample.hpp). The driver evaluates `initialGuess()` and
passes the objective to L-BFGS. It checks the solver status and reevaluates the returned vector
to verify the cost and restore the accepted polynomial in a single call.
The [basic example](basic_optimizer.cpp) copies that curve with `copyPolynomial()` for later use.
[Penalties.hpp](support/Penalties.hpp) contains the shared box and derivative penalties.

For an ESDF map, replace `CircleDistance::query()` with the map's distance and spatial gradient
in the same coordinate frame.

The L-BFGS examples accept `--check-gradients` for an initial objective check.
The [optimizer reference](../docs/optimizer.md) lists the callback signatures.

The default optimization mask allows durations and interior waypoints to change.
The [convex-hull example](convex_hull_optimizer.cpp) prepares its three derivative workspaces
before solving and calls `evaluateAdd()` on each workspace during evaluation.
