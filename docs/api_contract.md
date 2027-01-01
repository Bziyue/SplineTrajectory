# C++17 source compatibility

The public interface consists of the documented names in `SplineTrajectory` exposed by the
five standalone headers. A consumer can copy these headers together or link the CMake
interface target. Changes to private storage and `detail` implementations may require a rebuild.
Object layout, compiler ABI and bitwise equality across instruction sets are outside this contract.

| Entry point | Stable contract |
| --- | --- |
| `SplineTrajectory.hpp` | Cubic, quintic and septic splines consume `SplineInput<DIM>`. Construction returns `Status`. The polynomial uses ascending powers in local seconds. |
| `SplineOptimizer.hpp` | Preparation owns a copy of the physical input and accepts `OptimizerOptions`. Evaluation returns `EvaluationResult` and writes the decision gradient. |
| `SplineConvexHull.hpp` | Bezier workspaces use source segment order, then increasing leaf index. Additive adjoints preserve existing coefficient and duration contributions. |
| `SplineBSpline.hpp` | Local free controls, optional time scale, merged quadrature and explicit capture budget. `exportControls` includes both clamps. `QuinticBezierSpan` returns a fixed-size local projection and optional Jacobian. |
| `SplineBandedGN.hpp` | Banded model and shared solver loop with ordinary and staged objectives. |

## Change review

Existing call forms, default behavior, physical units, row ordering, ownership and failure semantics
are compatibility requirements. Additions must preserve overload resolution for existing callers.
A deliberate breaking change requires an explicit migration entry and corresponding consumer tests.
The [compile fixture](../tests/compile/public_api.cpp) checks representative public types and
call expressions. The [negative tests](../tests/compile/check_contracts.py) reject dangling
temporary views and invalid objective signatures. Numerical tests cover the runtime contracts.

[Migration history](api_migration.md) records earlier naming and ownership changes.
