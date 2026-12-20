# Convex-hull representations

`SplineConvexHull.hpp` converts power-basis polynomials and their derivatives to Bezier
control points. Subdivision and coefficient/duration adjoints are supported. The original curve is unchanged.

## Prepare before solving

```cpp
#include "SplineConvexHull.hpp"

SplineTrajectory::ConvexHullWorkspace<3> hull;
if (auto status = hull.prepare(spline.polynomial(), {SplineTrajectory::Deriv::Pos, 2}); !status) return status;
Spline::CoefficientMatrix control_partials(hull.numPieces() * hull.controlsPerPiece(), 3);
Spline::CoefficientMatrix coefficient_partials(spline.numSegments() * Spline::kCoefficientCount, 3);
Eigen::VectorXd duration_partials(spline.numSegments());

// Repeat for each candidate with the same topology:
hull.update(spline.polynomial());
control_partials.setZero();
// Accumulate the cost's control-point partials here.
hull.backward(control_partials, coefficient_partials, duration_partials);
```

`prepare(poly, options)` or `prepare(segments, coefficient_count, options)` allocates the workspace
and shares immutable conversion data. `update(poly)` computes controls for the prepared topology
and reuses storage. Prepare each cost's workspace before solving, as shown in the
[convex-hull optimizer example](../examples/convex_hull_optimizer.cpp).

For occasional calls, `update(poly, options)` prepares when `matches(poly, options)` is false.
It may allocate on first use or topology/options change. Matching repetitions reuse storage.
`toBezier(poly, derivative, depth)` and
`ConvexHullWorkspace<D>::fromPPoly(poly, options)` return owning, already updated workspaces.
Reuse a workspace for repeated evaluations.

`HullOptions` contains `{derivative_order, subdivision_depth}`, defaulting to
position and depth zero. Orders accept `Deriv` or integers via `DerivativeOrder`. Order must be
between zero and the source degree; depth is in [0,16]. Each additional depth doubles the
number of pieces and their storage. Use a separate workspace for each concurrent evaluation.

Use `ConvexHullWorkspace<D>::validateTopology(segments, coefficient_count, options)` to get a
`Status` before allocation. Preparation rejects invalid counts, orders, depths, unrepresentable
matrix sizes and overflowing derivative multipliers. A rejection clears the workspace, including
previous controls. Check `isPrepared()` before a fixed-topology update. The joint workspace also
rejects source degrees below two.

Validation checks arithmetic limits only. Allocation can still fail if memory is insufficient.
For c controls per leaf and L leaves per segment, the shared forward transform uses L × c²
doubles. For c ≤ 8 a cached transpose uses the same amount again. Workspaces share these
matrices while their topology is live. Control storage uses segments × L × c × D doubles
per workspace, in addition to piece metadata and coefficient buffers. Choose a depth that
fits the application budget. Physical coefficients and time powers must remain representable.

## Storage and numeric checks

Both `storageRequirements(poly, options)` and
`storageRequirements(segments, coefficient_count, options)` return
`StatusOr<HullStorageRequirements>`. The query performs checked arithmetic without
allocating, creating a kernel or locking the cache. It reports the source shape, controls
per piece, pieces per segment and total pieces.

| Field | Numeric payload |
| --- | --- |
| `shared_kernel_bytes` | One cold-cache kernel, including the optional adjoint, factors and leaf offsets |
| `workspace_bytes` | One instance's controls, metadata, duration scales and normalized derivatives |
| `preparation_scratch_bytes` | Basis matrix and, for subdivision, restriction and extended-precision matrices |

Count a shared kernel once per live topology. The estimates exclude allocator overhead,
container and cache bookkeeping, external gradient buffers, other cached kernels and
implementation-specific matrix multiplication scratch. Allocation failure still propagates.

All three workspaces return `Status` from `prepare`. For trusted input the dense and joint
workspaces retain the fast `update(poly)` path. `updateChecked(poly)` verifies the prepared
shape, times, finite coefficients and resulting controls. Failure withdraws the current
result while preserving the prepared topology. The constraint workspace streams all leaves
for the same diagnostic and retains no full mesh. A fast update's `isValid()` only indicates
publication. It does not certify finite arithmetic.

`derivativeNormBound(poly, segment, order)` computes the largest Bernstein control norm
for one derivative in physical units. It uses fixed-size stack vectors. Orders above the
degree return zero. The result is a floating-point convex-hull estimate without directed
rounding guarantees.

## Piece views and gradients

Depth d makes 2^d pieces per source segment. Controls have one spatial point per row, ordered by
piece. A piece has `controlsPerPiece()` rows. `hull.piece(i)` is a borrowed proxy:

```cpp
const auto piece = hull.piece(i);
const auto controls = piece.controls();
const int corridor = piece.info().source_segment;
// controls.row(local) is one control point; info also provides physical start_time/duration.
```

`pieceInfo(i)`, `pieceControls(i)`, `pieceInfos()` and `controls()` provide direct access.
Piece views refer to the last update and remain valid until the workspace changes or is destroyed.

| Form | Behavior |
| --- | --- |
| `backward(control_partials)` | Returns owning `{coefficients, durations}` |
| `backward(control_partials, result)` | Overwrites an owning BackwardResult, resizing if needed |
| `backward(control_partials, coefficient_partials, duration_partials)` | Overwrites owning outputs; matching sizes reuse storage |
| `backwardAdd(control_partials, coefficient_partials, duration_partials)` | Adds to matching preallocated outputs; no resizing or clearing |
| `backwardAdd(control_partials, gradient_view)` | Adds directly to a coefficient-stage gradient view |
| `backwardActiveAdd(control_partials, active_pieces, gradient_view)` | Reads only selected leaves and adds their partials |

For sparse costs, reserve the list once and collect the strictly increasing zero-based indices
of leaves with nonzero derivatives. Pass the full control-partial matrix. Skipped rows need
no initialization. An empty list adds nothing. The overload taking separate coefficient and
duration outputs follows the same rules. Use the dense path when most pieces contribute.

`spline.backward(gC, gT)` maps both coefficient and independent duration partials through
interpolation to waypoint, boundary and duration gradients.

For costs that depend directly on piece start times/durations, `backwardPieceTimesAdd()` adds
those separate partials to source duration/start-time gradients. It also accepts a coefficient
gradient view. This is additional to the control conversion's duration partials.

Use finite control partials matching `controls()`, with separate output buffers.

## Optimizer integration

A user-defined objective holds a callable `coefficient` member. Its `operator()` receives
`ParameterView<Spline>` and `CoefficientGradientView<Spline>`. Prepare its hulls and gradients
after successful optimizer preparation, then use fixed-topology `hull.update(state.polynomial)`
and `hull.backwardAdd(control_partials, gradient)` in the callback.

A curve piece lies in the convex hull of its controls. If every position control lies inside one
convex corridor, the entire piece lies there. Velocity/acceleration controls give conservative
bounds on those derivatives. Subdivision tightens the bounds. Apply these bounds to convex
constraints; use trajectory collision checks for nonconvex ESDF free space.

## Basis conversion

For a degree-`d` piece and physical derivative order `r`, let `n = d − r`. In normalized
time `u = t/T`, the derivative has coefficients `a`. Its Bernstein controls `b` satisfy

```math
a_j = \frac{(j+r)!}{j!} T^j c_{j+r}, \qquad
b_i = \sum_{j=0}^{i} \frac{\binom{i}{j}}{\binom{n}{j}} a_j,
\qquad 0 \le i \le n.
```

Subdivision composes this conversion with an affine local-time transform for each leaf.
Let `M` stack the leaf transforms in piece order. For control partials `g_b`, the transpose
`g_a = Mᵀ g_b` gives the independent coefficient and duration partials

```math
g_{c_{j+r}} = \frac{(j+r)!}{j!} T^j g_{a_j}, \qquad
g_T = \frac{1}{T} \sum_{j=1}^{n} j \langle g_{a_j},a_j\rangle.
```

The [spline adjoint](architecture.md#coefficient-adjoint) accounts for interpolation.
Any explicit dependence on leaf start times or widths contributes separately.

[Detailed derivation (中文)](convex_hull_basis_zh.md)

## Joint position, velocity and acceleration

Use `BezierKinematicsWorkspace<D>` for a polynomial of degree n ≥ 2 when a cost needs all three
sets of controls on the same mesh. The original workspaces remain useful for individual
derivatives, different subdivision depths or sparse adjoints.

```cpp
SplineTrajectory::BezierKinematicsWorkspace<3> joint;
if (auto status = joint.prepare(spline.polynomial(), 1); !status) return status;
joint.update(spline.polynomial());
const auto &positions = joint.positions();
const auto &velocities = joint.velocities();
const auto &accelerations = joint.accelerations();
// Compute dP, dV and dA with the shapes of their corresponding controls.
joint.backwardAdd(dP, dV, dA, coefficient_partials, duration_partials);
```

The three matrices have n + 1, n and n − 1 rows per piece. Use
`joint.accelerationHull().pieceInfo(i)` for the shared piece times and source index.
The joint path converts acceleration directly. For each leaf of duration h, it advances
velocity by h Aᵢ / (n − 1) and position by h Vᵢ / n. It carries endpoints between adjacent
leaves and restarts from the source constant and linear coefficients at every segment.
Both copies of a shared endpoint accept partials. The reverse pass includes both step sizes'
dependence on the source duration and needs one scratch matrix shaped like the accelerations.
