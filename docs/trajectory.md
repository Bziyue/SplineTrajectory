# Trajectories, sampling and gradients

`CubicSplineND<DIM>`, `QuinticSplineND<DIM>` and `SepticSplineND<DIM>` interpolate waypoints and
minimize squared acceleration, jerk and snap, respectively. They share the `SplineND<DIM, DEGREE>`
interface.

## Physical input and construction

`SplineInput<DIM>` holds N positive segment durations, N+1 waypoint rows, endpoint derivatives
and a common `start_time`. Rows are points; columns are spatial coordinates. `WaypointMatrix`
and `CoefficientMatrix` share the same row-major Eigen type (column-major for DIM=1).

```cpp
using Spline = SplineTrajectory::QuinticSplineND<3>;
SplineTrajectory::SplineInput<3> input;
input.durations = {1.2, 1.5};
input.waypoints.resize(3, 3);
input.waypoints << 0, 0, 0, 1, 0.5, 0, 2, 0, 0;
input.start_time = 2.0;
input.boundary.start.v << 0.2, 0, 0;
Spline spline;
if (const auto status = spline.update(input); !status) return status;
```

`BoundaryConditions<DIM>` has `start` and `end`, each with `v/a/j`. Positions belong only to
`waypoints`. Derivatives default to zero: cubic uses velocity, quintic adds acceleration, septic
adds jerk.

`update(durations, waypoints, start_time, boundary)` accepts the same data separately.
`updateFromBreakpoints(knots, waypoints, boundary)` accepts N+1 strictly increasing times.
These times and `start_time` use the caller's trajectory time axis. All forms return `Status`
and reuse storage when the segment count stays the same. Query the spline after a successful
update. Failed construction clears the visible polynomial and retains storage for retry.

Every waypoint is an interpolation constraint here. In an optimizer, mask-selected input values
are initial guesses that may change; see [physical input and optimization choices](optimizer.md).

## Sampling and lifetime

```cpp
const auto &poly = spline.polynomial();
auto position = poly.evaluate(2.5);
auto state = poly.evaluateDerivatives<2>(2.5); // p, v, a
Spline::WaypointMatrix velocities;
poly.evaluate(std::vector<double>{2.0, 2.5, 3.0}, velocities, SplineTrajectory::Deriv::Vel);

auto trajectory = spline.copyPolynomial(); // Independent owning snapshot.
auto sampler = trajectory.makeSampler<3>();
auto times = trajectory.generateTimeSequence(0.01);
if (!times) return times.status();
for (double time : times.value()) {
    const auto pvaj = sampler.evaluateDerivatives(time);
    // Consume pvaj[0] through pvaj[3].
}
```

`polynomial()` borrows the spline's owner; `copyPolynomial()` copies it. An update, assignment,
move or destruction invalidates borrowed segments, iterators and samplers. A sampler owns its
cursor and cached derivative coefficients but borrows the source. Keep the source alive and
unchanged, and use a separate sampler for each traversal. Sequential queries reuse current-segment
coefficients; backward jumps work too.

Queries use trajectory time. `poly[i].evaluateLocal(t)` uses seconds from segment i's start.
Interior knots select the right segment; the final knot selects the last. Outside queries
extrapolate the endpoint polynomial. Derivatives above the polynomial degree are zero.
`DerivativeOrder` accepts an integer or `Deriv`, defaults to position, and supports equality.

## Outputs and allocation

| Form | Behavior |
| --- | --- |
| `auto result = function(...)` | Returns owning data; dynamic results may allocate |
| `function(..., owning_output)` | Overwrites, resizes as needed and reuses matching storage |
| `function(..., Eigen::Ref/output_block)` where supported | Overwrites a matching preallocated view; no resizing |
| `functionAdd(..., output)` | Accumulates into matching storage; no clearing or resizing |

Batch point matrices have one sample per row. `evaluateDerivatives<R>(times, output)` uses an
array of R+1 matrices, indexed by derivative order. Use output buffers separate from the inputs.

## Energy and adjoints

```cpp
const double energy = spline.energy();
auto gradient = spline.energyGradient();
// gradient.waypoints: (N+1) x DIM, including both endpoint positions.
// gradient.durations: N; gradient.boundary.start/end: v, a, j.
auto waypoint_gradient = spline.energyWaypointGradient();
auto boundary_gradient = spline.energyBoundaryGradient(); // Derivatives only.
```

`Spline::Gradients` / `SplineGradients<DIM>` owns `waypoints`, `durations` and `boundary`.
`energyWaypointGradient()` returns all N+1 position gradients; `energyBoundaryGradient()`
returns `BoundaryConditions<DIM>` containing only derivative gradients. Unsupported derivative
fields are zero. `energyDurationGradient()` computes the total duration gradient through the
interpolation constraints. These separate methods retain their on-demand computation.

`energyCoefficientPartials()` and `energyDurationPartials()` instead treat local coefficients
and durations as independent inputs. For a custom coefficient-space cost, accumulate both
partials and call `spline.backward(coefficient_partials, duration_partials, output)` to obtain
physical gradients. The [adjoint equations](architecture.md#coefficient-adjoint) reuse
the construction factorization.

Overwrite forms resize a default-constructed `Spline::Gradients` automatically. For accumulation,
use `output.setZero(spline.numSegments())`, then `energyGradientAdd(output, weight)`.
When both values are needed, `energyAndGradient(output)` returns the energy and overwrites the
gradient. `energyAndGradientAdd(output, weight)` returns the weighted energy and adds its gradient
to pre-sized storage. The cubic, quintic and septic kernels minimize acceleration, jerk and snap respectively.
`output.setZero()` clears without changing shapes; `size()` reports segment count.
`addWaypoint(i, partial)` accepts a row or column vector/expression and adds to row i, from 0 to N.

## Polynomial storage and time operations

`PPolyND<DIM, MaxCoefficients>` stores coefficients by segment, in ascending powers of local
physical time. Capacity is a coefficient count, not degree. Spline traits are `kDimension`,
`kDegree`, `kCoefficientCount` and `kMinDerivativeOrder`.

`PPolyND::create`, `zero` and `constant` return owning polynomials; `update` returns `void`.
Use finite coefficients, strictly increasing knots and matching dimensions. `operator[](i)`
returns a borrowed segment for an index in `[0, numSegments())`.

`extractInterval(begin, end)` preserves the source time axis. `rebased(new_start)` explicitly
shifts it without changing local coefficients. `appendRebased(other)` shifts an arbitrary-origin
suffix to the receiver's end, retaining its boundary values. Transforms return `StatusOr<T>`
or `Status` when they can fail.
See [numerical notes](numerical_notes.md) for conditioning.

## Physical time and refinement

`spline.copyInput()` owns the original durations, waypoint rows, start time and canonical
boundary. It requires a valid spline. `Spline::kBoundaryDerivativeOrder` is 1, 2 or 3
for degree 3, 5 or 7. `validateBoundary` checks only these physical derivatives.
`canonicalBoundary` clears unused fields, including nonfinite values.
`hasStationaryBoundary` tests effective derivatives for exact zero.
`validateDuration(seconds)` checks the reciprocal powers used by that degree.
A successful precheck cannot guarantee finite coefficients for arbitrary waypoint magnitudes.

`rescaleTime(source, factor, output)` keeps the start time and geometry. It multiplies
each duration by a positive factor λ and each boundary derivative of order r by
`derivativeScale(r, λ)`, equal to λ⁻ʳ. The integral changes by λ to the power
1 − 2m, or −degree. Use `scaledEnergy<Spline>(energy, λ)` for this conversion.
The input and output spline may be the same object.

```cpp
auto refined = SplineTrajectory::insertKnots(spline, {{0, 0.25}, {0, 0.75}}, 0.01);
if (!refined) return refined.status();
Spline output;
if (auto status = output.update(refined.value().input); !status) return status;
auto errors = SplineTrajectory::interpolationResiduals(output);
if (!errors) return errors.status();
```

Insertions use original zero-based segment indices and fractions strictly inside (0, 1).
Order pairs strictly by segment then fraction. Every resulting duration must be positive
and at least the requested minimum in seconds. The last child uses the remaining time.
In exact arithmetic, the original minimizer satisfies all added interpolation constraints.
Reconstruction in floating point depends on the conditioning of the refined mesh.

`RefinedSplineInput<DIM>` maps each original and inserted knot to a new waypoint row
through `original_knot_indices` and `inserted_knot_indices`. Each new segment maps back
through `source_segments`. All indices start at zero. `SplineResidualReport::max_error[r]`
and `worst_segment[r]` report the largest Euclidean residual and its segment. Order zero
checks both sides of every piece. Orders 1 through `boundary_order` check only the exterior
clamps. Each order keeps its own physical units and the caller chooses tolerances.

## Inverse chord length

`ArcLengthTable<DIM>::prepare(poly, intervals_per_segment)` samples a continuous polynomial
uniformly in each piece's local time. The table owns its samples. A failed rebuild clears it.
`length()` sums chords. This differs from the velocity integration in `poly.length()`.
`pointAtLength(distance)` linearly interpolates the sampled polyline and
`timeAtLength(distance)` interpolates absolute seconds. To obtain an exact polynomial point
at that approximate time, evaluate the source polynomial separately.

Queries accept finite distances in [0, length()]. Interior plateaus return the earliest
matching time. Positive total length maps to the final time, including a stationary tail.
A stationary trajectory accepts only zero and returns the initial point and time.
Preparation rejects nonfinite samples, collapsed times and positive chords too small to
advance the cumulative length. Queries on an unprepared table return `NotPrepared`.

## Scalar and vector costs

`smoothHinge(excess, width)` joins zero to a unit-slope line over a positive width with
a C² quartic. `ScalarPenalty` holds the value and its first two derivatives.
`squaredNormPenalty(value, inverse_limit_squared, weight, smoothing_width)` applies this
function to the normalized squared norm minus one. The Hessian is
`isotropic_curvature * I + radial_curvature * normal * normal.transpose()`.
Use finite inputs, a positive inverse squared limit, a nonnegative weight and a positive
smoothing width. `projectFixedDurationGradient(g)` subtracts the mean in place, projecting
a physical duration gradient onto the zero-sum tangent space. It does not enforce lower bounds.
