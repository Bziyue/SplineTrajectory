# B-spline optimization and banded Gauss–Newton

Use `BSplineBasis<Spline>` for local control-point variables and a fixed knot-spacing pattern.
Use [SplineOptimizer](optimizer.md) for independently mapped waypoints and durations.
Both accept `SplineInput<DIM>`, return `EvaluationResult` from `evaluate(x, gradient, callback)`
and support `checkGradients` and `exportSpline(x, output)`.

## Fit and change physical time

`prepare(input, options)` uses the endpoints, effective boundary derivatives, start time and
duration sum. By default the input durations determine the knot ratios. An explicit
`options.ratios` overrides them. The overload taking segment count, endpoints and total
duration uses uniform spacing if ratios are empty. Fit the interior values with
`fitFromWaypoints(points, total_seconds, x)` or `fitFromSpline(source, x)`.

For N spans, the first N − 1 control rows in the decision vector are free, in point-major
order. The optional final scalar encodes the mean duration s. With normalized ratios rᵢ
summing to N, span i lasts s rᵢ seconds. The total duration is Ns. The lower bound
`minimumTimeScale()` equals `min_segment_duration / min(rᵢ)` and is open.

| Operation | Effect |
| --- | --- |
| `optimizesTime()` | True for a prepared basis with a free time coordinate |
| `timeScale(x)`, `totalDuration(x)`, `segmentDurations(x, out)` | Read mean, total or per-span seconds |
| `setTimeScale(x, seconds)`, `setTotalDuration(x, seconds)` | Set mean or total duration |
| `scaleDuration(x, factor)` | Multiply the current duration by a positive factor |
| `addDurationMetric(x, weight, model)` | Add the nonnegative approximation w T (s′/s)² to the time diagonal of an assembled model. Fixed time contributes zero. |

Time writes require a prepared free-time basis, matching dimensions and a representable result
above the floor. A failure leaves x unchanged. A successful write preserves every free control.
The eliminated controls still enforce physical boundary derivatives, so a time change can alter
the shape. For shape preservation, use [rescaleTime](trajectory.md#physical-time-and-refinement).

## Local independent durations

For a quintic spline, initialize once using `fitFromSpline` or `fitFromWaypoints`. Call
`basis.exportControls(x, controls)` to copy all N + 5 rows including both clamped ends.
The output is independent of the basis and remains unchanged on failure.
For span i use rows i through i + 5 and durations i − 4 through i + 4, inclusive.
Pad outside the knot range with zeros. Each physical duration must be finite and positive.
These inputs define a local B-spline calculation independent of the prepared global time scale.

```cpp
using Span = SplineTrajectory::QuinticBezierSpan<3>;
Span::Controls local, bezier;
Span::Durations widths{};
for (int k = 0; k < 6; ++k) {
    local[k] = controls.row(i + k).transpose();
}
for (int k = 0; k < 9; ++k) {
    const int j = i + k - 4;
    if (j >= 0 && j < int(times.size())) {
        widths[k] = times[j];
    }
}
Span::Jacobian jac;
const auto status = Span::extract(local, widths, bezier, &jac);
```

Check `status` before reading the result. The optional last argument may be omitted.
`jac.controls(k,j)` is the scalar weight of input row j in output k.
`jac.log_duration[k].col(j)` is the derivative with respect to log seconds of interval j
with input controls fixed. Entries for repeated knots are zero. For a clamped moving end,
differentiate the affected boundary controls separately, or hold their defining intervals
fixed. Uniform log shifts cancel for fixed controls. Physical derivatives and integrals
still need their own duration factors.

The implementation evaluates the blossom at both ends of the span. Each interpolation
weight a is the sum of widths to the left of the evaluation knot divided by the width of the
current knot interval. Its derivative for an included width h is
`(indicator_left − a) h / interval_width`. The [test](../tests/bspline/test_quintic_span.cpp)
checks each column and compares with the independent clamped polynomial solution.
Independent times are explicit inputs here. The decision layout of `BSplineBasis` remains
unchanged.

## Samples, energy and capture

`energy(x)` returns the unweighted physical minimum-derivative integral, including when
`energy_weight == 0`. `visitQuadrature(x, visitor)` calls `visitor(info, state)` in order.
The visitor returns void or a Status to stop on error. The borrowed state rows contain
position through jerk. With K intervals per span, N K + 1 trapezoidal nodes include each
join once, using its right-hand state and the sum of both incident half weights.
`info.trajectory_time` is absolute and `info.weight` is in seconds. These queries reuse
exclusive projection buffers and preserve the last capture.

A cost callback receives `(info, state, output)` and returns Status. Write the unweighted
density, state partials and explicit time partial into `output`. Optional terms use
`addCurvature`, `addDerivativeCurvature` or `addIsotropicCurvature`. Pass nullptr for
built-in costs alone. Defaults are unit energy weight, zero duration weight and eight
intervals per span. The waypoint optimizer defaults to zero energy and 64 intervals.

`BSplineBasis<Spline>::storageRequirements(N, options)` reports `basis_bytes`,
`evaluation_bytes`, `capture_bytes`, `node_count` and `capture_capacity` without allocating.
These are logical array sizes for a fresh preparation. Container overhead, retained excess
capacity, fitting scratch, the external model and user outputs are excluded.

- `evaluate(x, callback, cost, gradient)` computes first derivatives.
- `evaluateWithModel(x, callback, cost, gradient, model)` assembles curvature directly.
- `evaluateCapture(x, callback, cost, gradient)` records a trial for
  `assembleCapturedModel(model)`. Replay reuses projections without invoking the callback.
- `options.capture.terms_per_node` defaults to 4. The pool is shared across nodes and term
  types. Set it to 7 to reserve seven terms per node on average. The individual callback
  output limits still apply. Exhaustion returns `ResourceLimit` and invalidates the snapshot.
- `options.capture.enabled = false` releases the capture arrays. First-order evaluation
  and direct assembly remain available. Capture then returns `InvalidState`.

A new preparation or capture attempt withdraws the previous snapshot. Fits, exports and
finite-difference diagnostics can allocate. Evaluations, read-only projections and replay
reuse matching output and model storage. Use one workspace per concurrent solve.

## Acceptance and diagnostics

The [runnable example](../examples/bspline_banded_gn.cpp) uses the following protocol.

```cpp
auto objective = SplineTrajectory::makeCapturedBandedObjective(basis, sample_cost);
SplineTrajectory::BandedGNSolver solver;
SplineTrajectory::BandedGNResult report;
const auto status = solver.solveStaged(x, objective, {}, report);
if (!status) return status;
return basis.exportSpline(x, output);
```

The adapter borrows the basis and sample cost. Its optional third argument is a regularizer
owned by value, called as `regularization(x, step, model) -> Status`. The step pointer
is null at initialization and borrowed only during an accepted assembly.
`AdaptiveDiagonalDamping(options)` implements this policy. Configure its limits,
step fractions, weak and strong gain thresholds, growth factors and decay.
The default limits keep the diagonal shift at one. The optional strategy is independent
of numerical factorization retries. Pass no regularizer to leave the model unchanged.

| Stage | Responsibility |
| --- | --- |
| `linearizeInitial(x, cost, gradient, model)` | Evaluate and assemble once |
| `evaluateTrial(x, cost, gradient)` | Leave the current model untouched. A numerical failure triggers backtracking. Other failures propagate. |
| `linearizeAccepted(x, step, model)` | Assemble from the last accepted trial, including before a convergence test |

`AcceptedStepInfo` records the one-based iteration and line-search count, zero-based
damping attempt, both costs, step fraction α, current full direction norm and actual
displacement norm. Its directional derivative is gᵀp. The linear predicted reduction is
−α gᵀp. The adaptive gain divides actual improvement by this first-order prediction.

`solve(x, eval, options, &report)` shares the same loop. Its callback receives
`(x, need_model, cost, gradient, model)`. Each model request counts as another objective
evaluation. Use the staged protocol for replay-only assembly.

`objective_evaluations` includes failed callback attempts and excludes replay.
`model_assemblies` counts assembly requests. `line_search_trials` includes candidates
rejected before a callback. `damping_retries` excludes the first attempt per iteration.
`initial_cost` is empty until a valid initial evaluation. `cost`, `gradient_inf_norm`
and `iterations` describe the accepted state. Check Status first. An iteration limit
returns success with `converged() == false`. Only the gradient and relative-cost
criteria indicate convergence. Matching repeat solves reuse the solver storage.
