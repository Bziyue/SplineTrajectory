#define EIGEN_RUNTIME_NO_MALLOC
#include "TestSupport.hpp"
#include "SplineOptimizer.hpp"
#include "SplineConvexHull.hpp"
#include <iostream>
#include <stdexcept>
#include <type_traits>

namespace
{
using Spline = SplineTrajectory::QuinticSplineND<3>;
using Optimizer = SplineTrajectory::SplineOptimizer<Spline>;
using Matrix = Spline::CoefficientMatrix;

using spline_test::require;

template<class Curve = Spline>
SplineTrajectory::SplineInput<Curve::kDimension> makeProblem()
{
    SplineTrajectory::SplineInput<Curve::kDimension> problem;
    problem.durations = {1.2, 1.5};
    problem.start_time = 2.0;
    problem.waypoints.resize(3, 3);
    problem.waypoints << 0,0,0, 1,0.2,0.1, 2,0,0;
    return problem;
}

struct DurationCost
{
    template<class Curve>
    SplineTrajectory::EvaluationResult operator()(const SplineTrajectory::ParameterView<Curve> &state,
        SplineTrajectory::ParameterGradientView<Curve> &output) const
    {
        const auto &times = state.durations;
        auto &gradient = output.durations;
        double cost = 0.0;
        for (double duration : times) cost += duration;
        gradient.array() += 1.0;
        return {cost, SplineTrajectory::Status::success()};
    }
};

struct ScalingSpatialMap
{
    explicit ScalingSpatialMap(double factor) : scale(factor) {}
    double scale;
    mutable int inverse_calls = 0;
    int dimension(int) const { return 3; }
    SplineTrajectory::StatusOr<Eigen::Vector3d> forward(const Eigen::Ref<const Eigen::VectorXd> &x, int) const { return Eigen::Vector3d(scale * x); }
    SplineTrajectory::StatusOr<Eigen::Vector3d> inverse(const Eigen::Vector3d &point, int) const { ++inverse_calls; return Eigen::Vector3d(point / scale); }
    SplineTrajectory::Status backward(const Eigen::Ref<const Eigen::VectorXd> &, const Eigen::Vector3d &gradient,
                      int, Eigen::Ref<Eigen::VectorXd> output) const { output = scale * gradient;
        return SplineTrajectory::Status::success();
    }
};

struct Parameterization
{
    SplineTrajectory::IdentityTimeMap time;
    ScalingSpatialMap space;
    SplineTrajectory::NoAuxiliaryMap auxiliary;
};

void testOwnershipAndMovement()
{
    using Mapped = SplineTrajectory::SplineOptimizer<Spline, Parameterization>;
    static_assert(!std::is_default_constructible_v<Mapped>, "Non-default maps must not be silently constructed");
    static_assert(!std::is_copy_constructible_v<Mapped> && !std::is_copy_assignable_v<Mapped>, "A workspace has one owner");
    static_assert(std::is_move_constructible_v<Mapped>, "Owned workspaces support movement");
    Parameterization maps{{}, ScalingSpatialMap(2.0), {}};
    Mapped optimizer(maps);
    maps.space.scale = 7.0;
    const auto problem = makeProblem();
    require(bool(optimizer.prepare(problem, SplineTrajectory::NoObjective{})), "owned map preparation");
    const auto x = optimizer.initialGuess();
    require(std::abs(x(optimizer.layout().waypoints.front().offset) - 0.5) < 1e-14,
            "owned maps are independent of later caller changes");
    struct Objective { DurationCost parameter; } objective;
    Eigen::VectorXd gradient(x.size());
    auto moved = std::move(optimizer);
    require(!optimizer.isPrepared() && moved.isPrepared(), "move invalidates source preparation");
    require(!optimizer.polynomial().isValid(), "moved-from polynomial is invalid");
    require(bool(moved.evaluate(x, gradient, objective)), "moved workspace remains usable");
    Mapped assigned(Parameterization{{}, ScalingSpatialMap(3.0), {}});
    assigned = std::move(moved);
    require(!moved.isPrepared() && bool(assigned.evaluate(x, gradient, objective)), "move assignment transfers workspace");
    auto borrowed = SplineTrajectory::makeOptimizer<Spline>(std::cref(maps));
    require(bool(borrowed.prepare(problem, SplineTrajectory::NoObjective{})), "explicitly borrowed parameterization");
    const auto borrowed_x = borrowed.initialGuess();
    auto editable_initial = borrowed.initialGuess();
    editable_initial.setZero();
    require(maps.space.inverse_calls == 1, "initial coordinates are encoded only during preparation");
    require(borrowed.initialGuess().isApprox(borrowed_x, 0.0), "initial guess returns an independent copy");
    require(bool(borrowed.evaluate(borrowed_x, gradient, objective)), "evaluate the prepared initial coordinates");
    require(maps.space.inverse_calls == 1, "trial evaluation does not encode coordinates");
    auto changed = problem;
    changed.waypoints(1, 0) += 1.0;
    require(bool(borrowed.prepare(changed, SplineTrajectory::NoObjective{})) && maps.space.inverse_calls == 2,
            "a new problem refreshes its initial coordinate snapshot");
    require(std::abs(borrowed.initialGuess()(borrowed.layout().waypoints.front().offset) - 2.0 / 7.0) < 1e-14,
            "repreparation replaces the previous initial coordinates");
    require(std::abs(borrowed_x(borrowed.layout().waypoints.front().offset) - 1.0 / 7.0) < 1e-14,
            "borrowed maps use the supplied object");
    require(bool(assigned.prepare(assigned.problem(), SplineTrajectory::NoObjective{})), "prepare accepts the optimizer's own immutable problem view");
}

void testInputAndAcceptedState()
{
    Optimizer optimizer;
    auto problem = makeProblem();
    SplineTrajectory::OptimizationMask mask;
    mask.durations = {1};
    SplineTrajectory::OptimizerOptions options;
    options.mask = mask;
    require(!optimizer.prepare(problem, options, SplineTrajectory::NoObjective{}), "reject malformed mask");
    require(!optimizer.isPrepared() && !optimizer.polynomial().isValid(), "failed preparation invalidates state");
    require(bool(optimizer.prepare(problem, SplineTrajectory::NoObjective{})), "prepare valid problem after rejection");
    auto x = optimizer.initialGuess();
    Eigen::VectorXd gradient;
    struct Objective { DurationCost parameter; } objective;
    require(bool(optimizer.evaluate(x, gradient, objective)) && gradient.size() == x.size(),
            "owning output is resized on first evaluation");
    gradient.resize(x.size());
    require(bool(optimizer.evaluate(x, gradient, objective)), "evaluate after sizing output");
    const auto accepted = optimizer.copyPolynomial();
    const auto original = x;
    x(0) += 0.4;
    require(bool(optimizer.evaluate(x, gradient, objective)), "evaluate a later trial");
    require(bool(optimizer.update(original)), "restore the solver's accepted vector");
    require(optimizer.polynomial().coefficients().isApprox(accepted.coefficients(), 1e-13),
            "accepted state must not equal the last rejected trial");
    x(0) = std::numeric_limits<double>::quiet_NaN();
    require(!optimizer.update(x) && !optimizer.polynomial().isValid(), "invalid acceptance clears polynomial");

    auto mapped = SplineTrajectory::makeOptimizer<Spline>(Parameterization{{}, ScalingSpatialMap(1.0), {}});
    require(bool(mapped.prepare(problem, SplineTrajectory::NoObjective{})), "prepare identity durations");
    x = mapped.initialGuess();
    x(0) = -1.0;
    require(!mapped.evaluate(x, gradient, objective), "reject nonpositive decoded duration");
    auto check = SplineTrajectory::checkGradients(optimizer, original, objective, -1.0);
    require(!check, "reject negative gradient-check step");
}

struct RecordingIntegral
{
    static constexpr int kDerivativeOrder = 0;
    int calls = 0;
    SplineTrajectory::EvaluationResult operator()(const SplineTrajectory::IntegralPointInfo &,
                      const SplineTrajectory::IntegralState<3> &state,
                      SplineTrajectory::IntegralGradient<3> &gradient)
    {
        ++calls;
        gradient.p += 0.002 * state.p;
        return {0.001 * state.p.squaredNorm(), SplineTrajectory::Status::success()};
    }
};

template <int Order>
struct BlockCost
{
    static constexpr int kDerivativeOrder = Order;
    int calls = 0;
    int fail_at = -1;

    /** @brief Evaluate a time-dependent state penalty or reject a specific sample.
     * @param point Quadrature coordinates in seconds.
     * @param state Physical state through Order.
     * @param[out] gradient Unweighted state and absolute time partials.
     * @return Cost, or a callback failure without a supplied sample index.
     */
    SplineTrajectory::EvaluationResult operator()(const SplineTrajectory::IntegralPointInfo &point,
                                                  const SplineTrajectory::IntegralState<3> &state,
                                                  SplineTrajectory::IntegralGradient<3> &gradient)
    {
        ++calls;
        if (point.step_index == fail_at)
        {
            return {0.0, {SplineTrajectory::ErrorCode::InvalidInput, "test rejection"}};
        }
        gradient.p = state.p;
        gradient.trajectory_time = 0.2 * point.trajectory_time;
        double cost = 0.5 * state.p.squaredNorm() + 0.1 * point.trajectory_time * point.trajectory_time;
        if constexpr (Order >= 2)
        {
            gradient.v = 0.02 * state.v;
            gradient.a = 0.002 * state.a;
            cost += 0.01 * state.v.squaredNorm() + 0.001 * state.a.squaredNorm();
        }
        if constexpr (Order >= 3)
        {
            gradient.j = 0.0002 * state.j;
            cost += 0.0001 * state.j.squaredNorm();
        }
        return {cost, SplineTrajectory::Status::success()};
    }
};

/** @brief Verify ordered callbacks, explicit time, tails and failure recovery across packed nodes. */
template <int Order>
void testIntegralBlocks()
{
    using namespace SplineTrajectory;
    struct Objective
    {
        BlockCost<Order> integral;
    } objective;
    for (int steps : {6, 7, 8, 15, 18})
    {
        Optimizer packed;
        Optimizer scalar;
        OptimizerOptions options;
        options.integration_steps = steps;
        require(bool(packed.prepare(makeProblem(), options, objective)), "prepare integral blocks");
        require(bool(scalar.prepare(makeProblem(), options, NoObjective{})), "prepare scalar reference");
        const auto x = packed.initialGuess();
        Eigen::VectorXd actual(x.size());
        Eigen::VectorXd expected(x.size());
        const auto reference = scalar.evaluate(x, expected, objective);
        objective.integral.calls = 0;
        Eigen::internal::set_is_malloc_allowed(false);
        const auto result = packed.evaluate(x, actual, objective);
        Eigen::internal::set_is_malloc_allowed(true);
        require(result && reference && objective.integral.calls == 2 * (steps + 1), "integral callback count");
        require(actual.isApprox(expected, 1e-11) && std::abs(result.cost - reference.cost) < 1e-11,
                "integral blocks must match the scalar path");

        objective.integral.fail_at = steps / 2;
        const auto rejected = packed.evaluate(x, actual, objective);
        require(!rejected && rejected.status.index == steps / 2 && actual.isZero(), "sample failure index");
        objective.integral.fail_at = -1;
        require(bool(checkGradients(packed, x, objective, 1e-6, 1e-5)), "integral block gradient after retry");
    }
}

/** @brief Check reuse after a partial recording, an earlier time shift and an equal-size mesh change. */
void testSampleCache()
{
    using namespace SplineTrajectory;
    struct Objective
    {
        BlockCost<0> integral;
    } objective;

    Optimizer optimizer;
    OptimizerOptions options;
    options.record_samples = true;
    options.integration_steps = 4;
    auto problem = makeProblem();
    require(bool(optimizer.prepare(problem, options, objective)), "prepare sample cache");
    auto x = optimizer.initialGuess();
    Eigen::VectorXd gradient(x.size());
    require(bool(optimizer.evaluate(x, gradient, objective)), "record original samples");
    const double second_start = optimizer.recordedSamples()[5].point.trajectory_time;

    x(0) += 0.2;
    objective.integral.fail_at = 2;
    require(!optimizer.evaluate(x, gradient, objective) && optimizer.recordedSamples().empty(),
            "hide incomplete sample records");
    NoObjective empty;
    require(bool(optimizer.evaluate(x, gradient, empty)), "record the retry without an integral");
    const auto &records = optimizer.recordedSamples();
    require(records[5].point.trajectory_time != second_start &&
                records[5].point.trajectory_time == optimizer.polynomial().breakpoints()[1],
            "changing the first duration shifts the second segment");
    for (const auto &sample : records)
    {
        double power = 1.0;
        for (int k = 0; k < Spline::kCoefficientCount; ++k)
        {
            require(std::abs(sample.b_p(k) - power) < 1e-12, "stale physical basis after rejection");
            power *= sample.point.segment_time;
        }
    }

    options.integration_steps = 9;
    problem.durations.resize(1);
    problem.waypoints.conservativeResize(2, 3);
    require(bool(optimizer.prepare(problem, options, empty)), "prepare another ten-node mesh");
    x = optimizer.initialGuess();
    require(bool(optimizer.evaluate(x, gradient, empty)), "record on the new mesh");
    const auto &middle = optimizer.recordedSamples()[5];
    require(middle.point.segment_count == 1 && middle.point.step_index == 5 && middle.trap_weight == 1.0 &&
                middle.point.alpha == 5.0 / 9.0 && std::abs(middle.b_p(1) - 1.2 * 5.0 / 9.0) < 1e-12,
            "refresh sample topology and duration keys on reprepare");
}

void testRecordingAndBorrowedObjective()
{
    Optimizer optimizer;
    SplineTrajectory::OptimizerOptions options;
    options.integration_steps = 4;
    options.record_samples = true;
    const auto problem = makeProblem();
    require(bool(optimizer.prepare(problem, options, SplineTrajectory::NoObjective{})), "prepare sample recording");
    auto x = optimizer.initialGuess();
    Eigen::VectorXd gradient(x.size());
    RecordingIntegral integral;
    struct Objective { std::reference_wrapper<RecordingIntegral> integral; } objective{std::ref(integral)};
    require(bool(optimizer.evaluate(x, gradient, objective)), "borrow integral by concrete type");
    require(integral.calls == 10, "borrowed integral visits each quadrature point");
    const auto &samples = optimizer.recordedSamples();
    require(samples.size() == 10 && samples.front().point.isTrajectoryStart() &&
            samples.back().point.isTrajectoryEnd(), "recorded sample topology");
    require(samples.front().point.waypointIndex() == 0 && samples.back().point.waypointIndex() == 2,
            "endpoint indices match input waypoint rows");
    require(samples[4].point.waypointIndex() == 1 && samples[5].point.waypointIndex() == 1,
            "both quadrature endpoints identify their common waypoint row");
    require(samples[1].point.waypointIndex() == -1, "non-waypoint sample has no waypoint index");
    require(samples.front().point.trajectory_time == problem.start_time, "recording uses the source time axis");
    require(samples.front().trap_weight == 0.5 && samples[1].trap_weight == 1.0, "trapezoidal endpoint weights");
    const auto expected = optimizer.copyPolynomial();
    const auto checked = SplineTrajectory::checkGradients(optimizer, x, objective, 1e-6, 1e-4);
    require(bool(checked) && optimizer.polynomial().coefficients().isApprox(expected.coefficients(), 1e-13),
            "gradient diagnostics restore the base candidate");
}

/** @brief Tetrahedral softmax coordinates with a redundant vertex on alternate waypoints.
 * @note Varying decision dimensions exercise the layout needed by polytope maps. */
struct PolytopeSpatialMap
{
    int dimension(int index) const { return 4 + index % 2; }
    static Eigen::Vector3d vertex(Eigen::Index index)
    {
        Eigen::Vector3d value = Eigen::Vector3d::Zero();
        if (index >= 1 && index <= 3) value(index - 1) = 1.0;
        return value;
    }
    SplineTrajectory::StatusOr<Eigen::Vector3d> forward(const Eigen::Ref<const Eigen::VectorXd> &x, int) const
    {
        const double shift = x.maxCoeff();
        double sum = 0.0;
        Eigen::Vector3d point = Eigen::Vector3d::Zero();
        for (Eigen::Index i = 0; i < x.size(); ++i)
        {
            const double weight = std::exp(x(i) - shift);
            sum += weight;
            point += weight * vertex(i);
        }
        return Eigen::Vector3d(point / sum);
    }
    SplineTrajectory::StatusOr<Eigen::VectorXd> inverse(const Eigen::Vector3d &point, int index) const
    {
        Eigen::VectorXd x(dimension(index));
        const double origin_weight = (1.0 - point.sum()) / (x.size() - 3);
        x.setConstant(std::log(origin_weight));
        for (int i = 1; i <= 3; ++i) x(i) = std::log(point(i - 1));
        return Eigen::VectorXd(x);
    }
    SplineTrajectory::Status backward(const Eigen::Ref<const Eigen::VectorXd> &x, const Eigen::Vector3d &gradient,
                      int index, Eigen::Ref<Eigen::VectorXd> output) const
    {
        const auto mapped = forward(x, index);
        if (!mapped) return mapped.status();
        const Eigen::Vector3d &point = mapped.value();
        const double shift = x.maxCoeff();
        double sum = 0.0;
        for (Eigen::Index i = 0; i < x.size(); ++i) sum += std::exp(x(i) - shift);
        for (Eigen::Index i = 0; i < x.size(); ++i)
            output(i) = std::exp(x(i) - shift) / sum * gradient.dot(vertex(i) - point);

        return SplineTrajectory::Status::success();
    }
};

void testVariableDimensionSpatialMap()
{
    struct Maps
    {
        SplineTrajectory::SmoothPositiveTime time;
        PolytopeSpatialMap space;
        SplineTrajectory::NoAuxiliaryMap auxiliary;
    };
    auto optimizer = SplineTrajectory::makeOptimizer<Spline>(Maps{});
    auto problem = makeProblem();
    problem.durations = {1.2, 1.5, 1.1};
    problem.waypoints.resize(4, 3);
    problem.waypoints << 0,0,0, 0.2,0.1,0.1, 0.3,0.2,0.2, 1,0,0;
    SplineTrajectory::OptimizerOptions options;
    options.energy_weight = 0.01;
    options.integration_steps = 8;
    require(bool(optimizer.prepare(problem, options, SplineTrajectory::NoObjective{})), "prepare variable-dimension polytope maps");
    require(optimizer.layout().waypoints[0].dof == 5 && optimizer.layout().waypoints[1].dof == 4,
            "spatial dimensions belong to individual global waypoint indices");
    auto x = optimizer.initialGuess();
    x.tail(9).array() += 0.1;
    x(optimizer.layout().waypoints[0].offset + 1) += 0.2;
    Eigen::VectorXd gradient(x.size());
    struct Objective { RecordingIntegral integral; } objective;
    Eigen::internal::set_is_malloc_allowed(false);
    const auto result = optimizer.evaluate(x, gradient, objective);
    Eigen::internal::set_is_malloc_allowed(true);
    require(bool(result), "polytope pullback writes pre-sized variable-width slices without allocation");
    require(bool(SplineTrajectory::checkGradients(optimizer, x, objective, 1e-6, 1e-5)),
            "variable-dimension spatial and duration pullbacks match finite differences");
}

/** @brief Count actual constructions and adjoints, independently of objective adapters. */
struct CountingSpline : Spline
{
    inline static int builds = 0, adjoints = 0;
    /** @brief Observe the optimizer's ordinary public construction call. */
    template<class... Arguments>
    decltype(auto) update(Arguments &&...arguments)
    {
        ++builds;
        return Spline::update(std::forward<Arguments>(arguments)...);
    }
    /** @brief Observe the optimizer's ordinary public adjoint call. */
    template<class... Arguments>
    decltype(auto) backward(Arguments &&...arguments)
    {
        ++adjoints;
        return Spline::backward(std::forward<Arguments>(arguments)...);
    }
};

struct HullCost
{
    SplineTrajectory::ConvexHullWorkspace<3> workspace;
    Matrix control_gradient;
    explicit HullCost(const Spline::Polynomial &polynomial)
        : workspace(SplineTrajectory::toBezier(polynomial))
    { control_gradient.resize(workspace.controls().rows(), 3); }

    template<class Curve>
    SplineTrajectory::EvaluationResult operator()(const SplineTrajectory::ParameterView<Curve> &state,
                      SplineTrajectory::CoefficientGradientView<Curve> &gradient)
    {
        workspace.update(state.polynomial);
        control_gradient = 0.01 * workspace.controls();
        workspace.backwardAdd(control_gradient, gradient.coefficients, gradient.durations);
        return {0.005 * workspace.controls().squaredNorm(), SplineTrajectory::Status::success()};
    }
};

void testOneConstructionAndAdjoint()
{
    SplineTrajectory::SplineOptimizer<CountingSpline> optimizer;
    require(bool(optimizer.prepare(makeProblem<CountingSpline>(), SplineTrajectory::NoObjective{})), "prepare counted spline");
    struct Objective
    {
        RecordingIntegral integral;
        HullCost coefficient;
    } objective{{}, HullCost(optimizer.polynomial())};
    const auto x = optimizer.initialGuess();
    Eigen::VectorXd gradient(x.size());
    CountingSpline::builds = CountingSpline::adjoints = 0;
    Eigen::internal::set_is_malloc_allowed(false);
    const auto result = optimizer.evaluate(x, gradient, objective);
    Eigen::internal::set_is_malloc_allowed(true);
    require(bool(result) && CountingSpline::builds == 1 && CountingSpline::adjoints == 1,
            "integral and hull gradients share exactly one construction and adjoint");
    const auto checked = SplineTrajectory::checkGradients(optimizer, x, objective, 2e-6, 2e-3);
    require(bool(checked), "hull and integral objective finite differences");
}
} // namespace

int main()
{
    return spline_test::run("test_optimizer", []
    {
        testOwnershipAndMovement();
        testInputAndAcceptedState();
        testRecordingAndBorrowedObjective();
        testIntegralBlocks<0>();
        testIntegralBlocks<2>();
        testIntegralBlocks<3>();
        testSampleCache();
        testVariableDimensionSpatialMap();
        testOneConstructionAndAdjoint();
    });
}
