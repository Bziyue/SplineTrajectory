// Compile as a downstream C++17 consumer. Only documented names belong in this file.
#include "SplineConvexHull.hpp"
#include "SplineOptimizer.hpp"
#include "SplineBSpline.hpp"
#include "SplineBandedGN.hpp"

#include <type_traits>
#include <utility>

namespace api = SplineTrajectory;
using Input = api::SplineInput<3>;
using Boundary = api::BoundaryConditions<3>;
using Spline = api::SepticSplineND<3>;
using Optimizer = api::SplineOptimizer<Spline>;
using Matrix = Spline::CoefficientMatrix;
using Variables = Eigen::VectorXd;

static_assert(std::is_same_v<api::CubicSpline, api::SplineND<3, 3>>);
static_assert(std::is_same_v<api::QuinticSpline, api::SplineND<3, 5>>);
static_assert(std::is_same_v<api::SepticSpline, Spline>);
static_assert(std::is_same_v<Optimizer::Problem, Input>);
static_assert(std::is_same_v<decltype(Input::boundary), Boundary>);
static_assert(std::is_same_v<decltype(Boundary::start), api::EndpointDerivatives<3>>);
static_assert(std::is_same_v<decltype(Boundary::end), api::EndpointDerivatives<3>>);
static_assert(std::is_same_v<decltype(api::OptimizerOptions::mask), api::OptimizationMask>);
static_assert(std::is_same_v<decltype(api::ParameterGradientView<Spline>::waypoints), Matrix &>);
static_assert(std::is_same_v<decltype(api::CoefficientGradientView<Spline>::coefficients), Eigen::Ref<Matrix>>);
static_assert(
    std::is_same_v<decltype(api::SampleGradientView<Spline>::trajectory_times), Eigen::Ref<Variables>>);
static_assert(!std::is_copy_constructible_v<Optimizer> && std::is_move_constructible_v<Optimizer>);

/** @brief Check common update, ownership and derivative contracts for each independent kernel.
 * @tparam Curve Public spline specialization with three spatial dimensions.
 * @return True when the consumer expressions and return types compile.
 */
template <class Curve>
constexpr bool splineContract()
{
    using Polynomial = typename Curve::Polynomial;
    using Gradients = typename Curve::Gradients;
    using std::declval;
    static_assert(Curve::kCoefficientCount == Curve::kDegree + 1);
    static_assert(std::is_same_v<decltype(declval<Curve &>().update(declval<const Input &>())), api::Status>);
    static_assert(std::is_same_v<decltype(declval<const Curve &>().polynomial()), const Polynomial &>);
    static_assert(std::is_same_v<decltype(declval<const Curve &>().copyPolynomial()), Polynomial>);
    static_assert(std::is_same_v<decltype(declval<const Curve &>().energyGradient()), Gradients>);
    using Pullback =
        decltype(declval<Curve &>().backward(declval<const Matrix &>(), declval<const Variables &>()));
    static_assert(std::is_same_v<Pullback, Gradients>);
    return true;
}

static_assert(splineContract<api::CubicSpline>());
static_assert(splineContract<api::QuinticSpline>());
static_assert(splineContract<api::SepticSpline>());

// Exercise overload resolution with the default executor and the writable coefficient view.
using std::declval;
using Prepared = decltype(declval<Optimizer &>().prepare(
    declval<const Input &>(), declval<const api::OptimizerOptions &>(), declval<const api::NoObjective &>()));
using Evaluated = decltype(declval<Optimizer &>().evaluate(declval<const Variables &>(), declval<Variables &>(),
                                                           declval<api::NoObjective &>()));
using Hull = api::ConvexHullWorkspace<3>;
using Controls = decltype(declval<const Hull &>().controls());
using Active =
    decltype(declval<Hull &>().backwardActiveAdd(declval<const Matrix &>(), declval<const std::vector<int> &>(),
                                                 declval<api::CoefficientGradientView<Spline> &>()));
using Joint = api::BezierKinematicsWorkspace<3>;
using Constraints = api::BezierConstraintWorkspace<3>;
using PreparedMesh = decltype(declval<Constraints &>().prepare(declval<const Spline::Polynomial &>(),
                                                               declval<api::HullOptions>()));

static_assert(std::is_same_v<Prepared, api::Status>);
static_assert(std::is_same_v<Evaluated, api::EvaluationResult>);
static_assert(std::is_same_v<Controls, const Matrix &>);
static_assert(std::is_same_v<decltype(declval<const Joint &>().velocities()), Controls>);
static_assert(std::is_void_v<Active>);
static_assert(std::is_same_v<PreparedMesh, api::Status>);

using Basis = api::BSplineBasis<Spline>;
using Span = api::QuinticBezierSpan<3>;
static_assert(std::is_same_v<decltype(declval<const Basis &>().exportControls(
                                 declval<const Eigen::VectorXd &>(), declval<Basis::Matrix &>())), api::Status>);
static_assert(std::is_same_v<decltype(Span::extract(declval<const Span::Controls &>(),
                                                   declval<const Span::Durations &>(),
                                                   declval<Span::Controls &>(), nullptr)), api::Status>);
using Model = api::BandedArrowheadMatrix;
using Solver = api::BandedGNSolver;
using Report = api::BandedGNResult;
using Sample = std::nullptr_t;
using Stage = decltype(api::makeCapturedBandedObjective(declval<Basis &>(), declval<Sample &>(),
                                                        declval<api::AdaptiveDiagonalDamping>()));
static_assert(std::is_same_v<decltype(Spline::canonicalBoundary(declval<const Boundary &>())), Boundary>);
static_assert(std::is_same_v<decltype(declval<const Spline &>().copyInput()), Input>);
static_assert(std::is_same_v<decltype(api::insertKnots(declval<const Spline &>(), {})),
                             api::StatusOr<api::RefinedSplineInput<3>>>);
static_assert(
    std::is_same_v<decltype(Hull::storageRequirements(1, 8)), api::StatusOr<api::HullStorageRequirements>>);
static_assert(std::is_same_v<decltype(declval<Hull &>().prepare(1, 8)), api::Status>);
static_assert(
    std::is_same_v<decltype(declval<Joint &>().prepare(declval<const Spline::Polynomial &>())), api::Status>);
static_assert(std::is_same_v<decltype(declval<Hull &>().updateChecked(declval<const Spline::Polynomial &>())),
                             api::Status>);
static_assert(std::is_same_v<decltype(declval<Optimizer &>().exportSpline(declval<const Variables &>(),
                                                                          declval<Spline &>())),
                             api::Status>);
static_assert(std::is_same_v<decltype(api::BSplineOptions::capture), api::CurvatureCaptureOptions>);
static_assert(std::is_same_v<decltype(Basis::storageRequirements(3, {})),
                             api::StatusOr<api::BSplineStorageRequirements>>);
static_assert(std::is_same_v<decltype(declval<Basis &>().evaluate(
                                 declval<const Variables &>(), declval<Variables &>(), declval<Sample &>())),
                             api::EvaluationResult>);
static_assert(
    std::is_same_v<decltype(declval<Basis &>().energy(declval<const Variables &>())), api::StatusOr<double>>);
static_assert(std::is_same_v<decltype(declval<const Basis &>().setTotalDuration(declval<Variables &>(), 1.0)),
                             api::Status>);
static_assert(std::is_same_v<decltype(declval<const Basis &>().addDurationMetric(declval<const Variables &>(),
                                                                                 1.0, declval<Model &>())),
                             api::Status>);
static_assert(
    std::is_same_v<decltype(declval<Basis &>().assembleCapturedModel(declval<Model &>())), api::Status>);
static_assert(std::is_same_v<decltype(declval<Solver &>().solveStaged(
                                 declval<Variables &>(), declval<Stage &>(), {}, declval<Report &>())),
                             api::Status>);
static_assert(std::is_same_v<decltype(Report::initial_cost), std::optional<double>>);
static_assert(std::is_same_v<decltype(declval<const Report &>().converged()), bool>);
static_assert(std::is_same_v<decltype(api::AcceptedStepInfo::full_step_norm), double>);

static_assert(
    std::is_same_v<decltype(declval<Constraints &>().updateChecked(declval<const Spline::Polynomial &>())),
                   api::Status>);
static_assert(
    std::is_same_v<decltype(declval<Joint &>().updateChecked(declval<const Spline::Polynomial &>())),
                   api::Status>);
static_assert(std::is_same_v<decltype(api::derivativeNormBound(declval<const Spline::Polynomial &>(), 0,
                                                               api::Deriv::Vel)),
                             api::StatusOr<double>>);
static_assert(
    std::is_same_v<decltype(declval<const Optimizer &>().scaleInitialDurations(1.0, declval<Variables &>())),
                   api::Status>);
static_assert(std::is_same_v<decltype(declval<const Optimizer &>().encodeDurations(
                                 declval<const std::vector<double> &>(), declval<Variables &>())),
                             api::Status>);
static_assert(std::is_same_v<decltype(declval<const Optimizer &>().exportCurrentSpline(declval<Spline &>())),
                             api::Status>);
static_assert(std::is_same_v<decltype(declval<const Basis &>().scaleDuration(declval<Variables &>(), 1.0)),
                             api::Status>);
static_assert(std::is_same_v<decltype(declval<const Basis &>().setTimeScale(declval<Variables &>(), 1.0)),
                             api::Status>);
static_assert(std::is_same_v<decltype(declval<const Basis &>().minimumTimeScale()), double>);
static_assert(std::is_same_v<decltype(declval<const Basis &>().optimizesTime()), bool>);
using Visitor = api::Status (*)(const api::BSplineSampleInfo &, const Basis::State &);
static_assert(std::is_same_v<decltype(declval<Basis &>().visitQuadrature(declval<const Variables &>(),
                                                                         declval<Visitor>())),
                             api::Status>);
static_assert(std::is_same_v<decltype(declval<Stage &>().linearizeAccepted(
                                 declval<const Variables &>(), declval<const api::AcceptedStepInfo &>(),
                                 declval<Model &>())),
                             api::Status>);
