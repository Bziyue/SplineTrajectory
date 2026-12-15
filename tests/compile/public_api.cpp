// Compile as a downstream C++17 consumer. Only documented names belong in this file.
#include "SplineConvexHull.hpp"
#include "SplineOptimizer.hpp"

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
