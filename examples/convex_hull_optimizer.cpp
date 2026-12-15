#include <stdexcept>
#include <array>
#include "SplineConvexHull.hpp"
#include "support/Penalties.hpp"

namespace example = spline_examples;
/** @brief Penalize Bezier position, velocity and acceleration controls in convex sets.
 * @note Prepare cost resources before solving. A soft penalty does not enforce exact feasibility. */
struct HullCost
{
    using Matrix = example::Spline::CoefficientMatrix;
    static constexpr int kDepth = 1;
    static constexpr int kLeaves = 1 << kDepth;
    static constexpr double kSpeedLimit = 2.5;
    static constexpr double kAccelerationLimit = 4.0;
    static constexpr double kMargin = 1e-10;
    std::array<SplineTrajectory::BezierConstraintWorkspace<2>, 3> constraints;
    std::array<example::Box, 3> boxes = example::corridor();

    /** @brief Prepare the shared mesh for each physical derivative before minimization.
     * @param polynomial Initial curve defining the fixed topology.
     * @throws std::runtime_error if a constraint workspace rejects the topology.
     */
    void prepare(const example::Spline::Polynomial &polynomial)
    {
        for (int order = 0; order < static_cast<int>(constraints.size()); ++order)
        {
            const auto status = constraints[order].prepare(polynomial, {order, kDepth});
            if (!status)
            {
                throw std::runtime_error(status.message);
            }
        }
    }

    /** @brief Certify a convex zero-penalty region with room for rounding near a boundary.
     * @param order Physical derivative order, from position to acceleration.
     * @param segment Source corridor index.
     * @param controls Parent controls in physical coordinates.
     * @return True only when all children inherit feasibility.
     */
    bool inside(int order, int segment, const Matrix &controls) const
    {
        if (order == 0)
        {
            const auto &box = boxes[segment];
            const example::Vector lower = controls.colwise().minCoeff().transpose();
            const example::Vector upper = controls.colwise().maxCoeff().transpose();
            return (lower.array() > box.lower.array() + kMargin).all() &&
                   (upper.array() < box.upper.array() - kMargin).all();
        }

        const double radius = (order == 1 ? kSpeedLimit : kAccelerationLimit) - kMargin;
        return controls.rowwise().squaredNorm().maxCoeff() < radius * radius;
    }

    /** @brief Evaluate the original fixed-depth penalties on one unresolved leaf.
     * @param order Physical derivative order.
     * @param piece Global leaf index.
     * @param controls Current physical controls.
     * @param[out] partials Zeroed gradient rows for this leaf.
     * @return Sum of control penalties.
     */
    double leafPenalty(int order, int piece, const Matrix &controls, Matrix &partials) const
    {
        constexpr double corridor_weight = 5000.0;
        constexpr double dynamics_weight = 100.0;
        const double limit = order == 1 ? kSpeedLimit : kAccelerationLimit;
        double cost = 0.0;
        for (Eigen::Index row = 0; row < controls.rows(); ++row)
        {
            const example::Vector value = controls.row(row).transpose();
            example::Vector partial = example::Vector::Zero();
            if (order == 0)
            {
                cost += boxes[piece / kLeaves].penalty(value, corridor_weight, partial);
            }
            else
            {
                cost += example::normPenalty(value, limit, dynamics_weight, partial);
            }
            partials.row(row) = partial.transpose();
        }
        return cost;
    }

    /** @brief Accumulate geometric constraints into the optimizer's common spline adjoint.
     * @param state Candidate with the prepared mesh.
     * @param[in,out] gradient Additive coefficient and independent duration partials.
     * @return Combined corridor, speed and acceleration penalty.
     */
    double operator()(const SplineTrajectory::ParameterView<example::Spline> &state,
                      SplineTrajectory::CoefficientGradientView<example::Spline> &gradient)
    {
        double cost = 0.0;
        for (int order = 0; order < static_cast<int>(constraints.size()); ++order)
        {
            const auto feasible = [&](int segment, const Matrix &controls)
            {
                return inside(order, segment, controls);
            };
            const auto penalty = [&](int piece, const Matrix &controls, Matrix &partials)
            {
                return leafPenalty(order, piece, controls, partials);
            };
            cost += constraints[order].evaluateAdd(state.polynomial, feasible, penalty, gradient);
        }
        return cost;
    }
};
struct Objective
{
    HullCost coefficient;
};

int main(int argc, char **argv) try
{
    auto problem = example::makeProblem();
    problem.waypoints(1, 1) = 0.85;
    example::Optimizer optimizer;
    Objective objective;
    const auto prepared = optimizer.prepare(problem, example::options(), objective);
    if (!prepared)
    {
        throw std::runtime_error(prepared.message);
    }
    objective.coefficient.prepare(optimizer.polynomial());

    example::minimize(optimizer, objective, example::checkRequested(argc, argv));

    // Inspect all controls of the accepted polynomial, including pruned branches.
    double corridor_violation = 0.0;
    for (int derivative = 0; derivative < 3; ++derivative)
    {
        const auto hull = SplineTrajectory::toBezier(optimizer.polynomial(), derivative, HullCost::kDepth);
        if (derivative != 0)
        {
            std::cout << "control bound on " << (derivative == 1 ? "speed: " : "acceleration: ")
                      << hull.controls().rowwise().norm().maxCoeff() << '\n';
            continue;
        }
        for (int piece = 0; piece < hull.numPieces(); ++piece)
        {
            const auto p = hull.piece(piece);
            const auto controls = p.controls();
            const auto &box = objective.coefficient.boxes[p.info().source_segment];
            for (Eigen::Index local = 0; local < controls.rows(); ++local)
            {
                example::Vector scratch = example::Vector::Zero();
                const example::Vector point = controls.row(local).transpose();
                corridor_violation = std::max(corridor_violation, std::sqrt(box.penalty(point, 1.0, scratch)));
            }
        }
    }
    std::cout << "control corridor violation: " << corridor_violation << '\n';
    return 0;
}
catch (const std::exception &error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
