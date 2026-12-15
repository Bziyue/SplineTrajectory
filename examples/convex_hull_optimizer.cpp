#include <stdexcept>
#include <vector>
#include "SplineConvexHull.hpp"
#include "support/Penalties.hpp"

namespace example = spline_examples;
/** @brief Penalize Bezier position, velocity and acceleration controls in convex sets.
 * @note Prepare cost resources before solving. A soft penalty does not enforce exact feasibility. */
struct HullCost
{
    using Matrix = example::Spline::CoefficientMatrix;
    std::array<SplineTrajectory::ConvexHullWorkspace<2>, 3> hulls;
    std::array<Matrix, 3> control_gradients;
    std::vector<int> active_pieces;
    std::array<example::Box, 3> boxes = example::corridor();

    void prepare(const example::Spline::Polynomial &polynomial)
    {
        for (int derivative = 0; derivative < 3; ++derivative)
        {
            auto &hull = hulls[derivative];
            hull.prepare(polynomial, {derivative, 1});
            active_pieces.reserve(hull.numPieces());
            control_gradients[derivative].resize(hull.numPieces() * hull.controlsPerPiece(), 2);
        }
    }

    double operator()(const SplineTrajectory::ParameterView<example::Spline> &state,
                      SplineTrajectory::CoefficientGradientView<example::Spline> &gradient)
    {
        double cost = 0.0;
        for (int derivative = 0; derivative < 3; ++derivative)
        {
            auto &hull = hulls[derivative];
            auto &partials = control_gradients[derivative];
            hull.update(state.polynomial);
            active_pieces.clear();
            for (int piece = 0; piece < hull.numPieces(); ++piece)
            {
                const auto p = hull.piece(piece);
                const auto controls = p.controls();
                auto piece_partials = partials.middleRows(controls.startRow(), controls.rows());
                const auto &box = boxes[p.info().source_segment];
                bool active = false;
                for (Eigen::Index local = 0; local < controls.rows(); ++local)
                {
                    const example::Vector value = controls.row(local).transpose();
                    example::Vector partial = example::Vector::Zero();
                    cost += derivative == 0 ? box.penalty(value, 5000.0, partial)
                        : example::normPenalty(value, derivative == 1 ? 2.5 : 4.0, 100.0, partial);
                    active = active || !partial.isZero(0.0);
                    piece_partials.row(local) = partial.transpose();
                }
                if (active)
                {
                    active_pieces.push_back(piece);
                }
            }
            // Include explicit duration partials from conversion, in addition to coefficient partials.
            hull.backwardActiveAdd(partials, active_pieces, gradient);
        }
        return cost;
    }
};
struct Objective { HullCost coefficient; };

int main(int argc, char **argv) try
{
    auto problem = example::makeProblem();
    problem.waypoints(1, 1) = 0.85;
    example::Optimizer optimizer;
    Objective objective;
    const auto prepared = optimizer.prepare(problem, example::options(), objective);
    if (!prepared) throw std::runtime_error(prepared.message);
    objective.coefficient.prepare(optimizer.polynomial());

    example::minimize(optimizer, objective, example::checkRequested(argc, argv));
    // Inspect controls of the accepted polynomial, rather than the last line-search trial.
    double corridor_violation = 0.0;
    for (int derivative = 0; derivative < 3; ++derivative)
    {
        auto &hull = objective.coefficient.hulls[derivative];
        hull.update(optimizer.polynomial());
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
