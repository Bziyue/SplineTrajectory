#include "SplineBSpline.hpp"
#include "SplineBandedGN.hpp"

#include <iostream>

/** @brief Minimize jerk, flight time and a soft penalty inside a unit sphere. */
int main()
{
    using namespace SplineTrajectory;
    SplineInput<3> input;
    input.durations = {1.0, 1.5, 1.5, 1.0};
    input.waypoints.resize(5, 3);
    input.waypoints << -3, 0, 0, -1.5, 0.4, 0, 0, 0.8, 0, 1.5, 0.4, 0, 3, 0, 0;
    input.boundary.start.v.x() = 0.25;

    BSplineOptions options;
    options.optimize_time = true;
    options.min_segment_duration = 0.1;
    options.duration_weight = 1.0;
    BSplineBasis<QuinticSpline3D> basis;
    Eigen::VectorXd x;
    if (!basis.prepare(input, options) || !basis.fitFromWaypoints(input.waypoints, 5.0, x))
    {
        return 1;
    }

    const auto obstacle = [](const BSplineSampleInfo &, const BSplineState<3> &state,
                             BSplineSampleOutput<3> &out)
    {
        const double residual = 1.0 - state.row(0).squaredNorm();
        if (residual <= 0.0)
        {
            return Status::success();
        }
        BSplineState<3> jacobian = BSplineState<3>::Zero();
        jacobian.row(0) = -2.0 * state.row(0);
        out.cost = 50.0 * residual * residual;
        out.grad = 100.0 * residual * jacobian;
        return out.addCurvature(100.0, jacobian);
    };
    const auto evaluate = [&](const Eigen::VectorXd &candidate, bool need_model, double &cost,
                              Eigen::VectorXd &gradient, BandedArrowheadMatrix &model)
    {
        if (need_model)
        {
            return basis.evaluateWithModel(candidate, obstacle, cost, gradient, model);
        }
        return basis.evaluate(candidate, obstacle, cost, gradient);
    };

    BandedGNSolver solver;
    BandedGNResult result;
    QuinticSpline3D trajectory;
    if (!solver.solve(x, evaluate, {}, &result) || result.reason == BandedGNStopReason::IterationLimit ||
        !basis.exportSpline(x, trajectory))
    {
        return 1;
    }
    std::cout << "Iterations " << result.iterations << ", duration " << trajectory.duration()
              << " s, cost " << result.cost << '\n';
    return 0;
}
