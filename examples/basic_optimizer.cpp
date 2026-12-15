#include "support/OptimizationExample.hpp"

namespace example = spline_examples;

/** @brief Solve a minimum-jerk problem and sample an independent trajectory snapshot.
 * @param argc Number of command-line arguments.
 * @param argv Optional --check-gradients flag.
 * @return Zero on success or one for an invalid problem or solver failure.
 */
int main(int argc, char **argv)
try
{
    example::Optimizer optimizer;
    SplineTrajectory::NoObjective objective;
    const auto prepared = optimizer.prepare(example::makeProblem(), example::options(), objective);
    if (!prepared)
    {
        throw std::runtime_error(prepared.message);
    }

    // Options enable minimum-jerk energy and a linear cost on total duration.
    example::minimize(optimizer, objective, example::checkRequested(argc, argv));

    // The saved curve remains usable after the next prepare() or evaluate() call.
    const auto trajectory = optimizer.copyPolynomial();
    const auto midpoint = trajectory.evaluate(trajectory.startTime() + trajectory.duration() / 2.0);
    std::cout << "midpoint: " << midpoint.transpose() << '\n';
    return 0;
}
catch (const std::exception &error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
