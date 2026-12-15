#include "SplineTrajectory.hpp"

#include <iostream>
#include <vector>

/** @brief Sample a quintic spline and compute its energy and all physical gradients.
 * @return Zero on success or one when construction fails.
 */
int main()
{
    using Spline = SplineTrajectory::QuinticSplineND<3>;
    Spline::WaypointMatrix points(3, 3);
    points << 0, 0, 0, 1, 0.5, 0, 2, 0, 0;
    const std::vector<double> durations{1.2, 1.5};
    Spline spline;
    // Quintic endpoint velocity and acceleration default to zero.
    if (const auto status = spline.update(durations, points, 2.0); !status)
    {
        std::cerr << status.message << '\n';
        return 1;
    }

    const auto &trajectory = spline.polynomial();
    auto sampler = trajectory.makeSampler<2>();
    for (int i = 0; i <= 10; ++i)
    {
        const double time = trajectory.startTime() + trajectory.duration() * i / 10.0;
        const auto state = sampler.evaluateDerivatives(time);
        std::cout << "t=" << time << " p=" << state[0].transpose() << " v=" << state[1].transpose()
                  << " a=" << state[2].transpose() << '\n';
    }
    Spline::Gradients gradient;
    const double energy = spline.energyAndGradient(gradient);
    std::cout << "energy=" << energy << " duration gradient=" << gradient.durations.transpose() << '\n';
    return 0;
}
