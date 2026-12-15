#pragma once

#include "SplineOptimizer.hpp"
#include <gcopter/lbfgs.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace spline_examples
{
    using Spline = SplineTrajectory::QuinticSplineND<2>;
    using Optimizer = SplineTrajectory::SplineOptimizer<Spline>;
    using Vector = Eigen::Vector2d;

    /** @brief Build the shared three-segment example with clamped endpoints.
     * @return Owned physical input in meters and seconds.
     */
    inline Optimizer::Problem makeProblem()
    {
        Optimizer::Problem problem;
        problem.durations = {1.5, 1.5, 1.5};
        problem.waypoints.resize(4, 2);
        problem.waypoints << 0.0, 0.0, 2.0, 0.2, 4.0, 0.9, 6.0, 1.0;
        return problem;
    }

    /** @brief Select the common smoothness, time and integration settings.
     * @return Options with free durations and interior waypoints.
     */
    inline SplineTrajectory::OptimizerOptions options()
    {
        SplineTrajectory::OptimizerOptions result;
        result.energy_weight = 0.02;
        result.duration_weight = 0.5;
        result.integration_steps = 32;
        return result;
    }

    /** @brief Parse the optional gradient check used by solver examples.
     * @param argc Number of command-line arguments.
     * @param argv Argument vector supplied to main.
     * @return True when the initial decision gradient should be checked.
     * @throws std::invalid_argument for an unsupported option.
     */
    inline bool checkRequested(int argc, char **argv)
    {
        if (argc == 1)
        {
            return false;
        }
        if (argc == 2 && std::string(argv[1]) == "--check-gradients")
        {
            return true;
        }
        throw std::invalid_argument("Usage: example [--check-gradients]");
    }

    /** @brief Set the common L-BFGS history, stopping criteria and iteration limits.
     * @return Solver configuration used by all optimization examples.
     */
    inline lbfgs::lbfgs_parameter_t solverOptions()
    {
        lbfgs::lbfgs_parameter_t parameters;
        parameters.mem_size = 64;
        parameters.past = 5;
        parameters.delta = 1e-9;
        parameters.g_epsilon = 1e-6;
        parameters.max_iterations = 1000;
        parameters.max_linesearch = 128;
        return parameters;
    }

    /** @brief Minimize a prepared objective with GCOPTER L-BFGS and publish its accepted trajectory.
     * @param[in,out] optimizer Prepared, exclusively owned optimizer.
     * @param[in,out] objective Cost callbacks, borrowed only for this synchronous solve.
     * @param check_gradient Check the initial decision gradient before solving when true.
     * @return Accepted objective value.
     * @throws std::runtime_error if evaluation, gradient verification or minimization fails.
     */
    template <class Engine, class Objective>
    double minimize(Engine &optimizer, Objective &objective, bool check_gradient = false)
    {
        auto x = optimizer.initialGuess();
        if (check_gradient)
        {
            const auto checked = SplineTrajectory::checkGradients(optimizer, x, objective, 2e-6, 2e-4);
            if (!checked)
            {
                std::cerr << "gradient error: " << checked.error_norm
                          << ", relative: " << checked.relative_error << '\n';
                throw std::runtime_error(std::string("Objective gradient check failed: ") +
                                         checked.status.message);
            }
        }

        // The solver sees a scalar callback. A rejected trial returns infinity and a cleared gradient.
        struct CallbackData
        {
            Engine &optimizer;
            Objective &objective;
        };
        CallbackData data{optimizer, objective};
        const auto callback = [](void *instance, const Eigen::VectorXd &variables, Eigen::VectorXd &gradient)
        {
            auto &context = *static_cast<CallbackData *>(instance);
            return context.optimizer.evaluate(variables, gradient, context.objective).cost;
        };

        Eigen::VectorXd gradient(x.size());
        const auto initial = optimizer.evaluate(x, gradient, objective);
        if (!initial)
        {
            throw std::runtime_error(initial.status.message);
        }
        auto parameters = solverOptions();
        double cost = initial.cost;
        const int code = lbfgs::lbfgs_optimize(x, cost, callback, nullptr, nullptr, &data, parameters);
        if (code < 0)
        {
            throw std::runtime_error(lbfgs::lbfgs_strerror(code));
        }

        // A line search can finish on a rejected trial. Reevaluate the vector returned by L-BFGS.
        const auto accepted = optimizer.evaluate(x, gradient, objective);
        if (!accepted)
        {
            throw std::runtime_error(accepted.status.message);
        }
        constexpr double kCostTolerance = 1e-8;
        const double tolerance = kCostTolerance * std::max(1.0, std::abs(initial.cost));
        if (accepted.cost > initial.cost + tolerance)
        {
            throw std::runtime_error("The final cost exceeds the initial cost");
        }

        std::cout << std::setprecision(6) << "cost: " << initial.cost << " -> " << accepted.cost
                  << ", duration: " << optimizer.polynomial().duration()
                  << ", solver: " << lbfgs::lbfgs_strerror(code) << '\n';
        return accepted.cost;
    }

    /** @brief Estimate peak speed and acceleration on a uniform grid.
     * @param polynomial Accepted trajectory borrowed for this traversal.
     * @note Peaks between samples may be higher.
     */
    template <class Polynomial>
    void printDynamics(const Polynomial &polynomial)
    {
        auto sampler = polynomial.template makeSampler<2>();
        double speed = 0.0;
        double acceleration = 0.0;
        constexpr int kIntervals = 1000;
        for (int i = 0; i <= kIntervals; ++i)
        {
            const auto state =
                sampler.evaluateDerivatives(polynomial.startTime() + polynomial.duration() * i / kIntervals);
            speed = std::max(speed, state[1].norm());
            acceleration = std::max(acceleration, state[2].norm());
        }
        std::cout << "sampled peak speed: " << speed << ", acceleration: " << acceleration << '\n';
    }
} // namespace spline_examples
