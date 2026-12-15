#include "SplineTrajectory.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

#ifndef BENCH_DEGREE
#define BENCH_DEGREE 7
#endif
#ifndef BENCH_DIMENSION
#define BENCH_DIMENSION 3
#endif
#if BENCH_DEGREE == 3
using Spline = SplineTrajectory::CubicSplineND<BENCH_DIMENSION>;
#elif BENCH_DEGREE == 5
using Spline = SplineTrajectory::QuinticSplineND<BENCH_DIMENSION>;
#elif BENCH_DEGREE == 7
using Spline = SplineTrajectory::SepticSplineND<BENCH_DIMENSION>;
#else
#error "BENCH_DEGREE must be 3, 5, or 7"
#endif
#ifdef BENCH_OLD
using Matrix = Spline::MatrixType;
#else
using Matrix = Spline::CoefficientMatrix;
#endif

namespace
{
    using Clock = std::chrono::steady_clock;
    volatile double kernel_checksum = 0.0;

    /** @brief Measure steady-state latency without including allocation or setup.
     * @param repeats Number of calls in one timed batch.
     * @param function Operation on the prepared spline.
     * @return Median microseconds per call.
     */
    template <class Function>
    double measure(int repeats, Function function)
    {
        std::array<double, 15> batches;
        for (double &elapsed : batches)
        {
            const auto start = Clock::now();
            for (int i = 0; i < repeats; ++i)
            {
                function();
            }
            elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start).count() / repeats;
        }
        std::sort(batches.begin(), batches.end());
        return batches[batches.size() / 2];
    }

    /** @brief Time cached solves, complete refactorizations and the coefficient adjoint.
     * @param segments Number of polynomial pieces.
     * @param repeats Number of calls per timed batch.
     * @throws std::runtime_error if a generated input cannot be interpolated.
     */
    void measureKernel(int segments, int repeats)
    {
        std::vector<double> durations(segments, 1.2);
        Matrix points(segments + 1, BENCH_DIMENSION);
        for (int row = 0; row <= segments; ++row)
        {
            for (int axis = 0; axis < BENCH_DIMENSION; ++axis)
            {
                points(row, axis) = 0.3 * row + std::sin(row + 0.4 * axis);
            }
        }

        Spline spline;
        const auto update = [&]
        {
            if (const auto status = spline.update(durations, points, 0.0); !status)
            {
                throw std::runtime_error(status.message);
            }
        };
        const auto first = Clock::now();
        update();
        const double first_us = std::chrono::duration<double, std::micro>(Clock::now() - first).count();

        const Matrix seeds = Matrix::Constant(segments * (BENCH_DEGREE + 1), BENCH_DIMENSION, 0.01);
        const Eigen::VectorXd times = Eigen::VectorXd::Constant(segments, 0.02);
        Spline::Gradients gradient;
        const auto backward = [&]
        {
#ifdef BENCH_OLD
            spline.propagateGrad(seeds, times, gradient);
            kernel_checksum += gradient.trajectory_times.sum();
#else
            spline.backward(seeds, times, gradient);
            kernel_checksum += gradient.durations.sum();
#endif
        };
        backward();
        const double cached_us = measure(repeats, update);
        const double backward_us = measure(repeats, backward);
#ifdef BENCH_OLD
        const double energy = spline.getEnergy();
        const double checksum = gradient.trajectory_times.sum() + gradient.inner_points.sum();
#else
        const double energy = spline.energy();
        const double checksum = gradient.durations.sum() + gradient.waypoints.middleRows(1, segments - 1).sum();
#endif
        // A changed first duration invalidates the entire factor prefix on every call.
        const auto retime = [&]
        {
            durations.front() = durations.front() == 1.2 ? 1.1 : 1.2;
            update();
        };
        const double retime_us = measure(repeats, retime);

        std::cout << BENCH_DEGREE << ',' << BENCH_DIMENSION << ',' << segments << ',' << first_us << ','
                  << cached_us << ',' << backward_us << ',' << energy << ',' << checksum << ','
                  << sizeof(Spline) << ',' << retime_us << '\n';
    }
} // namespace

/** @brief Print per-size kernel timings and numerical checksums as CSV.
 * @param argc Number of command-line arguments.
 * @param argv Optional first argument sets the batch size.
 * @return Zero on success.
 */
int main(int argc, char **argv)
{
    const int repeats = argc > 1 ? std::max(1, std::atoi(argv[1])) : 10000;
    std::cout << "degree,dimension,pieces,first_build_us,build_p50_us,backward_p50_us,energy,"
                 "gradient_checksum,object_bytes,retime_p50_us\n"
              << std::setprecision(17);
    for (int segments : {2, 8, 32, 128})
    {
        measureKernel(segments, repeats);
    }
}
