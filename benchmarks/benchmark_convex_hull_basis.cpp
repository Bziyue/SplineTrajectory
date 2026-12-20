#include <stdexcept>
#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "SplineConvexHull.hpp"

namespace
{
    using Clock = std::chrono::steady_clock;
    using PPoly = SplineTrajectory::PPolyND<3>;
    using Matrix = PPoly::CoefficientMatrix;
    using Hull = SplineTrajectory::ConvexHullWorkspace<3>;

    volatile double benchmark_sink = 0.0;

    struct Measurement
    {
        std::string category;
        int segments = 0;
        int degree = 0;
        int derivative = 0;
        std::string basis;
        int subdivision_depth = 0;
        std::string direction;
        int output_controls = 0;
        double nanoseconds = 0.0;
    };

    template <typename Function>
    double medianNanoseconds(Function &&function)
    {
        for (int i = 0; i < 12; ++i)
        {
            function();
        }

        int iterations = 1;
        constexpr double target_seconds = 0.018;
        while (iterations < (1 << 24))
        {
            const auto begin = Clock::now();
            for (int i = 0; i < iterations; ++i)
            {
                function();
            }
            const double elapsed = std::chrono::duration<double>(Clock::now() - begin).count();
            if (elapsed >= target_seconds)
            {
                break;
            }
            const double multiplier = std::clamp(target_seconds / std::max(elapsed, 1e-9), 2.0, 16.0);
            iterations = std::min(
                1 << 24, std::max(iterations + 1, static_cast<int>(std::ceil(iterations * multiplier))));
        }

        std::vector<double> samples;
        samples.reserve(9);
        for (int sample = 0; sample < 9; ++sample)
        {
            const auto begin = Clock::now();
            for (int i = 0; i < iterations; ++i)
            {
                function();
            }
            const double elapsed = std::chrono::duration<double, std::nano>(Clock::now() - begin).count();
            samples.push_back(elapsed / static_cast<double>(iterations));
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    }

    PPoly makePolynomial(int segments, int degree, std::mt19937 &generator)
    {
        const int coefficients_per_segment = degree + 1;
        std::vector<double> breakpoints(segments + 1, 0.0);
        for (int segment = 0; segment < segments; ++segment)
        {
            const double duration = 0.75 + 0.5 * static_cast<double>((segment * 37) % 101) / 100.0;
            breakpoints[segment + 1] = breakpoints[segment] + duration;
        }

        std::normal_distribution<double> normal(0.0, 0.25);
        Matrix coefficients(segments * coefficients_per_segment, 3);
        for (Eigen::Index row = 0; row < coefficients.rows(); ++row)
        {
            for (Eigen::Index column = 0; column < coefficients.cols(); ++column)
            {
                coefficients(row, column) = normal(generator);
            }
        }
        return PPoly::create(breakpoints, coefficients, coefficients_per_segment);
    }

    Matrix makeGradients(Eigen::Index rows, std::mt19937 &generator)
    {
        std::normal_distribution<double> normal(0.0, 0.2);
        Matrix gradients(rows, 3);
        for (Eigen::Index row = 0; row < gradients.rows(); ++row)
        {
            for (Eigen::Index column = 0; column < gradients.cols(); ++column)
            {
                gradients(row, column) = normal(generator);
            }
        }
        return gradients;
    }

    void addForwardMeasurement(std::vector<Measurement> &measurements, const std::string &category,
                               const PPoly &polynomial, int segments, int degree, int derivative,
                               int subdivision_depth)
    {
        const int controls = segments * (degree - derivative + 1) * (1 << subdivision_depth);
        const double elapsed = medianNanoseconds(
            [&]()
            {
                auto representation = Hull::fromPPoly(polynomial, {derivative, subdivision_depth});
                benchmark_sink += representation.controls()(representation.controls().rows() - 1, 0);
            });
        measurements.push_back({category, segments, degree, derivative, "Bezier", subdivision_depth, "forward",
                                controls, elapsed});
    }

    void addWorkspaceMeasurement(std::vector<Measurement> &measurements, const std::string &category,
                                 const PPoly &polynomial, int segments, int degree, int derivative,
                                 int subdivision_depth, std::mt19937 &generator)
    {
        Hull workspace;
        if (const auto status = workspace.prepare(polynomial, {derivative, subdivision_depth}); !status)
        {
            throw std::runtime_error(status.message);
        }
        workspace.update(polynomial);
        const Matrix gradients = makeGradients(workspace.controls().rows(), generator);
        Matrix coefficient_gradients = Matrix::Zero(segments * (degree + 1), 3);
        Eigen::VectorXd duration_gradients = Eigen::VectorXd::Zero(segments);

        const double update_elapsed = medianNanoseconds(
            [&]()
            {
                workspace.update(polynomial);
                benchmark_sink += workspace.controls()(workspace.controls().rows() - 1, 0);
            });
        measurements.push_back({category, segments, degree, derivative, "Bezier", subdivision_depth, "update",
                                static_cast<int>(workspace.controls().rows()), update_elapsed});

        const double backward_elapsed = medianNanoseconds(
            [&]()
            {
                workspace.backwardAdd(gradients, coefficient_gradients, duration_gradients);
                benchmark_sink += coefficient_gradients(0, 0);
            });
        measurements.push_back({category, segments, degree, derivative, "Bezier", subdivision_depth,
                                "backward_add", static_cast<int>(workspace.controls().rows()),
                                backward_elapsed});
    }

    void addBackwardMeasurement(std::vector<Measurement> &measurements, const std::string &category,
                                const PPoly &polynomial, int segments, int degree, int derivative,
                                int subdivision_depth, std::mt19937 &generator)
    {
        auto representation = Hull::fromPPoly(polynomial, {derivative, subdivision_depth});
        const Matrix gradients = makeGradients(representation.controls().rows(), generator);
        const double elapsed = medianNanoseconds(
            [&]()
            {
                const auto result = representation.backward(gradients);
                benchmark_sink += result.coefficients(0, 0) + result.durations(result.durations.size() - 1);
            });
        measurements.push_back({category, segments, degree, derivative, "Bezier", subdivision_depth, "backward",
                                static_cast<int>(representation.controls().rows()), elapsed});
    }

    /** @brief Compare equivalent joint and independent updates and sparse and dense adjoints.
     * @param[in,out] measurements Destination rows with elapsed nanoseconds per call.
     * @param[in,out] generator Seeded source of the common polynomial and control partials.
     */
    void addKinematicsMeasurements(std::vector<Measurement> &measurements, std::mt19937 &generator)
    {
        constexpr int segments = 32;
        constexpr int degree = 7;
        constexpr int depth = 1;
        const PPoly polynomial = makePolynomial(segments, degree, generator);
        auto position = Hull::fromPPoly(polynomial, {0, depth});
        auto velocity = Hull::fromPPoly(polynomial, {1, depth});
        auto acceleration = Hull::fromPPoly(polynomial, {2, depth});
        SplineTrajectory::BezierKinematicsWorkspace<3> joint;
        if (const auto status = joint.prepare(polynomial, depth); !status)
        {
            throw std::runtime_error(status.message);
        }
        joint.update(polynomial);

        const Matrix dp = makeGradients(position.controls().rows(), generator);
        const Matrix dv = makeGradients(velocity.controls().rows(), generator);
        const Matrix da = makeGradients(acceleration.controls().rows(), generator);
        Matrix coefficients = Matrix::Zero(segments * (degree + 1), 3);
        Eigen::VectorXd durations = Eigen::VectorXd::Zero(segments);
        const int total = static_cast<int>(dp.rows() + dv.rows() + da.rows());
        const auto measure_all = [&](const char *direction, auto operation)
        {
            measurements.push_back({"kinematics", segments, degree, 2, "Bezier", depth, direction, total,
                                    medianNanoseconds(operation)});
        };

        measure_all("independent_update",
                    [&]()
                    {
                        position.update(polynomial);
                        velocity.update(polynomial);
                        acceleration.update(polynomial);
                        benchmark_sink += position.controls()(dp.rows() - 1, 0) +
                                          velocity.controls()(dv.rows() - 1, 0) +
                                          acceleration.controls()(da.rows() - 1, 0);
                    });
        measure_all("joint_update",
                    [&]()
                    {
                        joint.update(polynomial);
                        benchmark_sink += joint.positions()(dp.rows() - 1, 0) +
                                          joint.velocities()(dv.rows() - 1, 0) +
                                          joint.accelerations()(da.rows() - 1, 0);
                    });
        measure_all("independent_backward_add",
                    [&]()
                    {
                        position.backwardAdd(dp, coefficients, durations);
                        velocity.backwardAdd(dv, coefficients, durations);
                        acceleration.backwardAdd(da, coefficients, durations);
                        benchmark_sink += coefficients(0, 0) + durations(segments - 1);
                    });
        measure_all("joint_backward_add",
                    [&]()
                    {
                        joint.backwardAdd(dp, dv, da, coefficients, durations);
                        benchmark_sink += coefficients(0, 0) + durations(segments - 1);
                    });

        // Time just the adjoint. Both paths receive the same position partials on every eighth leaf.
        Matrix masked = Matrix::Zero(dp.rows(), 3);
        Matrix masked_velocity = Matrix::Zero(dv.rows(), 3);
        Matrix masked_acceleration = Matrix::Zero(da.rows(), 3);
        std::vector<int> active;
        for (int piece = 0; piece < position.numPieces(); piece += 8)
        {
            active.push_back(piece);
            const int first = piece * (degree + 1);
            masked.middleRows(first, degree + 1) = dp.middleRows(first, degree + 1);
            masked_velocity.middleRows(piece * degree, degree) = dv.middleRows(piece * degree, degree);
            const int acceleration_first = piece * (degree - 1);
            masked_acceleration.middleRows(acceleration_first, degree - 1) =
                da.middleRows(acceleration_first, degree - 1);
        }
        measure_all("joint_masked_backward_add",
                    [&]()
                    {
                        joint.backwardAdd(masked, masked_velocity, masked_acceleration, coefficients, durations);
                        benchmark_sink += coefficients(0, 0) + durations(0);
                    });
        measure_all("joint_active_backward_add",
                    [&]()
                    {
                        joint.backwardActiveAdd(dp, dv, da, active, coefficients, durations);
                        benchmark_sink += coefficients(0, 0) + durations(0);
                    });
        const double dense_time = medianNanoseconds(
            [&]()
            {
                position.backwardAdd(masked, coefficients, durations);
                benchmark_sink += coefficients(0, 0) + durations(0);
            });
        const double active_time = medianNanoseconds(
            [&]()
            {
                position.backwardActiveAdd(dp, active, coefficients, durations);
                benchmark_sink += coefficients(0, 0) + durations(0);
            });
        const int rows = static_cast<int>(dp.rows());
        measurements.push_back(
            {"sparse", segments, degree, 0, "Bezier", depth, "dense_backward_add", rows, dense_time});
        measurements.push_back(
            {"sparse", segments, degree, 0, "Bezier", depth, "active_backward_add", rows, active_time});
    }

    /** @brief Measure the same squared half-space penalty on dense and certified meshes.
     * @param[in,out] measurements Timings for a fixed-depth quintic mesh.
     * @param polynomial Source curve with reproducible varying durations.
     */
    void addConstraintMeasurements(std::vector<Measurement> &measurements, const PPoly &polynomial)
    {
        constexpr int depth = 4;
        constexpr double bound = 1.0;
        constexpr double margin = 1e-10;
        auto dense = Hull::fromPPoly(polynomial, {0, depth});
        SplineTrajectory::BezierConstraintWorkspace<3> constraints;
        if (!constraints.prepare(polynomial, {0, depth}))
        {
            throw std::runtime_error("Invalid constraint benchmark topology");
        }
        const auto inside = [](int, const Matrix &controls)
        {
            return controls.col(0).maxCoeff() < bound - margin;
        };
        const auto penalty = [bound](const auto &controls)
        {
            return (controls.col(0).array() - bound).max(0.0).square().sum();
        };
        const auto measure = [&](const char *direction, auto operation)
        {
            measurements.push_back({"constraints", polynomial.numSegments(), dense.sourceDegree(), 0,
                                    "Bezier", depth, direction, static_cast<int>(dense.controls().rows()),
                                    medianNanoseconds(operation)});
        };
        measure("dense_cost",
                [&]()
                {
                    dense.update(polynomial);
                    double cost = 0.0;
                    for (int piece = 0; piece < dense.numPieces(); ++piece)
                    {
                        cost += penalty(dense.pieceControls(piece));
                    }
                    benchmark_sink += cost;
                });
        measure("certified_cost",
                [&]()
                {
                    double cost = 0.0;
                    constraints.visitLeaves(polynomial, inside,
                                            [&](int, const Matrix &controls)
                                            {
                                                cost += penalty(controls);
                                            });
                    benchmark_sink += cost;
                });

        // Compare identical coefficient and duration work, including inactive partial detection.
        Matrix partials = Matrix::Zero(dense.controls().rows(), 3);
        Hull::BackwardResult gradients{Matrix::Zero(polynomial.coefficients().rows(), 3),
                                       Eigen::VectorXd::Zero(polynomial.numSegments())};
        const auto hinge = [bound](int, const auto &controls, auto &output)
        {
            output.col(0) = (controls.col(0).array() - bound).max(0.0);
            return 0.5 * output.col(0).squaredNorm();
        };
        std::vector<int> active;
        active.reserve(dense.numPieces());
        measure("dense_active_adjoint",
                [&]()
                {
                    active.clear();
                    dense.update(polynomial);
                    double cost = 0.0;
                    for (int piece = 0; piece < dense.numPieces(); ++piece)
                    {
                        const auto controls = dense.pieceControls(piece);
                        auto rows = partials.middleRows(controls.startRow(), controls.rows());
                        const double local = hinge(piece, controls, rows);
                        cost += local;
                        if (local > 0.0)
                        {
                            active.push_back(piece);
                        }
                    }
                    dense.backwardActiveAdd(partials, active, gradients);
                    benchmark_sink += cost + gradients.durations.sum();
                });
        measure("certified_fused_adjoint",
                [&]()
                {
                    const double cost = constraints.evaluateAdd(polynomial, inside, hinge, gradients);
                    benchmark_sink += cost + gradients.durations.sum();
                });
    }

    void writeCsv(const std::string &path, const std::vector<Measurement> &measurements)
    {
        std::ofstream stream(path);
        stream << std::setprecision(17);
        stream << "category,segments,degree,derivative,basis,subdivision_depth,"
                  "direction,output_controls,nanoseconds,nanoseconds_per_segment\n";
        for (const auto &measurement : measurements)
        {
            stream << measurement.category << ',' << measurement.segments << ',' << measurement.degree << ','
                   << measurement.derivative << ',' << measurement.basis << ',' << measurement.subdivision_depth
                   << ',' << measurement.direction << ',' << measurement.output_controls << ','
                   << measurement.nanoseconds << ',' << measurement.nanoseconds / measurement.segments << '\n';
        }
    }

    Measurement findMeasurement(const std::vector<Measurement> &measurements, const std::string &category,
                                int segments, int degree, int derivative, const std::string &basis, int depth,
                                const std::string &direction)
    {
        const auto iterator =
            std::find_if(measurements.begin(), measurements.end(),
                         [&](const Measurement &measurement)
                         {
                             return measurement.category == category && measurement.segments == segments &&
                                    measurement.degree == degree && measurement.derivative == derivative &&
                                    measurement.basis == basis && measurement.subdivision_depth == depth &&
                                    measurement.direction == direction;
                         });
        if (iterator == measurements.end())
        {
            throw std::runtime_error("Missing benchmark measurement.");
        }
        return *iterator;
    }

    double microseconds(const Measurement &measurement)
    {
        return measurement.nanoseconds * 1e-3;
    }
} // namespace

int main(int argc, char **argv)
{
    std::mt19937 generator(20260719);
    std::vector<Measurement> measurements;
    const std::vector<int> segment_counts{1, 4, 16, 64, 256, 512, 1024};

    for (int segments : segment_counts)
    {
        const PPoly polynomial = makePolynomial(segments, 5, generator);

        for (int derivative : {1, 2})
        {
            const double elapsed = medianNanoseconds(
                [&]()
                {
                    const auto result = polynomial.derivative(derivative).value();
                    benchmark_sink += result.coefficients()(result.coefficients().rows() - 1, 0);
                });
            measurements.push_back({"segments", segments, 5, derivative, "Power", 0, "derivative",
                                    segments * (6 - derivative), elapsed});
        }

        for (int derivative : {0, 1, 2})
        {
            addForwardMeasurement(measurements, "segments", polynomial, segments, 5, derivative, 0);
            addWorkspaceMeasurement(measurements, "segments", polynomial, segments, 5, derivative, 0,
                                    generator);
        }
        addBackwardMeasurement(measurements, "segments", polynomial, segments, 5, 0, 0, generator);
    }

    constexpr int subdivision_segments = 64;
    const PPoly subdivision_polynomial = makePolynomial(subdivision_segments, 5, generator);
    for (int depth = 0; depth <= 4; ++depth)
    {
        addForwardMeasurement(measurements, "subdivision", subdivision_polynomial, subdivision_segments, 5, 0,
                              depth);
        addBackwardMeasurement(measurements, "subdivision", subdivision_polynomial, subdivision_segments, 5, 0,
                               depth, generator);
        addWorkspaceMeasurement(measurements, "subdivision", subdivision_polynomial, subdivision_segments, 5, 0,
                                depth, generator);
    }

    constexpr int degree_segments = 64;
    for (int degree : {3, 5, 7})
    {
        const PPoly polynomial = makePolynomial(degree_segments, degree, generator);
        addForwardMeasurement(measurements, "degree", polynomial, degree_segments, degree, 0, 0);
        addBackwardMeasurement(measurements, "degree", polynomial, degree_segments, degree, 0, 0, generator);
        addWorkspaceMeasurement(measurements, "degree", polynomial, degree_segments, degree, 0, 0, generator);
    }

    addKinematicsMeasurements(measurements, generator);
    addConstraintMeasurements(measurements, subdivision_polynomial);
    const std::string csv_path = argc > 1 ? argv[1] : "convex_hull_benchmark.csv";
    writeCsv(csv_path, measurements);

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "\nQuintic PPolyND<3>, median wall time [us]\n";
    std::cout << "| segments | PPoly d1 | PPoly d2 | Bz p | Bz v | Bz a |"
                 " Bz back |\n";
    std::cout << "|---:|---:|---:|---:|---:|---:|---:|\n";
    for (int segments : segment_counts)
    {
        auto value = [&](int derivative, const std::string &basis, const std::string &direction)
        {
            return microseconds(
                findMeasurement(measurements, "segments", segments, 5, derivative, basis, 0, direction));
        };
        std::cout << "| " << segments << " | " << value(1, "Power", "derivative") << " | "
                  << value(2, "Power", "derivative") << " | " << value(0, "Bezier", "forward") << " | "
                  << value(1, "Bezier", "forward") << " | " << value(2, "Bezier", "forward") << " | "
                  << value(0, "Bezier", "backward") << " |\n";
    }

    const std::string basis = "Bezier";
    std::cout << "\nSubdivision, 64 quintic segments\n";
    std::cout << "| basis | depth | pieces | controls | one-shot [us] |"
                 " update [us] | backwardAdd [us] |\n";
    std::cout << "|:---|---:|---:|---:|---:|---:|---:|\n";
    for (int depth = 0; depth <= 4; ++depth)
    {
        const auto forward =
            findMeasurement(measurements, "subdivision", subdivision_segments, 5, 0, basis, depth, "forward");
        const auto update =
            findMeasurement(measurements, "subdivision", subdivision_segments, 5, 0, basis, depth, "update");
        const auto backward = findMeasurement(measurements, "subdivision", subdivision_segments, 5, 0, basis,
                                              depth, "backward_add");
        std::cout << "| " << basis << " | " << depth << " | " << subdivision_segments * (1 << depth) << " | "
                  << forward.output_controls << " | " << microseconds(forward) << " | " << microseconds(update)
                  << " | " << microseconds(backward) << " |\n";
    }

    std::cout << "\nDegree scaling, 64 segments\n";
    std::cout << "| degree | basis | one-shot [us] | update [us] |"
                 " backwardAdd [us] |\n";
    std::cout << "|---:|:---|---:|---:|---:|\n";
    for (int degree : {3, 5, 7})
    {
        const auto forward =
            findMeasurement(measurements, "degree", degree_segments, degree, 0, basis, 0, "forward");
        const auto backward =
            findMeasurement(measurements, "degree", degree_segments, degree, 0, basis, 0, "backward_add");
        const auto update =
            findMeasurement(measurements, "degree", degree_segments, degree, 0, basis, 0, "update");
        std::cout << "| " << degree << " | " << basis << " | " << microseconds(forward) << " | "
                  << microseconds(update) << " | " << microseconds(backward) << " |\n";
    }
    std::cout << "\nCSV: " << csv_path << '\n';
    std::cout << "sink: " << benchmark_sink << '\n';
    return 0;
}
