#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include "TestSupport.hpp"
#include "AllocationCounter.hpp"
#include "SplineConvexHull.hpp"

namespace
{
using PPoly = SplineTrajectory::PPolyND<3>;
using Hull = SplineTrajectory::ConvexHullWorkspace<3>;
using Matrix = PPoly::CoefficientMatrix;

using spline_test::require;

double relativeError(double actual, double expected)
{
    return std::abs(actual - expected) /
           std::max({1.0, std::abs(actual), std::abs(expected)});
}

/** @brief 在首次构造核之前核对估算、固定阶伴随分界和数值失败恢复。 */
void checkStorageAndBounds()
{
    using namespace SplineTrajectory;
    const auto source = PPoly::zero({1, 2, 4}, 9);
    Eigen::internal::set_is_malloc_allowed(false);
    allocation_test::begin();
    const auto eight = Hull::storageRequirements(source, {1, 2});
    const auto nine = Hull::storageRequirements(2, 9, {0, 2});
    const auto larger = Hull::storageRequirements(4, 9, {0, 2});
    const auto invalid = Hull::storageRequirements(1, std::numeric_limits<int>::max());
    const auto sum_overflow = Hull::storageRequirements(1, 900000000, {0, 1});
    const auto allocations = allocation_test::end();
    Eigen::internal::set_is_malloc_allowed(true);
    require(!allocations && eight && nine && larger && !invalid && !sum_overflow, "Cold hull storage check");
    const auto &small = eight.value();
    const auto &large = nine.value();
    require(small.isValid() && large.isValid() && small.total_pieces == 8 && small.controls_per_piece == 8 &&
                small.shared_kernel_bytes == (2 * 4 * 8 * 8 + 8 + 4) * sizeof(double) &&
                large.shared_kernel_bytes == (4 * 9 * 9 + 9 + 4) * sizeof(double),
            "Transpose storage boundary");
    require(small.preparation_scratch_bytes == 64 * (2 * sizeof(double) + sizeof(long double)) &&
                large.workspace_bytes ==
                    8 * sizeof(Hull::PieceInfo) + (8 * 9 * 3 + 2 + 2 * 9 * 4) * sizeof(double) &&
                larger.value().workspace_bytes == 2 * large.workspace_bytes &&
                larger.value().shared_kernel_bytes == large.shared_kernel_bytes,
            "Hull memory categories");

    // 对每阶比较独立转换和单段界，覆盖高于次数的零导数。
    using Fixed = PPolyND<3, 8>;
    const Matrix coefficients = Matrix::Random(8, 3);
    const auto polynomial = Fixed::create({-1, 0.25}, coefficients, 8);
    Hull hull;
    BezierKinematicsWorkspace<3> joint;
    BezierConstraintWorkspace<3> mesh;
    require(!mesh.updateChecked(polynomial) && mesh.prepare(polynomial, {0, 2}).ok(), "Streaming mesh");
    require(!hull.updateChecked(polynomial) && !joint.updateChecked(polynomial) &&
                joint.prepare(polynomial).ok(),
            "Unchecked workspace state");
    for (int order = 0; order < 8; ++order)
    {
        const auto storage = Hull::storageRequirements(polynomial, {order, 0});
        require(storage && storage.value().controls_per_piece == 8 - order &&
                    hull.prepare(polynomial, {order, 0}).ok(),
                "Derivative count");
        Eigen::internal::set_is_malloc_allowed(false);
        allocation_test::begin();
        const auto updated = hull.updateChecked(polynomial);
        const auto kinematics = joint.updateChecked(polynomial);
        const auto streamed = mesh.updateChecked(polynomial);
        const auto bound = derivativeNormBound(polynomial, 0, order);
        const auto count = allocation_test::end();
        Eigen::internal::set_is_malloc_allowed(true);
        require(!count && updated.ok() && kinematics.ok() && streamed.ok() && bound &&
                    relativeError(bound.value(), hull.controls().rowwise().norm().maxCoeff()) < 1e-12,
                "Bound differs from Bernstein controls or allocated");
    }
    require(derivativeNormBound(polynomial, 0, 8).value() == 0 && !derivativeNormBound(polynomial, 1, 1) &&
                !derivativeNormBound(polynomial, 0, -1),
            "Bound index");
    auto bad = coefficients;
    bad(0, 0) = std::numeric_limits<double>::infinity();
    const auto nonfinite = Fixed::create({0, 1}, bad, 8);
    require(!hull.updateChecked(source) && !hull.isValid() && !hull.updateChecked(nonfinite) &&
                !joint.updateChecked(nonfinite) && !mesh.updateChecked(nonfinite) &&
                !derivativeNormBound(nonfinite, 0, 0) && hull.updateChecked(polynomial).ok() &&
                joint.updateChecked(polynomial).ok(),
            "Checked recovery");
    bad.setConstant(std::numeric_limits<double>::max());
    const auto overflow = Fixed::create({0, 2}, bad, 8);
    require(!hull.updateChecked(overflow) && !joint.updateChecked(overflow) &&
                !derivativeNormBound(overflow, 0, 1),
            "Nonfinite transform published");
}

PPoly makePolynomial(const std::vector<double> &durations,
                     const Matrix &coefficients,
                     int num_coefficients)
{
    std::vector<double> breaks(durations.size() + 1, 0.0);
    breaks.front() = 0.37;
    for (std::size_t i = 0; i < durations.size(); ++i)
        breaks[i + 1] = breaks[i] + durations[i];
    return PPoly::create(breaks, coefficients, num_coefficients);
}

double objective(const PPoly &polynomial,
                 int derivative,
                 int subdivision_depth,
                 const Matrix &weights)
{
    auto representation = Hull::fromPPoly(
        polynomial, {derivative, subdivision_depth});
    return (representation.controls().array() * weights.array()).sum();
}

void checkRepresentationValues(const PPoly &polynomial,
                               int derivative,
                               int subdivision_depth)
{
    auto representation = Hull::fromPPoly(
        polynomial, {derivative, subdivision_depth});
    const Eigen::MatrixXd transform =
        Hull::powerToControlMatrix(representation.degree());
    const Eigen::MatrixXd inverse = transform.inverse();
    const int degree = representation.degree();

    for (int piece = 0; piece < representation.numPieces(); ++piece)
    {
        const Matrix controls = representation.pieceControls(piece);
        const Matrix normalized_power = inverse * controls;
        const auto &info = representation.pieceInfo(piece);

        for (int sample = 0; sample <= 20; ++sample)
        {
            const double u = static_cast<double>(sample) / 20.0;
            Eigen::RowVectorXd powers(degree + 1);
            powers(0) = 1.0;
            for (int k = 1; k <= degree; ++k)
                powers(k) = powers(k - 1) * u;

            const Eigen::Vector3d from_controls =
                (powers * normalized_power).transpose();
            const double local_time =
                info.start_time -
                polynomial.breakpoints()[info.source_segment] +
                u * info.duration;
            const Eigen::Vector3d expected =
                polynomial[info.source_segment].evaluateLocal(local_time, derivative);
            require((from_controls - expected).norm() < 2e-9,
                    "Converted controls do not reproduce the polynomial derivative.");

            const Eigen::RowVectorXd hull_weights = powers * inverse;
            require(std::abs(hull_weights.sum() - 1.0) < 2e-9,
                    "Basis does not form a partition of unity.");
            require(hull_weights.minCoeff() > -2e-8,
                    "Basis is not non-negative on [0, 1].");
        }
    }
}

void checkBackward(int derivative,
                   int subdivision_depth,
                   std::mt19937 &generator)
{
    constexpr int num_segments = 3;
    constexpr int num_coefficients = 8;
    std::vector<double> durations{0.73, 1.21, 0.91};
    std::normal_distribution<double> normal(0.0, 0.5);

    Matrix coefficients(num_segments * num_coefficients, 3);
    for (Eigen::Index row = 0; row < coefficients.rows(); ++row)
        for (Eigen::Index col = 0; col < coefficients.cols(); ++col)
            coefficients(row, col) = normal(generator);

    PPoly polynomial = makePolynomial(durations, coefficients, num_coefficients);
    auto representation = Hull::fromPPoly(
        polynomial, {derivative, subdivision_depth});

    Matrix weights(representation.controls().rows(), 3);
    for (Eigen::Index row = 0; row < weights.rows(); ++row)
        for (Eigen::Index col = 0; col < weights.cols(); ++col)
            weights(row, col) = normal(generator);

    const auto gradients = representation.backward(weights);
    constexpr double epsilon = 2e-7;
    double max_coefficient_error = 0.0;

    for (Eigen::Index row = 0; row < coefficients.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < coefficients.cols(); ++col)
        {
            Matrix plus = coefficients;
            Matrix minus = coefficients;
            plus(row, col) += epsilon;
            minus(row, col) -= epsilon;
            const double numerical =
                (objective(makePolynomial(durations, plus, num_coefficients),
                           derivative, subdivision_depth, weights) -
                 objective(makePolynomial(durations, minus, num_coefficients),
                           derivative, subdivision_depth, weights)) /
                (2.0 * epsilon);
            max_coefficient_error = std::max(
                max_coefficient_error,
                relativeError(gradients.coefficients(row, col), numerical));
        }
    }

    double max_duration_error = 0.0;
    for (int segment = 0; segment < num_segments; ++segment)
    {
        std::vector<double> plus = durations;
        std::vector<double> minus = durations;
        plus[segment] += epsilon;
        minus[segment] -= epsilon;
        const double numerical =
            (objective(makePolynomial(plus, coefficients, num_coefficients),
                       derivative, subdivision_depth, weights) -
             objective(makePolynomial(minus, coefficients, num_coefficients),
                       derivative, subdivision_depth, weights)) /
            (2.0 * epsilon);
        max_duration_error = std::max(
            max_duration_error,
            relativeError(gradients.durations(segment), numerical));
    }

    require(max_coefficient_error < 3e-7,
            "Coefficient adjoint failed its finite-difference check.");
    require(max_duration_error < 8e-7,
            "Duration adjoint failed its finite-difference check.");
}

void checkWorkspaceAndPieceTimeAdjoint(std::mt19937 &generator)
{
    constexpr int num_segments = 3;
    constexpr int num_coefficients = 8;
    const std::vector<double> durations{0.73, 1.21, 0.91};
    std::normal_distribution<double> normal(0.0, 0.5);
    Matrix coefficients(num_segments * num_coefficients, 3);
    for (Eigen::Index row = 0; row < coefficients.rows(); ++row)
        for (Eigen::Index col = 0; col < coefficients.cols(); ++col)
            coefficients(row, col) = normal(generator);

    const PPoly polynomial =
        makePolynomial(durations, coefficients, num_coefficients);
    Hull workspace;
    require(workspace.prepare(polynomial, {2, 3}).ok(), "Hull preparation status");
    workspace.update(polynomial);
    const auto reference = Hull::fromPPoly(
        polynomial, {2, 3});
    require((workspace.controls() - reference.controls()).norm() < 1e-13,
            "Workspace update differs from one-shot conversion.");
    require(SplineTrajectory::detail::HullKernelFactory::acquireKernel(8, 2, 3) ==
            SplineTrajectory::detail::HullKernelFactory::acquireKernel(8, 2, 3),
            "Identical topologies did not reuse the shared immutable kernel.");

    Matrix control_gradients(workspace.controls().rows(), 3);
    for (Eigen::Index row = 0; row < control_gradients.rows(); ++row)
        for (Eigen::Index col = 0; col < control_gradients.cols(); ++col)
            control_gradients(row, col) = normal(generator);
    const auto direct = workspace.backward(control_gradients);
    Matrix coefficient_sum =
        Matrix::Constant(direct.coefficients.rows(), 3, 0.17);
    Eigen::VectorXd duration_sum =
        Eigen::VectorXd::Constant(num_segments, -0.23);
    workspace.backwardAdd(
        control_gradients, coefficient_sum, duration_sum);
    require((coefficient_sum -
             (direct.coefficients.array() + 0.17).matrix()).norm() < 1e-12,
            "backwardAdd() did not preserve an existing coefficient gradient.");
    require((duration_sum -
             (direct.durations.array() - 0.23).matrix()).norm() < 1e-12,
            "backwardAdd() did not preserve an existing duration gradient.");

    Eigen::VectorXd start_weights(workspace.numPieces());
    Eigen::VectorXd duration_weights(workspace.numPieces());
    for (int piece = 0; piece < workspace.numPieces(); ++piece)
    {
        start_weights(piece) = normal(generator);
        duration_weights(piece) = normal(generator);
    }
    Eigen::VectorXd analytic = Eigen::VectorXd::Zero(num_segments);
    double analytic_start = 0.0;
    workspace.backwardPieceTimesAdd(
        start_weights, duration_weights, analytic, analytic_start);

    auto time_objective = [&](double start,
                              const std::vector<double> &test_durations)
    {
        std::vector<double> breaks(num_segments + 1);
        breaks[0] = start;
        for (int i = 0; i < num_segments; ++i)
            breaks[i + 1] = breaks[i] + test_durations[i];
        auto test_poly = PPoly::create(breaks, coefficients, num_coefficients);
        workspace.update(test_poly);
        double value = 0.0;
        for (int piece = 0; piece < workspace.numPieces(); ++piece)
            value += start_weights(piece) *
                         workspace.pieceInfo(piece).start_time +
                     duration_weights(piece) *
                         workspace.pieceInfo(piece).duration;
        return value;
    };

    constexpr double epsilon = 2e-7;
    const double start = polynomial.startTime();
    const double numerical_start =
        (time_objective(start + epsilon, durations) -
         time_objective(start - epsilon, durations)) /
        (2.0 * epsilon);
    require(relativeError(analytic_start, numerical_start) < 2e-8,
            "Piece start-time adjoint failed finite differences.");
    for (int segment = 0; segment < num_segments; ++segment)
    {
        auto plus = durations;
        auto minus = durations;
        plus[segment] += epsilon;
        minus[segment] -= epsilon;
        const double numerical =
            (time_objective(start, plus) -
             time_objective(start, minus)) /
            (2.0 * epsilon);
        require(relativeError(analytic(segment), numerical) < 3e-8,
                "Piece duration adjoint failed finite differences.");
    }


}

void checkUpdateWithOptions()
{
    using namespace SplineTrajectory;
    Hull hull;
    auto verify = [&](const PPoly &polynomial, HullOptions options)
    {
        hull.update(polynomial, options);
        auto expected = Hull::fromPPoly(polynomial, options);
        require(hull.isValid() && hull.matches(polynomial, options), "update prepares matching hull topology");
        require(hull.controls().isApprox(expected.controls(), 1e-13), "configured update matches explicit preparation");
        for (int i = 0; i < hull.numPieces(); ++i)
        {
            const auto piece = hull.piece(i);
            const auto &actual = piece.info();
            const auto &reference = expected.pieceInfo(i);
            require(actual.source_segment == reference.source_segment &&
                    actual.start_time == reference.start_time && actual.duration == reference.duration,
                    "configured update refreshes piece times");
        }
        const Matrix weights = Matrix::Ones(hull.controls().rows(), 3);
        const auto actual_gradient = hull.backward(weights);
        const auto expected_gradient = expected.backward(weights);
        require(actual_gradient.coefficients.isApprox(expected_gradient.coefficients, 1e-13) &&
                actual_gradient.durations.isApprox(expected_gradient.durations, 1e-13),
                "reconfigured hull backward matches explicit preparation");

        const auto *storage = hull.controls().data();
        allocation_test::begin();
        Eigen::internal::set_is_malloc_allowed(false);
        for (int i = 0; i < 3; ++i)
        {
            hull.update(polynomial, options);
            hull.update(polynomial);
        }
        Eigen::internal::set_is_malloc_allowed(true);
        require(allocation_test::end() == 0 && storage == hull.controls().data(),
                "matching configured updates reuse storage without allocation");
        require(hull.matches(polynomial, options), "single-argument update preserves explicit options");
    };

    const Matrix coefficients = Matrix::Random(12, 3);
    auto polynomial = makePolynomial({0.8, 1.2}, coefficients, 6);
    verify(polynomial, {Deriv::Pos, 0});
    verify(polynomial, {Deriv::Vel, 0});
    verify(polynomial, {Deriv::Vel, 2});
    polynomial = makePolynomial({1.1, 0.7}, 0.5 * coefficients, 6);
    verify(polynomial, {Deriv::Vel, 2});
    verify(makePolynomial({0.9}, Matrix::Random(6, 3), 6), {Deriv::Vel, 2});
    verify(makePolynomial({0.9}, Matrix::Random(8, 3), 8), {Deriv::Vel, 2});
    verify(makePolynomial({0.9, 1.2, 0.8}, Matrix::Random(24, 3), 8), {Deriv::Pos, 1});
}

/** @brief Check fixed and dynamic transforms against de Casteljau evaluation and the adjoint identity.
 * @tparam Dim Spatial dimension, including scalar and row-major vector storage.
 */
template <int Dim>
void checkBezierDimensions()
{
    using Polynomial = SplineTrajectory::PPolyND<Dim>;
    using Points = typename Polynomial::CoefficientMatrix;
    const std::vector<double> knots{-0.5, 0.25, 1.5};
    for (int count : {4, 6, 8, 9, 10})
    {
        const Points coefficients = Points::Random(2 * count, Dim);
        const auto polynomial = Polynomial::create(knots, coefficients, count);
        for (int order = 0; order < count; ++order)
        {
            for (int depth : {0, 1, 3})
            {
                auto hull = SplineTrajectory::toBezier(polynomial, order, depth);
                for (int piece = 0; piece < hull.numPieces(); ++piece)
                {
                    // Midpoint subdivision does not depend on the power conversion matrix.
                    Points values = hull.pieceControls(piece);
                    for (int remaining = hull.controlsPerPiece() - 1; remaining > 0; --remaining)
                    {
                        for (int i = 0; i < remaining; ++i)
                        {
                            values.row(i) = 0.5 * (values.row(i) + values.row(i + 1));
                        }
                    }
                    const auto &info = hull.pieceInfo(piece);
                    const auto expected = polynomial.evaluate(info.start_time + 0.5 * info.duration, order);
                    require((values.row(0).transpose() - expected).norm() < 1e-10 * (1.0 + expected.norm()),
                            "Bezier midpoint differs from the physical derivative");
                }

                // For fixed times the coefficient map is linear, including all leaf restrictions.
                const Points partials = Points::Random(hull.controls().rows(), Dim);
                const auto gradient = hull.backward(partials);
                const double primal = hull.controls().cwiseProduct(partials).sum();
                const double dual = coefficients.cwiseProduct(gradient.coefficients).sum();
                require(std::abs(primal - dual) < 1e-11 * (1.0 + std::abs(primal) + std::abs(dual)),
                        "Bezier transpose does not reproduce the forward pairing");
            }
        }
    }
}

/** @brief Compare joint controls and their full additive adjoint with three independent conversions. */
void checkJointKinematics()
{
    const std::vector<double> durations{0.15, 1.7, 0.9};
    for (int count : {3, 4, 6, 8, 11})
    {
        const Matrix coefficients = Matrix::Random(3 * count, 3);
        const auto polynomial = makePolynomial(durations, coefficients, count);
        SplineTrajectory::BezierKinematicsWorkspace<3> joint;
        for (int depth : {0, 1, 4})
        {
            require(joint.prepare(polynomial, depth).ok(), "Hull preparation status");
            auto position = SplineTrajectory::toBezier(polynomial, 0, depth);
            auto velocity = SplineTrajectory::toBezier(polynomial, 1, depth);
            auto acceleration = SplineTrajectory::toBezier(polynomial, 2, depth);
            const Matrix dp = Matrix::Random(position.controls().rows(), 3);
            const Matrix dv = Matrix::Random(velocity.controls().rows(), 3);
            const Matrix da = Matrix::Random(acceleration.controls().rows(), 3);
            Matrix dc = Matrix::Ones(coefficients.rows(), 3);
            Eigen::VectorXd dt = Eigen::VectorXd::Ones(3);
            Matrix expected_dc = dc;
            Eigen::VectorXd expected_dt = dt;
            position.backwardAdd(dp, expected_dc, expected_dt);
            velocity.backwardAdd(dv, expected_dc, expected_dt);
            acceleration.backwardAdd(da, expected_dc, expected_dt);

            allocation_test::begin();
            Eigen::internal::set_is_malloc_allowed(false);
            joint.update(polynomial);
            joint.backwardAdd(dp, dv, da, dc, dt);
            Eigen::internal::set_is_malloc_allowed(true);
            require(allocation_test::end() == 0, "Joint update or adjoint allocated memory");
            require(joint.positions().isApprox(position.controls(), 1e-12), "Joint position controls");
            require(joint.velocities().isApprox(velocity.controls(), 1e-12), "Joint velocity controls");
            require(joint.accelerations().isApprox(acceleration.controls(), 1e-12), "Joint acceleration controls");
            require(dc.isApprox(expected_dc, 1e-12), "Joint coefficient gradient");
            require(dt.isApprox(expected_dt, 1e-12), "Joint duration gradient");

            // Perturb both independent durations and physical coefficients on the same prepared topology.
            const Matrix direction = Matrix::Random(coefficients.rows(), 3);
            const Eigen::Vector3d time_direction(0.3, -0.2, 0.1);
            const auto evaluate = [&](double step)
            {
                std::vector<double> times = durations;
                for (int i = 0; i < 3; ++i)
                {
                    times[i] += step * time_direction(i);
                }
                joint.update(makePolynomial(times, coefficients + step * direction, count));
                return dp.cwiseProduct(joint.positions()).sum() + dv.cwiseProduct(joint.velocities()).sum() +
                       da.cwiseProduct(joint.accelerations()).sum();
            };
            const double predicted = ((dc.array() - 1.0) * direction.array()).sum() +
                                     (dt.array() - 1.0).matrix().dot(time_direction);
            constexpr double step = 1e-6;
            const double plus = evaluate(step);
            const double minus = evaluate(-step);
            require(relativeError(predicted, (plus - minus) / (2.0 * step)) < 2e-7,
                    "Joint adjoint directional derivative");
        }
    }
}

/** @brief Preserve small motion at large offsets and compare normalized curves across time scales. */
void checkNumericalRange()
{
    // These increments are smaller than one unit in the last place of the initial value.
    const double duration = std::ldexp(1.0, -10);
    Matrix translated = Matrix::Zero(8, 3);
    translated.row(0) << 1e12, 0.0, 0.0;
    translated.row(1) << 1.0, 1e12, 0.0;
    translated.row(2) << 0.0, 0.5, 0.0;
    const auto short_curve = PPoly::create({0.0, duration}, translated, 8);
    SplineTrajectory::BezierKinematicsWorkspace<3> joint;
    require(joint.prepare(short_curve, 6).ok(), "Hull preparation status");
    joint.update(short_curve);
    require(joint.positions().bottomRows(1)(0, 0) == 1e12 + duration, "Lost displacement at a large offset");
    require(joint.velocities().bottomRows(1)(0, 1) == 1e12 + duration, "Lost velocity change at a large offset");

    const Matrix normalized = Matrix::Random(8, 3);
    const auto reference = PPoly::create({0.0, 1.0}, normalized, 8);
    auto position = SplineTrajectory::toBezier(reference, 0, 6);
    auto velocity = SplineTrajectory::toBezier(reference, 1, 6);
    auto acceleration = SplineTrajectory::toBezier(reference, 2, 6);
    for (int exponent : {-20, 20})
    {
        const double scale = std::ldexp(1.0, exponent);
        Matrix coefficients = normalized;
        for (int power = 1; power < 8; ++power)
        {
            coefficients.row(power) *= std::ldexp(1.0, -power * exponent);
        }
        joint.update(PPoly::create({0.0, scale}, coefficients, 8));
        require(joint.positions().isApprox(position.controls(), 1e-12), "Rescaled positions");
        require((scale * joint.velocities()).isApprox(velocity.controls(), 1e-12), "Rescaled velocities");
        require((scale * scale * joint.accelerations()).isApprox(acceleration.controls(), 1e-12),
                "Rescaled accelerations");
        const Matrix dp = Matrix::Random(joint.positions().rows(), 3);
        const Matrix dv = scale * Matrix::Random(joint.velocities().rows(), 3);
        const Matrix da = scale * scale * Matrix::Random(joint.accelerations().rows(), 3);
        Matrix dc = Matrix::Zero(8, 3);
        Eigen::VectorXd dt = Eigen::VectorXd::Zero(1);
        joint.backwardAdd(dp, dv, da, dc, dt);
        Matrix expected_dc = Matrix::Zero(8, 3);
        Eigen::VectorXd expected_dt = Eigen::VectorXd::Zero(1);
        position.backwardAdd(dp, expected_dc, expected_dt);
        velocity.backwardAdd(dv / scale, expected_dc, expected_dt);
        acceleration.backwardAdd(da / (scale * scale), expected_dc, expected_dt);
        for (int power = 0; power < 8; ++power)
        {
            dc.row(power) *= std::ldexp(1.0, -power * exponent);
        }
        require(dc.isApprox(expected_dc, 1e-11), "Rescaled coefficient partials");
        require(relativeError(scale * dt(0), expected_dt(0)) < 1e-11, "Rescaled duration partials");
    }

    // C(1030,515) exceeds double range although this matrix contains only entries in [0,1].
    const auto basis = Hull::powerToControlMatrix(1030);
    require(basis.allFinite() && basis(1030, 515) == 1.0 && std::abs(basis(1029, 515) - 0.5) < 1e-13,
            "High-degree Bernstein ratios must stay finite");
}

/** @brief Reject unsafe shifts, sizes and derivative multipliers before allocating any kernel. */
void checkResourceLimits()
{
    using SplineTrajectory::ErrorCode;
    constexpr int maximum = std::numeric_limits<int>::max();
    require(Hull::validateTopology(0, 4).code == ErrorCode::InvalidInput, "Reject empty sources");
    require(Hull::validateTopology(2, 4, {-1, 0}).code == ErrorCode::OutOfRange, "Reject negative order");
    require(Hull::validateTopology(2, 4, {4, 0}).code == ErrorCode::OutOfRange, "Reject excessive order");
    require(Hull::validateTopology(1, 4, {0, -1}).code == ErrorCode::OutOfRange, "Reject negative depth");
    require(Hull::validateTopology(1, 4, {0, 17}).code == ErrorCode::OutOfRange, "Reject excessive depth");
    require(bool(Hull::validateTopology(1, 8, {1, 16})), "Allow the supported depth limit");
    require(Hull::validateTopology(maximum, 8, {7, 0}).code == ErrorCode::ResourceLimit, "Source index limit");
    require(Hull::validateTopology(8192, 8, {0, 16}).code == ErrorCode::ResourceLimit, "Leaf index limit");
    require(Hull::validateTopology(1, maximum).code == ErrorCode::ResourceLimit, "Matrix byte limit");
    require(Hull::validateTopology(1, 172, {171, 0}).code == ErrorCode::NumericalFailure,
            "Reject an unrepresentable derivative multiplier");
    require(Hull::powerToControlMatrix(maximum).size() == 0, "Degree must fit before adding one");

    const auto source = PPoly::zero({0.0, 1.0}, 4);
    auto hull = SplineTrajectory::toBezier(source);
    hull.update(source, {1, maximum});
    require(!hull.isPrepared() && !hull.isValid() && hull.controls().size() == 0, "Clear invalid topology");
    hull.update(source, {1, 1});
    require(hull.isValid(), "Restore an accepted topology");
    require(!hull.prepare(8192, 8, {0, 16}), "Hull preparation status");
    require(!hull.isPrepared() && hull.numPieces() == 0, "Reject excessive leaf count before allocation");
    require(!SplineTrajectory::toBezier(source, 4, 0).isPrepared(), "Factory rejects excessive derivative");
    SplineTrajectory::BezierKinematicsWorkspace<3> joint;
    require(joint.prepare(source).ok(), "Hull preparation status");
    require(joint.isPrepared(), "Prepare a cubic joint workspace");
    require(!joint.prepare(PPoly::zero({0.0, 1.0}, 2)), "Hull preparation status");
    require(!joint.isPrepared(), "Joint controls require degree two or higher");
}

/** @brief Compare active leaves against dense adjoints with zeros on skipped rows. */
void checkActivePieces()
{
    const std::vector<std::vector<int>> selections{
        {}, {0}, {1, 2, 3, 4, 7, 9}, {2, 3, 8, 11}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}};
    for (int count : {4, 8, 11})
    {
        const Matrix coefficients = Matrix::Random(3 * count, 3);
        const auto polynomial = makePolynomial({0.8, 1.2, 0.5}, coefficients, count);
        auto hull = SplineTrajectory::toBezier(polynomial, 1, 2);
        const Matrix partials = Matrix::Random(hull.controls().rows(), 3);
        for (const auto &active : selections)
        {
            Matrix dense = Matrix::Zero(partials.rows(), 3);
            for (int piece : active)
            {
                const int rows = hull.controlsPerPiece();
                dense.middleRows(piece * rows, rows) = partials.middleRows(piece * rows, rows);
            }
            const auto reference = hull.backward(dense);
            Hull::BackwardResult result{Matrix::Ones(3 * count, 3), Eigen::VectorXd::Ones(3)};
            allocation_test::begin();
            Eigen::internal::set_is_malloc_allowed(false);
            hull.backwardActiveAdd(partials, active, result);
            Eigen::internal::set_is_malloc_allowed(true);
            require(allocation_test::end() == 0, "Active adjoint allocated memory");
            require(result.coefficients.isApprox((reference.coefficients.array() + 1.0).matrix(), 1e-12),
                    "Active coefficient partials differ from the masked dense adjoint");
            require(result.durations.isApprox((reference.durations.array() + 1.0).matrix(), 1e-12),
                    "Active duration partials differ from the masked dense adjoint");
        }
    }
}

/** @brief Compare sparse joint pullbacks with explicit masks, including holes before active endpoints. */
void checkActiveKinematics()
{
    const std::vector<std::vector<int>> selections{
        {}, {3}, {0, 3, 9, 11}, {1, 4, 6, 7, 8}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}};
    for (int count : {3, 4, 6, 8, 11})
    {
        const Matrix coefficients = Matrix::Random(3 * count, 3);
        const auto polynomial = makePolynomial({0.8, 1.2, 0.5}, coefficients, count);
        SplineTrajectory::BezierKinematicsWorkspace<3> joint;
        require(joint.prepare(polynomial, 2).ok(), "Hull preparation status");
        joint.update(polynomial);

        for (const auto &active : selections)
        {
            // Poison unused rows so carrying a later endpoint cannot silently read inactive gradients.
            const auto make_partials = [&](int width)
            {
                Matrix values = Matrix::Constant(12 * width, 3, std::numeric_limits<double>::quiet_NaN());
                for (int piece : active)
                {
                    values.middleRows(piece * width, width).setRandom();
                }
                return values;
            };
            const Matrix position = make_partials(count);
            const Matrix velocity = make_partials(count - 1);
            const Matrix acceleration = make_partials(count - 2);
            Matrix dc = Matrix::Ones(coefficients.rows(), 3);
            Eigen::VectorXd dt = Eigen::VectorXd::Ones(3);
            Matrix expected_dc = dc;
            Eigen::VectorXd expected_dt = dt;
            joint.backwardAdd(position.array().isFinite().select(position, 0.0),
                              velocity.array().isFinite().select(velocity, 0.0),
                              acceleration.array().isFinite().select(acceleration, 0.0),
                              expected_dc, expected_dt);

            allocation_test::begin();
            Eigen::internal::set_is_malloc_allowed(false);
            joint.backwardActiveAdd(position, velocity, acceleration, active, dc, dt);
            Eigen::internal::set_is_malloc_allowed(true);
            require(allocation_test::end() == 0, "Joint active adjoint allocated memory");
            require(dc.isApprox(expected_dc, 1e-12), "Joint active coefficient gradient");
            require(dt.isApprox(expected_dt, 1e-12), "Joint active duration gradient");
        }
    }
}

/** @brief Compare a pruned half-space traversal with every leaf on the original mesh. */
void checkCertifiedLeaves()
{
    SplineTrajectory::BezierConstraintWorkspace<3> workspace;
    for (int count : {4, 8, 11})
    {
        for (int order : {0, 1, 2})
        {
            // Each derivative is a line. One segment is feasible, one straddles the bound, one violates it.
            Matrix coefficients = Matrix::Zero(3 * count, 3);
            for (int segment = 0; segment < 3; ++segment)
            {
                coefficients(segment * count + order, 0) = segment - 1.5;
                coefficients(segment * count + order + 1, 0) = 1.0 / (order + 1);
            }
            const auto polynomial = makePolynomial({0.7, 1.0, 1.3}, coefficients, count);
            for (int depth : {0, 1, 4})
            {
                require(bool(workspace.prepare(polynomial, {order, depth})), "Prepare constraint traversal");
                auto dense = SplineTrajectory::toBezier(polynomial, order, depth);
                std::vector<bool> visited(dense.numPieces());
                int previous = -1;
                const auto inside = [](int, const Matrix &controls)
                {
                    return controls.col(0).maxCoeff() < -1e-12;
                };
                const auto visit = [&](int piece, const Matrix &controls)
                {
                    require(previous < piece, "Leaves must retain their original order");
                    require(controls.isApprox(dense.pieceControls(piece), 1e-12), "Leaf value changed");
                    visited[piece] = true;
                    previous = piece;
                };

                allocation_test::begin();
                Eigen::internal::set_is_malloc_allowed(false);
                workspace.visitLeaves(polynomial, inside, visit);
                Eigen::internal::set_is_malloc_allowed(true);
                require(allocation_test::end() == 0, "Constraint traversal allocated memory");
                for (int piece = 0; piece < dense.numPieces(); ++piece)
                {
                    if (!visited[piece])
                    {
                        require(dense.pieceControls(piece).col(0).maxCoeff() < 0.0, "Pruned an unsafe leaf");
                    }
                }
                require(visited.front() == (depth == 0), "Feasible root was not pruned");
                require(visited.back(), "Unresolved segment was pruned");
                if (depth > 1)
                {
                    require(!visited[dense.piecesPerSegment()], "Failed to prune an interior branch");
                }
            }
            require(!workspace.prepare(polynomial, {order, -1}), "Reject negative traversal depth");
        }
    }
}

/** @brief Compare fused geometric costs and both source partials with a dense reference on changing grids. */
void checkFusedConstraint()
{
    SplineTrajectory::BezierConstraintWorkspace<3> workspace;
    for (int count : {4, 8, 11})
    {
        Matrix coefficients = Matrix::Random(3 * count, 3);
        coefficients.topRows(count).setZero();
        const auto initial = makePolynomial({1.0, 1.1, 0.9}, coefficients, count);
        const auto changed = makePolynomial({0.3, 0.9, 1.2}, coefficients, count);
        for (int order : {0, 1, 2})
        {
            for (int depth : {0, 3})
            {
                require(bool(workspace.prepare(initial, {order, depth})), "Prepare fused workspace");
                for (const auto *source : {&initial, &changed})
                {
                    // Compare a convex squared hinge including additive, nonzero initial gradients.
                    auto dense = SplineTrajectory::toBezier(*source, order, depth);
                    constexpr double bound = 0.1;
                    const auto inside = [](int, const Matrix &controls)
                    {
                        return controls.col(0).maxCoeff() < bound - 1e-10;
                    };
                    const auto penalty = [bound](int, const auto &controls, auto &partials)
                    {
                        partials.col(0) = (controls.col(0).array() - bound).max(0.0);
                        return 0.5 * partials.col(0).squaredNorm();
                    };
                    Matrix partials = Matrix::Zero(dense.controls().rows(), 3);
                    const double expected_cost = penalty(0, dense.controls(), partials);
                    Hull::BackwardResult expected{Matrix::Ones(coefficients.rows(), 3), Eigen::VectorXd::Ones(3)};
                    dense.backwardAdd(partials, expected);
                    for (bool prune : {false, true})
                    {
                        Hull::BackwardResult actual{Matrix::Ones(coefficients.rows(), 3), Eigen::VectorXd::Ones(3)};
                        allocation_test::begin();
                        Eigen::internal::set_is_malloc_allowed(false);
                        const double cost = prune ? workspace.evaluateAdd(*source, inside, penalty, actual)
                                                  : workspace.evaluateAdd(*source, nullptr, penalty, actual);
                        Eigen::internal::set_is_malloc_allowed(true);
                        require(allocation_test::end() == 0, "Fused constraint allocated memory");
                        require(relativeError(cost, expected_cost) < 1e-12, "Fused leaf penalty");
                        require(actual.coefficients.isApprox(expected.coefficients, 1e-12), "Fused coefficients");
                        require(actual.durations.isApprox(expected.durations, 1e-12), "Fused durations");
                    }
                }
            }
        }
    }
}

void checkFixedTopologyEigenAllocationFree()
{
    using Spline = SplineTrajectory::QuinticSplineND<3>;
    using Hull =
        SplineTrajectory::ConvexHullWorkspace<3>;
    using SplineMatrix = typename Spline::CoefficientMatrix;

    const std::vector<double> durations{
        0.8, 1.1, 0.9, 1.2};
    SplineMatrix waypoints(5, 3);
    waypoints << 0.0, 0.0, 0.0,
        1.0, 0.2, 0.1,
        2.0, 0.8, -0.2,
        3.0, 0.3, 0.4,
        4.0, 0.0, 0.0;
    SplineTrajectory::BoundaryConditions<3> boundary;

    Spline spline;
    if (const auto status = spline.update(
        durations, waypoints, 0.25, boundary); !status) { throw std::runtime_error(status.message); }
    // A second update warms all fixed-topology solver and PPoly storage.
    if (const auto status = spline.update(
        durations, waypoints, 0.25, boundary); !status) { throw std::runtime_error(status.message); }

    Hull hull;
    require(hull.prepare(spline.numSegments(), Spline::kCoefficientCount, {1, 2}).ok(),
            "Hull preparation status");
    hull.update(spline.polynomial());

    SplineMatrix control_gradients =
        SplineMatrix::Ones(hull.controls().rows(), 3);
    SplineMatrix coefficient_gradients =
        SplineMatrix::Zero(
            spline.numSegments() * Spline::kCoefficientCount, 3);
    Eigen::VectorXd duration_gradients =
        Eigen::VectorXd::Zero(spline.numSegments());
    typename Spline::Gradients gradients;
    spline.backward(
        coefficient_gradients, duration_gradients, gradients);

    allocation_test::begin();
    Eigen::internal::set_is_malloc_allowed(false);
    for (int iteration = 0; iteration < 8; ++iteration)
    {
        if (const auto status = spline.update(
            durations, waypoints, 0.25, boundary); !status) { throw std::runtime_error(status.message); }
        hull.update(spline.polynomial());
        hull.update(spline.polynomial(), {1, 2});
        coefficient_gradients.setZero();
        duration_gradients.setZero();
        hull.backwardAdd(
            control_gradients, coefficient_gradients,
            duration_gradients);
        spline.backward(
            coefficient_gradients, duration_gradients,
            gradients);
    }
    Eigen::internal::set_is_malloc_allowed(true);
    require(allocation_test::end() == 0, "fixed-topology hull and spline operations do not allocate");
}
}

int main()
{
    return spline_test::run("test_convex_hull", []
    {
        checkStorageAndBounds();
        std::mt19937 generator(42);
        constexpr int num_coefficients = 8;
        Matrix coefficients(2 * num_coefficients, 3);
        std::normal_distribution<double> normal(0.0, 0.3);
        for (Eigen::Index row = 0; row < coefficients.rows(); ++row)
            for (Eigen::Index col = 0; col < coefficients.cols(); ++col)
                coefficients(row, col) = normal(generator);
        const PPoly polynomial = makePolynomial({0.83, 1.17}, coefficients, num_coefficients);

        for (int derivative = 0; derivative < num_coefficients; ++derivative)
        {
            checkRepresentationValues(polynomial, derivative, 3);
        }

        checkBackward(0, 3, generator);
        checkBackward(2, 2, generator);
        checkBackward(6, 1, generator);
        checkBackward(3, 2, generator);
        checkBackward(7, 1, generator);
        checkWorkspaceAndPieceTimeAdjoint(generator);
        checkUpdateWithOptions();
        checkActivePieces();
        checkActiveKinematics();
        checkFusedConstraint();
        checkCertifiedLeaves();
        checkJointKinematics();
        checkNumericalRange();
        checkResourceLimits();
        checkFixedTopologyEigenAllocationFree();
        checkBezierDimensions<1>();
        checkBezierDimensions<2>();
        checkBezierDimensions<3>();
    });
}
