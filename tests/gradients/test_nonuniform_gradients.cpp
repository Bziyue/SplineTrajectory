#define EIGEN_RUNTIME_NO_MALLOC

#include "AllocationCounter.hpp"
#include "SplineTrajectory.hpp"
#include "TestSupport.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace
{
    using spline_test::require;

    // Reference problem: three segments of lengths (1, h, 1), waypoints (0, 1, 2, 3),
    // zero clamped derivatives. The loss is the highest power coefficient on the middle piece.
    struct Reference
    {
        double middle_duration_s;
        double coefficient;
        double first_waypoint;
        double second_waypoint;
        double outer_duration;
        double middle_duration;
    };

    /** @brief Check a scalar against an independent reference without hiding errors in smaller components.
     * @param actual Value from the public spline API.
     * @param expected Reference rounded once to double.
     * @param message Explanation of a failed comparison.
     */
    void checkScalar(double actual, double expected, const char *message)
    {
        constexpr double kTolerance = 1e-10;
        require(std::abs(actual - expected) <= kTolerance * std::max(1.0, std::abs(expected)), message);
    }

    /** @brief Exercise changing durations, cached solves and the transpose of the interpolation map.
     * @tparam Degree Polynomial degree of the independent kernel under test.
     * @param cases Scalar references for several meshes of the same topology.
     */
    template <int Degree, std::size_t Count>
    void checkMiddleCoefficient(const std::array<Reference, Count> &cases)
    {
        using Spline = SplineTrajectory::SplineND<1, Degree>;
        constexpr int kSegments = 3;
        constexpr int kRightmostPower = Spline::kCoefficientCount + Degree;
        Eigen::VectorXd waypoints(4);
        waypoints << 0.0, 1.0, 2.0, 3.0;
        std::vector<double> durations(kSegments, 1.0);
        Eigen::VectorXd partials = Eigen::VectorXd::Zero(kSegments * Spline::kCoefficientCount);
        partials(kRightmostPower) = 1.0;
        const Eigen::VectorXd times = Eigen::VectorXd::Zero(kSegments);
        Spline spline;
        typename Spline::Gradients gradient;
        gradient.setZero(kSegments);
        require(spline.update(durations, waypoints, 0.0).ok(), "Prepare the uniform mesh");

        // Visit the meshes in both directions. A switch back from the pivoted solve must rebuild
        // stale block factors, even when the first duration has not changed.
        for (std::size_t step = 0; step < 2 * Count; ++step)
        {
            const auto &reference = cases[step < Count ? step : 2 * Count - 1 - step];
            durations[1] = reference.middle_duration_s;
            allocation_test::begin();
            Eigen::internal::set_is_malloc_allowed(false);
            const auto status = spline.update(durations, waypoints, 0.0);
            if (status)
            {
                spline.backward(partials, times, gradient);
            }
            Eigen::internal::set_is_malloc_allowed(true);
            const auto allocations = allocation_test::end();
            require(status.ok(), "Nonuniform spline construction failed");
            require(allocations == 0, "Changing the duration spread allocated memory");

            const auto &coefficients = spline.polynomial().coefficients();
            checkScalar(coefficients(kRightmostPower), reference.coefficient, "Middle coefficient");
            checkScalar(gradient.waypoints(0), reference.first_waypoint, "First waypoint gradient");
            checkScalar(gradient.waypoints(1), reference.second_waypoint, "Second waypoint gradient");
            checkScalar(gradient.waypoints(2), -reference.second_waypoint, "Third waypoint gradient");
            checkScalar(gradient.waypoints(3), -reference.first_waypoint, "Last waypoint gradient");
            checkScalar(gradient.durations(0), reference.outer_duration, "First duration gradient");
            checkScalar(gradient.durations(1), reference.middle_duration, "Middle duration gradient");
            checkScalar(gradient.durations(2), reference.outer_duration, "Last duration gradient");
        }
    }

    /** @brief Check the energy pullback on two successive short pieces with nonzero endpoint data.
     * @tparam Degree Quintic or septic interpolation degree.
     * @param h Duration of each short piece in seconds.
     */
    template <int Degree>
    void checkAdjacentShortSegments(double h)
    {
        using Spline = SplineTrajectory::SplineND<3, Degree>;
        constexpr int kOrder = (Degree + 1) / 2;
        constexpr double kFactorial = kOrder == 3 ? 6.0 : 24.0;
        const Eigen::Vector3d direction(1.0, -0.5, 0.25);

        // Sample p(t) = direction * t^kOrder on [-1, 1]. All samples are exact binary fractions.
        const std::vector<double> durations{1.0, h, h, 1.0 - 2.0 * h};
        const std::array<double, 5> knots{-1.0, 0.0, h, 2.0 * h, 1.0};
        typename Spline::WaypointMatrix waypoints(knots.size(), 3);
        for (std::size_t i = 0; i < knots.size(); ++i)
        {
            waypoints.row(i) = std::pow(knots[i], kOrder) * direction.transpose();
        }

        SplineTrajectory::BoundaryConditions<3> boundary;
        boundary.end.v = kOrder * direction;
        boundary.end.a = kOrder * (kOrder - 1) * direction;
        if constexpr (Degree == 5)
        {
            boundary.start.v = boundary.end.v;
            boundary.start.a = -boundary.end.a;
        }
        else
        {
            boundary.start.v = -boundary.end.v;
            boundary.start.a = boundary.end.a;
            boundary.end.j = kFactorial * direction;
            boundary.start.j = -boundary.end.j;
        }

        Spline spline;
        require(spline.update(durations, waypoints, knots.front(), boundary).ok(), "Adjacent short segments");

        // The energy integrand is constant. With clamped data fixed, its first variation
        // depends only on the total duration, with derivative equal to minus the integrand.
        const double density = kFactorial * kFactorial * direction.squaredNorm();
        checkScalar(spline.energy(), 2.0 * density, "Constant energy density");
        const Eigen::Vector3d end_force = 2.0 * kFactorial * direction;
        const auto checkGradient = [density, &end_force](const typename Spline::Gradients &gradient)
        {
            constexpr double kWaypointTolerance = 1e-8;
            require(gradient.waypoints.norm() <= kWaypointTolerance * density, "Stationary waypoint gradients");
            // Integration by parts leaves only the highest clamped derivative at either end.
            const auto &start = gradient.boundary.start;
            const auto &end = gradient.boundary.end;
            const auto &first = Degree == 5 ? start.a : start.j;
            const auto &last = Degree == 5 ? end.a : end.j;
            require(first.isApprox(-end_force, kWaypointTolerance), "Initial clamped gradient");
            require(last.isApprox(end_force, kWaypointTolerance), "Final clamped gradient");
            for (int i = 0; i < gradient.size(); ++i)
            {
                checkScalar(gradient.durations(i), -density, "Short mesh duration gradient");
            }
        };
        checkGradient(spline.energyGradient());
        checkGradient(spline.backward(spline.energyCoefficientPartials(), spline.energyDurationPartials()));

        // Weighted velocity jumps vanish at every internal knot. Include the terminal
        // velocity with unit weight, so its clamped partial is the only surviving term.
        typename Spline::CoefficientMatrix partials =
            Spline::CoefficientMatrix::Zero(durations.size() * Spline::kCoefficientCount, 3);
        Eigen::VectorXd time_partials(durations.size());
        double previous_weight = 0.0;
        for (std::size_t segment = 0; segment < durations.size(); ++segment)
        {
            const double weight = segment % 2 == 0 ? -1.0 : 1.0;
            const int base = static_cast<int>(segment) * Spline::kCoefficientCount;
            double power = 1.0;
            for (int order = 1; order <= Degree; ++order)
            {
                partials(base + order, 0) = weight * order * power;
                power *= durations[segment];
            }
            partials(base + 1, 0) -= previous_weight;
            const double acceleration = kOrder * (kOrder - 1) * std::pow(knots[segment + 1], kOrder - 2);
            time_partials(segment) = weight * acceleration;
            previous_weight = weight;
        }

        const auto velocity_gradient = spline.backward(partials, time_partials);
        constexpr double kTolerance = 1e-8;
        require(velocity_gradient.waypoints.norm() < kTolerance, "Velocity jump waypoint gradient");
        require(velocity_gradient.durations.norm() < kTolerance, "Velocity jump duration gradient");
        require(velocity_gradient.boundary.start.v.norm() < kTolerance, "Initial velocity gradient");
        require(velocity_gradient.boundary.end.v.isApprox(Eigen::Vector3d::UnitX(), kTolerance),
                "Terminal velocity gradient");
    }

    /** @brief Distinguish adjacent and separated short pieces at the same duration ratio.
     * @tparam Degree Quintic or septic interpolation degree.
     * @param h Short duration in the extended LDLT range relative to a unit segment.
     */
    template <int Degree>
    void checkShortPairSelection(double h)
    {
        using SplineTrajectory::detail::KnotSolve;
        using Kernel = SplineTrajectory::detail::SplineKernel<1, Degree>;
        const auto select = [](const std::vector<double> &durations)
        {
            const auto bounds = std::minmax_element(durations.begin(), durations.end());
            return SplineTrajectory::detail::selectKnotSolve<Degree, Kernel::kWaypointGradientScale>(
                durations, *bounds.first, *bounds.second);
        };

        require(select({1.0, h, 1.0, h}) == KnotSolve::Refined, "Separated short segments");
        require(select({1.0, h, h, 1.0}) == KnotSolve::Scaled, "Adjacent short segments");
        require(select({h, h, 1.0}) == KnotSolve::Scaled, "Short pair at start");
        require(select({1.0, h, h}) == KnotSolve::Scaled, "Short pair at end");
        require(select({2.0, 2.0 * h, 2.0, 2.0 * h}) == KnotSolve::Refined, "Time unit invariance");
    }

    /** @brief Compare a reused physical solve with a fresh solve in a different time unit.
     * @tparam Degree Cubic, quintic or septic interpolation degree.
     * @param short_s Short duration relative to a one-second segment.
     */
    template <int Degree>
    void checkTimeScaling(double short_s)
    {
        using Spline = SplineTrajectory::SplineND<1, Degree>;
        constexpr int kSegments = 3;
        constexpr int kRows = kSegments * Spline::kCoefficientCount;
        Eigen::Vector4d points;
        points << 0.0, 1.0, 1.125, 1.25;
        SplineTrajectory::BoundaryConditions<1> boundary;
        boundary.start.v(0) = 0.25;
        boundary.end.v(0) = -0.5;
        if constexpr (Degree >= 5)
        {
            boundary.start.a(0) = -0.75;
            boundary.end.a(0) = 0.5;
        }
        if constexpr (Degree == 7)
        {
            boundary.start.j(0) = 1.0;
            boundary.end.j(0) = 0.25;
        }

        // Doubling every duration divides an order-k derivative by 2^k.
        auto scaled_boundary = boundary;
        for (auto *endpoint : {&scaled_boundary.start, &scaled_boundary.end})
        {
            endpoint->v /= 2.0;
            endpoint->a /= 4.0;
            endpoint->j /= 8.0;
        }

        // Scale the coefficient seeds inversely to keep the same linear objective.
        const Eigen::VectorXd seeds = Eigen::VectorXd::LinSpaced(kRows, -0.25, 0.75);
        Eigen::VectorXd scaled_seeds = seeds;
        for (int row = 0; row < kRows; ++row)
        {
            scaled_seeds(row) = std::ldexp(seeds(row), row % Spline::kCoefficientCount);
        }
        const Eigen::VectorXd times = Eigen::VectorXd::Constant(kSegments, 0.125);

        Spline reused;
        for (const double middle : {1.0, short_s, 1.0})
        {
            // Keep the first duration unchanged across transitions to catch stale prefix factors.
            const std::vector<double> durations{1.0, middle, short_s};
            const std::vector<double> scaled{2.0, 2.0 * middle, 2.0 * short_s};
            Spline fresh;
            require(reused.update(durations, points, 0.0, boundary).ok(), "Reused physical spline");
            require(fresh.update(scaled, points, 0.0, scaled_boundary).ok(), "Fresh rescaled spline");
            for (int row = 0; row < kRows; ++row)
            {
                const double value = fresh.polynomial().coefficients()(row);
                checkScalar(std::ldexp(value, row % Spline::kCoefficientCount),
                            reused.polynomial().coefficients()(row), "Coefficient time scaling");
            }

            const auto physical = reused.backward(seeds, times);
            const auto rescaled = fresh.backward(scaled_seeds, 0.5 * times);
            for (int knot = 0; knot <= kSegments; ++knot)
            {
                checkScalar(rescaled.waypoints(knot), physical.waypoints(knot), "Waypoint time scaling");
            }
            for (int segment = 0; segment < kSegments; ++segment)
            {
                checkScalar(2.0 * rescaled.durations(segment), physical.durations(segment),
                            "Duration time scaling");
            }
            const auto checkEndpoint = [](const auto &actual, const auto &reference)
            {
                checkScalar(actual.v(0), 2.0 * reference.v(0), "Velocity time scaling");
                checkScalar(actual.a(0), 4.0 * reference.a(0), "Acceleration time scaling");
                checkScalar(actual.j(0), 8.0 * reference.j(0), "Jerk time scaling");
            };
            checkEndpoint(rescaled.boundary.start, physical.boundary.start);
            checkEndpoint(rescaled.boundary.end, physical.boundary.end);
        }
    }

    /** @brief Check all three spline families against exact rational interpolation results. */
    void checkNonuniformGradients()
    {
        // Obtained independently by solving the polynomial constraints over the rationals.
        // Center the waypoints at zero with outer increments a and middle increment b.
        // Match the left piece and the odd middle piece through derivative Degree - 1.
        // For middle coefficient C(a,b,h), the first two waypoint partials are -Ca/2
        // and Ca/2 - Cb. The duration partials are (-Degree*C - h*Ch)/2 and Ch.
        checkMiddleCoefficient<3>(
            std::array{Reference{1.0, 0.4, -0.6, 1.4, -0.72, 0.24},
                       Reference{1.0 / 1024, -1395145.0357839947, -1023.3337670787248, 1398215.037085231,
                                 696095.3308276564, 2860282312.3933916}});

        checkMiddleCoefficient<5>(
            std::array{Reference{1.0, -0.6666666666666666, 0.5555555555555556, -1.0, 1.2418300653594772,
                                 0.8496732026143791},
                       Reference{1.0 / 32, 2782.9983556229463, 87.67902957632963, -3046.035444351935,
                                 -3947.8319597982113, -192618.49147258585},
                       Reference{1.0 / 256, 205461.3176995303, 759.0908703093897, -207738.59031045847,
                                 -306088.2555556953, -106273299.8108828},
                       Reference{1.0 / 1024, 3338287.2784963227, 3063.022890861384, -3347476.3471689066,
                                 -4998876.535644928, -6854331720.900359},
                       Reference{1.0 / 131072, 54973379426.599045, 393207.0001792872, -54974559047.59959,
                                 -82458968182.49715, -1.441123018578342e+16}});

        checkMiddleCoefficient<7>(
            std::array{Reference{1.0, 0.5511393746687865, -0.38456103161985516, 0.6025437201907791,
                                 -1.3332120112256651, -1.191551600230175},
                       Reference{1.0 / 8, -120.25983805689292, -24.896591814871133, 194.94961350150632,
                                 243.82066335260131, 2833.4203175443827},
                       Reference{1.0 / 32, -3773.000524448213, -141.0422194406622, 4196.127182770199,
                                 9023.531038101288, 267646.1310379173},
                       Reference{1.0 / 64, -16814.52237868975, -300.2376842595552, 17715.23543146842,
                                 41130.00440168211, 2268265.462237699},
                       Reference{1.0 / 1024, -4761412.612793971, -5099.430723128265, 4776710.9049633555,
                                 11887545.156807695, 9784113127.365025}});

        checkTimeScaling<3>(1.0 / 32);
        checkTimeScaling<5>(1.0 / 512);
        checkTimeScaling<7>(1.0 / 64);
        checkAdjacentShortSegments<5>(1.0 / 128);
        checkAdjacentShortSegments<5>(1.0 / 512);
        checkAdjacentShortSegments<7>(1.0 / 16);
        checkAdjacentShortSegments<7>(1.0 / 64);
        checkShortPairSelection<5>(1.0 / 512);
        checkShortPairSelection<7>(1.0 / 64);
    }
} // namespace

/** @brief Run nonuniform-duration regression checks.
 * @return Zero on success, nonzero on the first failed comparison.
 */
int main()
{
    return spline_test::run("test_nonuniform_gradients", checkNonuniformGradients);
}
