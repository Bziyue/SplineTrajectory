#include "SplineTrajectory.hpp"
#include "TestSupport.hpp"

namespace
{
    using namespace SplineTrajectory;
    using spline_test::require;

    /** @brief 验证不同次数下的有效导数、保形变时及同段多点插值。 */
    template <class Curve>
    void checkRefinement()
    {
        constexpr int order = Curve::kBoundaryDerivativeOrder;
        static_assert(order == (Curve::kDegree - 1) / 2);
        SplineInput<2> input;
        input.start_time = 7.125;
        input.durations = {1.25, 1.5, 1.75};
        input.waypoints.resize(4, 2);
        input.waypoints << 1, 2, 3, 4, 5, -1, 6, 3;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        if constexpr (order < 3)
        {
            input.boundary.end.j.setConstant(nan);
        }
        if constexpr (order < 2)
        {
            input.boundary.start.a.setConstant(nan);
        }
        require(Curve::validateBoundary(input.boundary).ok() && Curve::hasStationaryBoundary(input.boundary),
                "Ignored derivative changed stationary boundary");
        auto invalid = input.boundary;
        if constexpr (order == 1)
        {
            invalid.end.v.x() = nan;
        }
        else if constexpr (order == 2)
        {
            invalid.end.a.x() = nan;
        }
        else
        {
            invalid.end.j.x() = nan;
        }
        require(!Curve::validateBoundary(invalid) && !Curve::hasStationaryBoundary(invalid),
                "Accepted invalid clamp");

        // 非静止端点必须在重建中保留，并随变时按阶缩放。
        input.boundary.start.v << 0.2, -0.1;
        input.boundary.end.a << -0.1, 0.2;
        input.boundary.start.j << 0.3, 0.1;
        Curve source, refined, scaled;
        require(!interpolationResiduals(source) && !insertKnots(source, {}) &&
                    !rescaleTime(source, 2, scaled),
                "Invalid source accepted");
        require(source.update(input).ok() && !Curve::hasStationaryBoundary(source.boundary()) &&
                    source.boundary().end.j.allFinite() && source.boundary().start.a.allFinite(),
                "Boundary canonicalization");
        const auto snapshot = source.copyInput();
        require(snapshot.start_time == input.start_time && snapshot.durations == input.durations &&
                    snapshot.waypoints == input.waypoints,
                "Input snapshot");
        const auto result = insertKnots(source, {{0, 0.25}, {0, 0.625}, {1, 0.5}, {2, 0.7}}, 0.25);
        require(result && result.value().isValid(), "Refinement failed");
        const auto &mesh = result.value();
        require(mesh.original_knot_indices == std::vector<int>{0, 3, 5, 7} &&
                    mesh.inserted_knot_indices == std::vector<int>{1, 2, 4, 6} &&
                    mesh.source_segments == std::vector<int>{0, 0, 0, 1, 1, 2, 2},
                "Wrong refined topology");
        require(refined.update(mesh.input).ok() && refined.startTime() == source.startTime() &&
                    std::abs(refined.duration() - source.duration()) < 1e-12,
                "Time axis drift");
        const auto residuals = interpolationResiduals(refined);
        require(residuals && residuals.value().boundary_order == order, "Missing residuals");
        for (int derivative = 0; derivative <= order; ++derivative)
        {
            require(residuals.value().max_error[derivative] < 1e-8, "Interpolation residual");
        }

        constexpr double factor = 1.75;
        require(rescaleTime(source, factor, scaled).ok() && scaled.startTime() == source.startTime() &&
                    std::abs(scaled.energy() / scaledEnergy<Curve>(source.energy(), factor) - 1) < 1e-9,
                "Energy scaling");
        for (int i = 0; i <= 100; ++i)
        {
            const double offset = source.duration() * i / 100;
            const double time = input.start_time + offset;
            const double new_time = input.start_time + factor * offset;
            const auto original = source.polynomial().evaluate(time);
            require((original - refined.polynomial().evaluate(time)).norm() < 1e-8,
                    "Geometry changed on insertion");
            for (int derivative = 0; derivative <= order; ++derivative)
            {
                const Eigen::Vector2d expected =
                    source.polynomial().evaluate(time, derivative) * derivativeScale(derivative, factor);
                require((expected - scaled.polynomial().evaluate(new_time, derivative)).norm() < 1e-8,
                        "Derivative scaling");
            }
        }
        require(!insertKnots(source, {{0, 0.5}, {0, 0.5}}) && !insertKnots(source, {{2, 0.2}, {1, 0.5}}) &&
                    !insertKnots(source, {{0, 1}}) && !insertKnots(source, {{0, 0}}) &&
                    !insertKnots(source, {{1, nan}}) && !insertKnots(source, {{3, 0.5}}) &&
                    !insertKnots(source, {{0, 0.9}}, 0.2) && !insertKnots(source, {}, 2) &&
                    !rescaleTime(source, 0, scaled),
                "Invalid split accepted");
        require(insertKnots(source, {}).value().isValid() && rescaleTime(scaled, 1 / factor, scaled).ok() &&
                    Curve::validateDuration(1).ok() && !Curve::validateDuration(1e-250),
                "In-place time scaling");
    }

    /** @brief 验证重复点、全零弧长、端点、不可分辨增量及非有限输入。 */
    void checkArc()
    {
        ArcLengthTable<1> table;
        using Poly = PPolyND<1, 2>;
        Poly::CoefficientMatrix coefficients(8, 1);
        coefficients << 0, 2, 2, 0, 2, 1, 3, 0;
        auto poly = Poly::create({5, 6, 7, 8, 9}, coefficients, 2);
        require(!table.timeAtLength(0) && !table.prepare(poly, 0) && table.prepare(poly, 4).ok(),
                "Arc preparation");
        require(table.length() == 3 && table.timeAtLength(0).value() == 5 &&
                    table.timeAtLength(2).value() == 6 && table.timeAtLength(2.5).value() == 7.5 &&
                    table.timeAtLength(3).value() == 9 && table.pointAtLength(2.5).value()[0] == 2.5,
                "Plateau or endpoints");
        require(!table.pointAtLength(-1) && !table.timeAtLength(4) &&
                    !table.timeAtLength(std::numeric_limits<double>::quiet_NaN()),
                "Out-of-range query");
        require(table.prepare(Poly::zero({4, 5, 6}), 3).ok() && table.length() == 0 &&
                    table.timeAtLength(0).value() == 4 && table.pointAtLength(0).value().isZero(),
                "Zero length");

        // 一条弦上插值得到的中点与原二次曲线的中间时刻位置不同。
        ArcLengthTable<2> planar;
        PPolyND<2>::CoefficientMatrix parabola(3, 2);
        parabola << 0, 0, 1, 0, 0, 1;
        const auto curve = PPolyND<2>::create({-1, 0}, parabola, 3);
        require(planar.prepare(curve, 1).ok(), "Planar arc");
        const double halfway = planar.length() / 2;
        require(planar.pointAtLength(halfway).value().isApprox(Eigen::Vector2d(0.5, 0.5)) &&
                    planar.timeAtLength(halfway).value() == -0.5,
                "Arc query must interpolate chords");

        coefficients.resize(6, 1);
        coefficients << 0, 1e20, 1e20, -1e20, 0, 1;
        poly.update({0, 1, 2, 3}, coefficients, 2);
        require(!table.prepare(poly, 1) && !table.timeAtLength(0), "Lost chord or stale table");
        coefficients(0) = std::numeric_limits<double>::infinity();
        poly.update({0, 1, 2, 3}, coefficients, 2);
        require(!table.prepare(poly, 1), "Nonfinite arc accepted");
    }

    /** @brief 验证失败扰动仍恢复基准，绝对超差时保留独立的相对诊断。 */
    void checkGradientFailure()
    {
        const Eigen::VectorXd point = Eigen::VectorXd::Ones(2);
        Eigen::VectorXd last;
        int calls = 0;
        auto rejected = [&](const Eigen::VectorXd &trial, Eigen::VectorXd &gradient)
        {
            ++calls;
            last = trial;
            gradient = trial;
            if (trial[0] < point[0])
            {
                return EvaluationResult{0, {ErrorCode::InvalidInput, "Rejected perturbation"}};
            }
            return EvaluationResult{trial.squaredNorm() / 2, {}};
        };
        const auto failed = checkGradient(point, rejected);
        require(failed.status.code == ErrorCode::InvalidInput && calls == 4 && last == point,
                "Failed perturbation did not restore the candidate");

        // 第二个坐标故意偏差 0.5，检查分量定位及用户指定的相对分母下界。
        auto inaccurate = [](const Eigen::VectorXd &trial, Eigen::VectorXd &gradient)
        {
            gradient = trial;
            gradient[1] += 0.5;
            return EvaluationResult{trial.squaredNorm() / 2, {}};
        };
        const auto mismatch = checkGradient(point, inaccurate, {1e-6, 0, 1e-4, 10});
        require(mismatch.status.code == ErrorCode::GradientMismatch && mismatch.max_error_index == 1 &&
                    std::abs(mismatch.max_absolute_error - 0.5) < 1e-8 &&
                    std::abs(mismatch.relative_error - 0.05) < 1e-8,
                "Gradient mismatch diagnostics");
    }

    /** @brief 用解析样本及差分验证时间、梯度诊断、模方代价及固定总时长投影。 */
    void checkMath()
    {
        const PositiveDurationMap map{0.5};
        require(!map.inverse(0.5) && !map.inverse(0.25) && !map.forward(-1e80) &&
                    !PositiveDurationMap{-1}.isValid(),
                "Duration floor");
        for (double tau : {-3.0, 0.0, 3.0})
        {
            const auto time = map.forward(tau);
            require(time && std::abs(map.inverse(time.value()).value() - tau) < 1e-12, "Time round trip");
        }
        const double derivative = SmoothPositiveTime::derivative(-1e80);
        require(std::abs(derivative / 4e-240 - 1) < 1e-14 &&
                    SmoothPositiveTime::backward(-1e80, 0, 1) == derivative,
                "Reciprocal derivative underflow");
        Eigen::VectorXd point(2);
        point << 1.1, 0.1;
        const auto penalty = squaredNormPenalty<2>(point, 1, 2, 0.5);
        const Eigen::Matrix2d hessian =
            penalty.isotropic_curvature * Eigen::Matrix2d::Identity() +
            penalty.radial_curvature * penalty.normal * penalty.normal.transpose();
        for (int axis = 0; axis < 2; ++axis)
        {
            const Eigen::Vector2d delta = Eigen::Vector2d::Unit(axis) * 1e-6;
            const auto plus = squaredNormPenalty<2>(point + delta, 1, 2, 0.5);
            const auto minus = squaredNormPenalty<2>(point - delta, 1, 2, 0.5);
            require(((plus.gradient - minus.gradient) / 2e-6 - hessian.col(axis)).norm() < 1e-7,
                    "Norm penalty Hessian");
        }
        Eigen::VectorXd last;
        auto evaluate = [&](const Eigen::VectorXd &variables, Eigen::VectorXd &gradient)
        {
            last = variables;
            const auto value = squaredNormPenalty<2>(variables, 1, 2, 0.5);
            gradient = value.gradient;
            return EvaluationResult{value.cost, {}};
        };
        const auto checked = checkGradient(point, evaluate);
        require(checked && checked.relative_error < 1e-8 && last == point, "Gradient restoration");
        require(smoothHinge(-1, 1).value == 0 && smoothHinge(2, 1).value == 1.5 &&
                    projectFixedDurationGradient(point).ok() && std::abs(point.sum()) < 1e-15,
                "Projection");
        point.setOnes();
        const double asymmetric = 0.5 * std::numeric_limits<double>::epsilon();
        require(checkGradient(point, evaluate, {asymmetric}).status.code == ErrorCode::NumericalFailure &&
                    last == point,
                "One-sided rounding ignored");
    }
}

/** @brief 运行通用样条操作的契约测试。
 * @return 所有检查通过返回零。
 */
int main()
{
    return spline_test::run("Refinement", []
    {
        checkRefinement<CubicSpline2D>();
        checkRefinement<QuinticSpline2D>();
        checkRefinement<SepticSpline2D>();
        checkArc();
        checkMath();
        checkGradientFailure();
    });
}
