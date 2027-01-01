#include "SplineBSpline.hpp"
#include "AllocationCounter.hpp"
#include "TestSupport.hpp"

#include <cmath>
#include <iostream>
#include <limits>

namespace
{
    using namespace SplineTrajectory;
    using spline_test::require;
    using Span = QuinticBezierSpan<3>;

    // 固定控制点，逐列改变独立时长。比较直接差分和提取雅可比，含缺省重复结点。
    void partials(const Span::Controls &p, const Span::Durations &h, const Span::Controls &curve,
                  const Span::Jacobian &d)
    {
        const double eps = 5.e-6;
        for (int k = 0; k < 9; ++k)
        {
            Span::Durations high = h, low = h;
            high[k] *= std::exp(eps);
            low[k] *= std::exp(-eps);
            Span::Controls a, b;
            require(Span::extract(p, high, a).ok() && Span::extract(p, low, b).ok(), "time shift");
            for (int j = 0; j < 6; ++j)
            {
                const auto dx = (a[j] - b[j]) / (2 * eps);
                require((dx - d.log_duration[j].col(k)).norm() < 5.e-8 * (1 + curve[j].norm()), "log time");
                if (h[k] == 0)
                {
                    require(d.log_duration[j].col(k).isZero(0), "padding");
                }
            }
        }
        for (int k = 0; k < 6; ++k)
        {
            auto moved = p;
            moved[k].y() += .25;
            require(Span::extract(moved, h, moved).ok(), "in place");
            for (int j = 0; j < 6; ++j)
            {
                const double dy = .25 * d.controls(j, k);
                require(std::abs(moved[j].y() - curve[j].y() - dy) < 1.e-12, "spatial derivative");
                require(d.log_duration[j].rowwise().sum().norm() < 1.e-11, "uniform stretch");
                require(std::abs(d.controls.row(j).sum() - 1) < 1.e-14, "partition");
            }
        }
    }

    // 与独立的夹持样条解对照，固定两端的实际物理速度和加速度。
    void compare(const std::vector<double> &times)
    {
        SplineInput<3> input;
        input.durations = times;
        input.boundary.start.v.x() = .35;
        input.boundary.start.a.z() = -.25;
        input.boundary.end.v.z() = -.4;
        input.boundary.end.a.y() = .14;
        const int n = int(times.size());
        input.waypoints.resize(n + 1, 3);
        for (int i = 0; i <= n; ++i)
        {
            input.waypoints.row(i) << .7 * i, std::sin(.2 * i), std::cos(.7 * i);
        }
        QuinticSpline3D spline;
        require(spline.update(input).ok(), "clamped spline");
        BSplineBasis<QuinticSpline3D> basis;
        Eigen::VectorXd x;
        BSplineBasis<QuinticSpline3D>::Matrix controls;
        require(basis.prepare(input).ok() && basis.fitFromSpline(spline, x).ok() &&
                    basis.exportControls(x, controls).ok() && controls.rows() == n + 5,
                "control export");
        double left = 0;
        Span::Vector shared = Span::Vector::Zero();
        for (int i = 0; i < n; ++i)
        {
            Span::Controls points, curve, plain;
            for (int k = 0; k < 6; ++k)
            {
                points[k] = controls.row(i + k).transpose();
            }
            Span::Durations h{};
            for (int j = 0; j < 9; ++j)
            {
                if (i + j >= 4 && i + j < n + 4)
                {
                    h[j] = times[i + j - 4];
                }
            }
            Span::Jacobian jac;
            Eigen::internal::set_is_malloc_allowed(false);
            allocation_test::begin();
            const auto a = Span::extract(points, h, curve, &jac);
            const auto b = Span::extract(points, h, plain);
            const auto count = allocation_test::end();
            Eigen::internal::set_is_malloc_allowed(true);
            require(!i || shared == curve.front(), "nonidentical shared value");
            shared = curve.back();
            require(a.ok() && b.ok() && !count && curve == plain, "allocation or value change");
            partials(points, h, curve, jac);
            for (int j = 0; j <= 16; ++j)
            {
                const double u = j / 16.;
                auto part = curve;
                for (int order = 5; order > 0; --order)
                {
                    for (int k = 0; k < order; ++k)
                    {
                        part[k] = (1 - u) * part[k] + u * part[k + 1];
                    }
                }
                const auto expected = spline.polynomial().evaluate(left + u * times[i]);
                require((expected - part[0]).norm() < 1.e-8 * (1 + expected.norm()), "projection mismatch");
            }
            left += times[i];
        }
        const auto saved = controls;
        require(!basis.exportControls(Eigen::VectorXd::Zero(x.size() + 1), controls).ok() &&
                    saved == controls, "bad control export");
    }

    // 单段的夹持 B 样条就是 Bézier 曲线，绝对秒数不会改变任何一行。
    void scalar()
    {
        using One = QuinticBezierSpan<1>;
        One::Controls p, result;
        One::Durations h{};
        h[4] = .63;
        for (int j = 0; j < 6; ++j)
        {
            p[j][0] = j * j - .25;
        }
        One::Jacobian jac;
        require(One::extract(p, h, result, &jac).ok() && p == result && jac.controls.isIdentity(0.),
                "scalar span");
        for (const auto &row : jac.log_duration)
        {
            require(row.isZero(0.), "scalar duration");
        }
    }

    void failures()
    {
        Span::Controls p;
        p.fill(Span::Vector::Ones());
        Span::Controls target = p;
        Span::Jacobian d;
        d.controls.setConstant(7.);
        Span::Durations t{};
        const auto reject = [&]()
        {
            require(!Span::extract(p, t, target, &d) && target[0] == Span::Vector::Ones() &&
                        d.controls.isConstant(7.), "partial result");
        };
        reject();
        t[4] = 1;
        t[0] = 1;
        reject();
        t[0] = 0;
        t[5] = -1;
        reject();
        t[5] = std::numeric_limits<double>::quiet_NaN();
        reject();
        t.fill(std::numeric_limits<double>::max());
        reject();
        t.fill(1);
        p[3].x() = INFINITY;
        reject();
    }
}

int main() try
{
    scalar();
    failures();
    compare({.7});
    compare({1., .3});
    compare({1., 1., .25, .8, .19});
    compare({.3, 1.1, .03, .4, .7, 2.3, 1.2, .8, .12, .36, 1.1, .9, .9});
    return 0;
}
catch (const std::exception &e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
