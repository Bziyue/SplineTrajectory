#include "SplineBSpline.hpp"
#include "AllocationCounter.hpp"
#include "TestSupport.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

namespace
{
    using namespace SplineTrajectory;
    using spline_test::require;

    /** @brief Independent dense implementation of the model protocol. */
    struct DenseModel
    {
        Eigen::MatrixXd h;
        int band = 0;
        int width = 0;

        void reset(int m, int b, int p)
        {
            band = m;
            width = b;
            h.setZero(m + p, m + p);
        }

        void add(int i, int j, double value)
        {
            require(i >= j, "Upper triangle passed to model");
            h(i, j) += value;
            if (i != j)
            {
                h(j, i) += value;
            }
        }

        void addBandLower(int i, int j, double value)
        {
            require(i < band && i - j <= width, "Entry outside declared band");
            add(i, j, value);
        }

        void addTailCross(int t, int i, double value)
        {
            add(band + t, i, value);
        }

        void addTailLower(int t, int u, double value)
        {
            add(band + t, band + u, value);
        }
    };

    void close(double actual, double expected, double tolerance, const char *message)
    {
        const double error = std::abs(actual - expected) / std::max({1.0, std::abs(expected), std::abs(actual)});
        if (!(error < tolerance))
        {
            std::cerr.precision(17);
            std::cerr << message << " actual " << actual << " expected " << expected << " error " << error << '\n';
            require(false, message);
        }
    }

    template <int Dim>
    struct Penalty
    {
        int calls = 0;
        double measure = 0.0;

        Status operator()(const BSplineSampleInfo &info, const BSplineState<Dim> &state,
                          BSplineSampleOutput<Dim> &output)
        {
            require(info.node_index == calls++, "Noncontiguous quadrature index");
            measure += info.weight;
            const double residual = 0.3 + 0.01 * info.trajectory_time + 0.1 * state.squaredNorm();
            output.cost = 0.5 * residual * residual;
            const BSplineState<Dim> jacobian = 0.2 * state;
            output.grad = residual * jacobian;
            output.trajectory_time = 0.01 * residual;
            return output.addCurvature(1.0, jacobian, 0.01);
        }
    };

    /** @brief Exercise both hot paths, then perturb every component separately. */
    template <class Spline, class Callback>
    void checkEvaluations(BSplineBasis<Spline> &basis, Eigen::VectorXd x, Callback callback)
    {
        Eigen::VectorXd first, second;
        DenseModel model;
        double f, g;
        require(basis.evaluateWithModel(x, callback, f, first, model).ok(), "Warm-up evaluation failed");
        if constexpr (!std::is_same_v<Callback, std::nullptr_t>)
        {
            require(callback.calls == basis.quadratureNodeCount(), "Repeated or missing callbacks");
            close(callback.measure, basis.totalDuration(x), 1e-12, "Quadrature weight sum");
        }
        second.resize(x.size());
        callback = {};
        Eigen::internal::set_is_malloc_allowed(false);
        allocation_test::begin();
        const Status one = basis.evaluate(x, callback, f, first);
        callback = {};
        const Status two = basis.evaluateWithModel(x, callback, g, second, model);
        const auto allocations = allocation_test::end();
        Eigen::internal::set_is_malloc_allowed(true);
        require(one.ok() && two.ok() && allocations == 0, "Hot evaluation failed or allocated");
        require(f == g && first == second, "First derivatives differ with model");
        require(model.h.rows() == x.size() && model.h.allFinite(), "Invalid model dimensions or values");
        const auto checked = checkGradient(x, [&](const Eigen::VectorXd &point, Eigen::VectorXd &gradient)
        {
            callback = {};
            return basis.evaluate(point, gradient, callback);
        }, {3e-6, 3e-6, 1e-6 * std::max(1.0, first.stableNorm())});
        require(checked.status.ok(), "Shared gradient diagnostic failed");
        for (int i = 0; i < x.size(); ++i)
        {
            close(first(i), checked.numerical(i), 1e-6, "Decision gradient");
        }
    }

    template <int Dim>
    SplineInput<Dim> makeInput(int n, int profile, bool moving)
    {
        SplineInput<Dim> input;
        input.start_time = 0.375;
        input.waypoints.resize(n + 1, Dim);
        for (int i = 0; i <= n; ++i)
        {
            for (int d = 0; d < Dim; ++d)
            {
                input.waypoints(i, d) = 0.15 * std::sin(0.65 * i + 0.4 * d) + 0.02 * i * (d + 1);
            }
            if (i < n)
            {
                double duration = 2.0;
                if (profile == 1)
                {
                    duration = 1.5 + 0.25 * ((3 * i + 2) % 6);
                }
                if (profile == 2)
                {
                    duration = 1.25 + 0.25 * ((5 * i + 1) % 9);
                }
                input.durations.push_back(duration);
            }
        }
        if (moving)
        {
            for (int d = 0; d < Dim; ++d)
            {
                input.boundary.start.v(d) = 0.031 * (1 + d);
                input.boundary.end.v(d) = -0.019 * (1 + d);
                input.boundary.start.a(d) = -0.013 * (2 + d);
                input.boundary.end.a(d) = 0.014 * (1 + d);
                input.boundary.start.j(d) = 0.017 * (1 + d);
                input.boundary.end.j(d) = -0.011 * (2 + d);
            }
        }
        return input;
    }

    template <class Spline>
    void checkCase(int n, int profile, bool moving, bool free_time)
    {
        constexpr int dim = Spline::kDimension;
        const auto input = makeInput<dim>(n, profile, moving);
        Spline original, exported;
        require(original.update(input).ok(), "Source spline failed");
        BSplineOptions options;
        options.optimize_time = free_time;
        options.min_segment_duration = 0.125;
        options.integration_steps = profile == 1 ? 1 : 4;
        BSplineBasis<Spline> basis;
        require(basis.prepare(input, options).ok(), "Preparation failed");
        require(basis.numSegments() == n && basis.numFreeControls() == n - 1 &&
                basis.decisionSize() == (n - 1) * dim + free_time &&
                basis.quadratureNodeCount() == n * options.integration_steps + 1, "Wrong topology");
        Eigen::VectorXd x, fitted, gradient;
        require(basis.fitFromWaypoints(input.waypoints, original.duration(), x).ok(), "Waypoint fit failed");
        require(basis.fitFromSpline(original, fitted).ok(), "Source fit failed");
        require(x == fitted, "Source and waypoint fits differ");
        std::vector<double> durations;
        require(basis.segmentDurations(x, durations).ok(), "Duration decode failed");
        double sum = 0.0;
        for (int i = 0; i < n; ++i)
        {
            sum += basis.knotRatios()[i];
            close(durations[i], input.durations[i], 1e-12, "Physical segment duration");
        }
        close(sum, n, 1e-12, "Knot normalization");
        PPolyND<dim> direct;
        require(basis.exportPolynomial(x, direct).ok() && basis.exportSpline(x, exported).ok(), "Export failed");
        require(basis.fitFromSpline(exported, fitted).ok(), "Round trip fit failed");
        for (int i = 0; i < x.size(); ++i)
        {
            close(x(i), fitted(i), 1e-12, "Round trip control");
        }
        double energy;
        require(basis.evaluate(x, nullptr, energy, gradient).ok(), "Energy evaluation failed");
        close(energy, original.energy(), 1e-12, "B-spline energy");
        close(exported.energy(), original.energy(), 1e-12, "Exported energy");
        double integrated = 0.0;
        // Four-point Gauss quadrature independently integrates even squared snap exactly.
        constexpr double nodes[] = {-0.8611363115940526, -0.3399810435848563,
                                     0.3399810435848563, 0.8611363115940526};
        constexpr double weights[] = {0.3478548451374539, 0.6521451548625461,
                                       0.6521451548625461, 0.3478548451374539};
        for (int i = 0; i < n; ++i)
        {
            const double h = input.durations[i];
            for (int k = 0; k < 4; ++k)
            {
                const auto derivative = direct[i].evaluateLocal(0.5 * h * (1 + nodes[k]), Spline::kMinDerivativeOrder);
                integrated += 0.5 * h * weights[k] * derivative.squaredNorm();
            }
            for (int k = 0; k <= 6; ++k)
            {
                const double t = h * k / 6;
                for (int r = 0; r <= 3; ++r)
                {
                    const auto expected = original.polynomial()[i].evaluateLocal(t, r);
                    const auto spline = exported.polynomial()[i].evaluateLocal(t, r);
                    const auto polynomial = direct[i].evaluateLocal(t, r);
                    for (int d = 0; d < dim; ++d)
                    {
                        close(spline(d), expected(d), 1e-12, "Exported spline sample");
                        close(polynomial(d), expected(d), 1e-12, "Direct polynomial sample");
                    }
                }
            }
        }
        close(integrated, original.energy(), 1e-12, "Direct polynomial energy");
        const auto inspect = [&](const BSplineSampleInfo &info, const BSplineState<dim> &state,
                                 BSplineSampleOutput<dim> &)
        {
            const int i = info.segment_index;
            const double local = info.alpha * input.durations[i];
            close(info.trajectory_time, original.breakpoints()[i] + local, 1e-12, "Quadrature time");
            for (int r = 0; r < 4; ++r)
            {
                const auto value = original.polynomial()[i].evaluateLocal(local, r);
                for (int d = 0; d < dim; ++d)
                {
                    close(state(r, d), value(d), 1e-12, "Callback sample");
                }
            }
            return Status::success();
        };
        require(basis.evaluate(x, inspect, energy, gradient).ok(), "Quadrature sample mismatch");
        checkEvaluations(basis, x, nullptr);
        checkEvaluations(basis, x, Penalty<dim>{});
    }

    template <class Spline>
    void checkFamily()
    {
        for (int n : {1, 2, 3, 7, 16})
        {
            for (int profile : {0, 1, 2})
            {
                for (bool moving : {false, true})
                {
                    for (bool free_time : {false, true})
                    {
                        checkCase<Spline>(n, profile, moving, free_time);
                    }
                }
            }
        }
    }
    /** @brief Compare the entire model with finite-difference residual Jacobians.
     * @note Freeze the trapezoidal measure for sample curvature. The energy residual
     *       includes its square-root measure, so its time block also changes with scale.
     */
    template <class Spline>
    void checkModel(int n)
    {
        constexpr int dim = Spline::kDimension;
        auto input = makeInput<dim>(n, 2, true);
        BSplineBasis<Spline> basis;
        BSplineOptions options;
        options.optimize_time = true;
        options.energy_weight = 0.7;
        options.integration_steps = 3;
        require(basis.prepare(input, options).ok(), "Model preparation");
        Eigen::VectorXd x, g;
        double duration = 0.0;
        for (double h : input.durations)
        {
            duration += h;
        }
        require(basis.fitFromWaypoints(input.waypoints, duration, x).ok(), "Model fit");
        DenseModel model;
        double f;
        Penalty<dim> penalty;
        require(basis.evaluateWithModel(x, penalty, f, g, model).ok(), "Model assembly");
        const int count = basis.quadratureNodeCount();
        const auto residuals = [&](const Eigen::VectorXd &candidate)
        {
            PPolyND<dim> poly;
            require(basis.exportPolynomial(candidate, poly).ok(), "Residual export");
            Eigen::VectorXd residual(count + n * 4 * dim);
            for (int k = 0; k < count; ++k)
            {
                const int segment = std::min(n - 1, k / 3);
                const int step = k - 3 * segment;
                const double h = basis.timeScale(candidate) * basis.knotRatios()[segment];
                const double t = h * step / 3;
                double weight = input.durations[segment] / 3;
                if (step == 0 || step == 3)
                {
                    weight *= 0.5;
                }
                if (step == 0 && segment > 0)
                {
                    weight += input.durations[segment - 1] / 6;
                }
                double norm = 0.0;
                for (int r = 0; r < 4; ++r)
                {
                    norm += poly[segment].evaluateLocal(t, r).squaredNorm();
                }
                residual(k) = std::sqrt(weight) * (0.3 + 0.01 * (poly.breakpoints()[segment] + t) + 0.1 * norm);
            }
            constexpr double points[] = {-0.8611363115940526, -0.3399810435848563,
                                          0.3399810435848563, 0.8611363115940526};
            constexpr double weights[] = {0.3478548451374539, 0.6521451548625461,
                                           0.6521451548625461, 0.3478548451374539};
            for (int i = 0; i < n; ++i)
            {
                const double h = basis.timeScale(candidate) * basis.knotRatios()[i];
                for (int j = 0; j < 4; ++j)
                {
                    const double t = 0.5 * h * (1 + points[j]);
                    residual.segment(count + (4 * i + j) * dim, dim) =
                        std::sqrt(options.energy_weight * h * weights[j]) *
                        poly[i].evaluateLocal(t, Spline::kMinDerivativeOrder);
                }
            }
            return residual;
        };
        Eigen::MatrixXd jac(count + n * 4 * dim, x.size());
        for (int j = 0; j < x.size(); ++j)
        {
            Eigen::VectorXd delta = Eigen::VectorXd::Zero(x.size());
            delta(j) = 1e-5;
            jac.col(j) = (residuals(x + delta) - residuals(x - delta)) / 2e-5;
        }
        const Eigen::MatrixXd reference = jac.transpose() * jac;
        for (int i = 0; i < x.size(); ++i)
        {
            for (int j = 0; j < x.size(); ++j)
            {
                close(model.h(i, j), reference(i, j), 1e-7, "Gauss-Newton entry");
            }
        }
    }

    /** @brief Express the same active set with compact terms or full scalar residuals. */
    template <int Dim>
    struct SparsePenalty
    {
        bool compact;
        int calls = 0;

        Status operator()(const BSplineSampleInfo &info, const BSplineState<Dim> &state,
                          BSplineSampleOutput<Dim> &out)
        {
            require(info.node_index == calls++, "Repeated capture callback");
            require(out.cost == 0.0 && out.grad.isZero(0.0) && out.trajectory_time == 0.0 &&
                    out.term_count == 0 && out.derivative_term_count == 0 && out.isotropic_term_count == 0,
                    "Stale output at a reused quadrature node");
            if (info.node_index % 5 == 1)
            {
                return Status::success();
            }

            // Include a multi-row residual before the sparse terms to check scatter order.
            BSplineState<Dim> jac = BSplineState<Dim>::Zero();
            if (info.node_index % 3 == 0)
            {
                jac.row(0).setConstant(0.15);
                jac.row(3).setConstant(-0.03);
                const double value = (jac.array() * state.array()).sum();
                out.cost += 0.5 * value * value;
                out.grad += value * jac;
                if (const auto status = out.addCurvature(1.0, jac); !status)
                {
                    return status;
                }
                jac.setZero();
            }

            const int r = info.node_index % 4;
            const int q = (r + 1) % 4;
            typename BSplineSampleOutput<Dim>::Vector normal;
            for (int d = 0; d < Dim; ++d)
            {
                normal(d) = 0.17 - 0.35 * d;
            }
            const double value = normal.dot(state.row(r)) + 0.04 * info.trajectory_time;
            out.cost += 0.35 * value * value + 0.1 * state.row(q).squaredNorm();
            out.grad.row(r) += 0.7 * value * normal.transpose();
            out.grad.row(q) += 0.2 * state.row(q);
            out.trajectory_time = 0.028 * value;
            if (compact)
            {
                if (const auto status = out.addDerivativeCurvature(r, 0.7, normal, 0.04); !status)
                {
                    return status;
                }
                return out.addIsotropicCurvature(q, 0.2);
            }

            jac.row(r) = normal.transpose();
            if (const auto status = out.addCurvature(0.7, jac, 0.04); !status)
            {
                return status;
            }
            jac.setZero();
            for (int d = 0; d < Dim; ++d)
            {
                jac(q, d) = 1.0;
                if (const auto status = out.addCurvature(0.2, jac); !status)
                {
                    return status;
                }
                jac(q, d) = 0.0;
            }
            return Status::success();
        }
    };

    /** @brief Compare all band, border and tail entries, including one-span time-only problems. */
    template <class Spline>
    void checkSparseCapture(int n, bool moving, bool free_time)
    {
        constexpr int dim = Spline::kDimension;
        const auto input = makeInput<dim>(n, 2, moving);
        BSplineOptions options;
        options.integration_steps = 8;
        options.optimize_time = free_time;
        options.min_segment_duration = 0.1;
        options.energy_weight = n == 1 ? 0.0 : 0.4;
        BSplineBasis<Spline> basis;
        Eigen::VectorXd x, reference_grad, direct_grad;
        double duration = 0.0;
        for (double h : input.durations)
        {
            duration += h;
        }
        require(basis.prepare(input, options).ok() &&
                basis.fitFromWaypoints(input.waypoints, duration, x).ok(), "Sparse capture preparation");
        if (free_time)
        {
            x(x.size() - 1) -= 0.25;
        }
        DenseModel reference, direct, delayed;
        double reference_cost, direct_cost;
        SparsePenalty<dim> full{false};
        SparsePenalty<dim> compact{true};
        require(basis.evaluateWithModel(x, full, reference_cost, reference_grad, reference).ok(),
                "Full curvature evaluation");
        require(basis.evaluateWithModel(x, compact, direct_cost, direct_grad, direct).ok(),
                "Compact curvature evaluation");
        require(reference_cost == direct_cost && reference_grad == direct_grad, "Sparse gradient changed");
        for (int i = 0; i < x.size(); ++i)
        {
            for (int j = 0; j < x.size(); ++j)
            {
                require(std::abs(reference.h(i, j) - direct.h(i, j)) < 1e-13, "Sparse curvature entry");
            }
        }

        delayed.reset(direct.band, direct.width, free_time ? 1 : 0);
        Eigen::VectorXd grad(x.size());
        double cost;
        compact.calls = 0;
        const auto &snapshot = basis;
        Eigen::internal::set_is_malloc_allowed(false);
        allocation_test::begin();
        const auto captured = basis.evaluateCapture(x, compact, cost, grad);
        const auto assembled = snapshot.assembleCapturedModel(delayed);
        const auto allocations = allocation_test::end();
        Eigen::internal::set_is_malloc_allowed(true);
        require(captured.ok() && assembled.ok() && allocations == 0, "Capture or assembly failed or allocated");
        require(compact.calls == basis.quadratureNodeCount(), "Model assembly repeated sample queries");
        require(cost == direct_cost && grad == direct_grad && direct.h == delayed.h &&
                direct.band == delayed.band && direct.width == delayed.width, "Delayed model differs");

        // Changing the live workspace must not change the snapshot.
        x.array() += 0.12;
        require(basis.evaluate(x, nullptr, cost, grad).ok() && snapshot.assembleCapturedModel(delayed).ok() &&
                direct.h == delayed.h, "An unrelated evaluation modified captured projections");
        require(basis.evaluateCapture(x, nullptr, cost, grad).ok() && snapshot.assembleCapturedModel(delayed).ok() &&
                basis.evaluateWithModel(x, nullptr, direct_cost, direct_grad, direct).ok() &&
                direct.h == delayed.h && cost == direct_cost && grad == direct_grad, "Stale captured terms");
    }

    void checkCaptureContracts()
    {
        // Keep the original five-field aggregate initializer warning-free.
        BSplineSampleOutput<2> out{0.0, BSplineState<2>::Zero(), 0.0, {}, 0};
        const Eigen::Vector2d normal(1, -2);
        require(!out.addDerivativeCurvature(-1, 1.0, normal) && !out.addDerivativeCurvature(4, 1.0, normal) &&
                !out.addIsotropicCurvature(-1, 1.0) && !out.addIsotropicCurvature(4, 1.0),
                "Invalid derivative order accepted");
        const double nan = std::numeric_limits<double>::quiet_NaN();
        require(!out.addIsotropicCurvature(1, -0.5) && !out.addDerivativeCurvature(2, nan, normal) &&
                !out.addDerivativeCurvature(2, 1.0, normal, nan) &&
                !out.addDerivativeCurvature(2, 1.0, Eigen::Vector2d(nan, 1)), "Invalid curvature data accepted");
        for (int i = 0; i < out.kCapacity; ++i)
        {
            require(out.addIsotropicCurvature(0, 1.0).ok() && out.addDerivativeCurvature(1, 1.0, normal).ok(),
                    "Premature sparse curvature capacity limit");
        }
        require(out.addIsotropicCurvature(0, 1.0).code == ErrorCode::ResourceLimit &&
                out.addDerivativeCurvature(1, 1.0, normal).code == ErrorCode::ResourceLimit,
                "Sparse curvature capacity exceeded");

        BSplineBasis<QuinticSpline2D> basis;
        DenseModel model;
        Eigen::VectorXd x, g;
        double cost;
        const auto input = makeInput<2>(3, 0, true);
        require(!basis.assembleCapturedModel(model) && basis.prepare(input).ok() &&
                basis.fitFromWaypoints(input.waypoints, 6.0, x).ok() && !basis.assembleCapturedModel(model),
                "Assembly without a capture");
        int per_node = 4;
        const auto fill = [&](const auto &, const auto &, auto &output)
        {
            for (int i = 0; i < per_node; ++i)
            {
                if (const auto status = output.addIsotropicCurvature(i % 4, 1.0); !status)
                {
                    return status;
                }
            }
            return Status::success();
        };
        require(basis.evaluateCapture(x, fill, cost, g).ok() && basis.assembleCapturedModel(model).ok(),
                "Capture at reserved capacity failed");
        per_node = 5;
        Eigen::internal::set_is_malloc_allowed(false);
        allocation_test::begin();
        const auto overflow = basis.evaluateCapture(x, fill, cost, g);
        const auto allocations = allocation_test::end();
        Eigen::internal::set_is_malloc_allowed(true);
        require(overflow.code == ErrorCode::ResourceLimit && allocations == 0 && std::isinf(cost) && g.isZero() &&
                !basis.assembleCapturedModel(model), "Overflow published a partial model or allocated");
        require(basis.evaluateWithModel(x, fill, cost, g, model).ok(), "Capture limit restricted direct assembly");

        // 容量跨节点共享，启用时应与直接组装逐项相同。
        BSplineOptions options;
        DenseModel direct;
        for (int budget : {4, 5, 7})
        {
            per_node = budget;
            options.capture.terms_per_node = budget;
            const auto storage = basis.storageRequirements(3, options);
            require(storage && storage.value().isValid() && storage.value().node_count == 25 &&
                        storage.value().capture_capacity == 25U * budget,
                    "Wrong capture budget");
            require(basis.prepare(input, options).ok() &&
                        basis.evaluateWithModel(x, fill, cost, g, direct).ok(),
                    "Prepare capture budget");
            allocation_test::begin();
            Eigen::internal::set_is_malloc_allowed(false);
            const auto capture_status = basis.evaluateCapture(x, fill, cost, g);
            const auto replay_status = basis.assembleCapturedModel(model);
            Eigen::internal::set_is_malloc_allowed(true);
            require(allocation_test::end() == 0 && capture_status.ok() && replay_status.ok() &&
                        direct.h == model.h,
                    "Configured capture changed model or allocated");
        }
        options.capture.terms_per_node = std::numeric_limits<std::size_t>::max();
        require(basis.storageRequirements(3, options).status().code == ErrorCode::ResourceLimit &&
                    !basis.prepare(input, options),
                "Capture size overflow");
        options.capture.enabled = false;
        const auto disabled = basis.storageRequirements(3, options);
        require(disabled && disabled.value().capture_bytes == 0 && disabled.value().capture_capacity == 0 &&
                    basis.prepare(input, options).ok() && basis.evaluate(x, g, fill).ok() &&
                    basis.evaluateWithModel(x, fill, cost, g, model).ok() &&
                    basis.evaluateCapture(x, fill, cost, g).code == ErrorCode::InvalidState &&
                    std::isinf(cost) && g.isZero() && !basis.assembleCapturedModel(model),
                "Disabled capture");
        require(basis.prepare(input).ok(), "Restore default capture");
        const auto reject = [](const auto &, const auto &, auto &)
        {
            return Status{ErrorCode::InvalidState, "Rejected capture"};
        };
        require(basis.evaluateCapture(x, nullptr, cost, g).ok() && !basis.evaluateCapture(x, reject, cost, g) &&
                !basis.assembleCapturedModel(model), "Failed callback preserved stale capture");
        require(basis.evaluateCapture(x, nullptr, cost, g).ok() && basis.prepare(input).ok() &&
                !basis.assembleCapturedModel(model), "Repreparation preserved stale capture");
    }

    /** @brief 检查物理时长写入、未加权能量、求积访问和时间度量。 */
    void checkPhysicalTime()
    {
        using Basis = BSplineBasis<QuinticSpline2D>;
        Basis basis;
        BSplineOptions options;
        options.energy_weight = 0;
        options.min_segment_duration = 0.25;
        auto input = makeInput<2>(3, 1, true);
        input.boundary.end.j.setConstant(std::numeric_limits<double>::infinity());
        QuinticSpline2D spline;
        Eigen::VectorXd variables, gradient;
        require(!basis.setTimeScale(variables, 1) && spline.update(input).ok() &&
                    basis.prepare(input, options).ok() && basis.fitFromSpline(spline, variables).ok(),
                "Fixed basis");
        const auto fixed = variables;
        require(!basis.optimizesTime() && !basis.setTotalDuration(variables, 8) && variables == fixed,
                "Fixed time modified");
        options.optimize_time = true;
        require(basis.prepare(input, options).ok() && basis.fitFromSpline(spline, variables).ok() &&
                    basis.optimizesTime(),
                "Time fit");
        const auto initial = variables;
        const auto &ratios = basis.knotRatios();
        close(basis.minimumTimeScale(),
              options.min_segment_duration / *std::min_element(ratios.begin(), ratios.end()), 1e-14,
              "Time floor");
        require(!basis.setTimeScale(variables, basis.minimumTimeScale()) &&
                    !basis.scaleDuration(variables, -1) &&
                    !basis.setTotalDuration(variables, std::numeric_limits<double>::infinity()) &&
                    variables == initial,
                "Rejected duration changed decision");
        Eigen::VectorXd wrong;
        require(!basis.setTimeScale(wrong, 2), "Accepted incorrect dimension");

        // 零权重下仍应能访问物理能量，且不必重建样条。
        DenseModel model;
        model.reset(variables.size() - 1, basis.halfBandwidth(), 1);
        double measure = 0;
        int visits = 0;
        auto visitor = [&](const BSplineSampleInfo &info, const Basis::State &state)
        {
            require(info.node_index == visits++ && state.allFinite(), "Invalid sample");
            measure += info.weight;
        };
        auto callback = nullptr;
        gradient.resize(variables.size());
        Eigen::internal::set_is_malloc_allowed(false);
        allocation_test::begin();
        const auto energy = basis.energy(variables);
        const auto visited = basis.visitQuadrature(variables, visitor);
        const auto evaluated = basis.evaluate(variables, gradient, callback);
        const auto metric = basis.addDurationMetric(variables, 2, model);
        const auto total = basis.setTotalDuration(variables, 9);
        const auto scaled = basis.scaleDuration(variables, 0.5);
        const auto allocations = allocation_test::end();
        Eigen::internal::set_is_malloc_allowed(true);
        require(!allocations && energy && visited.ok() && evaluated && evaluated.cost == 0 &&
                    gradient.isZero() && metric.ok() && total.ok() && scaled.ok() &&
                    visits == basis.quadratureNodeCount(),
                "Read-only access");
        close(energy.value(), spline.energy(), 1e-10, "Unweighted energy");
        close(measure, spline.duration(), 1e-13, "Quadrature duration");
        close(model.h(model.band, model.band),
              2 * measure * std::pow(basis.timeScaleDerivative(initial) / basis.timeScale(initial), 2), 1e-13,
              "Duration metric");
        close(basis.totalDuration(variables), 4.5, 1e-13, "Scaled physical time");
        require(variables.head(model.band) == initial.head(model.band) &&
                    checkGradients(basis, variables, callback),
                "Time write changed free controls");
        require(!basis.visitQuadrature(variables, [](const auto &, const auto &)
        { return Status{ErrorCode::InvalidInput, "Stop"}; }),
                "Visitor error lost");
    }

    void checkContracts()
    {
        BSplineBasis<QuinticSpline2D> basis;
        Eigen::VectorXd x, g;
        double f = 0.0;
        require(basis.evaluate(x, nullptr, f, g).code == ErrorCode::NotPrepared, "Unprepared evaluation");
        SplineInput<2> empty;
        require(basis.prepare(empty).code == ErrorCode::InvalidInput, "Empty durations accepted");
        auto input = makeInput<2>(3, 0, false);
        const Eigen::Vector2d start = input.waypoints.row(0);
        const Eigen::Vector2d end = input.waypoints.row(3);
        BSplineOptions options;
        const auto prepare = [&] { return basis.prepare(3, start, end, 6.0, {}, options); };
        options.ratios = {1, 1};
        require(prepare().code == ErrorCode::DimensionMismatch, "Short ratios accepted");
        for (double bad : {0.0, -1.0, std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity()})
        {
            options.ratios = {1, bad, 1};
            require(prepare().code == ErrorCode::InvalidInput, "Invalid ratios accepted");
        }
        options.ratios.clear();
        options.integration_steps = 0;
        require(!prepare(), "Zero integration count accepted");
        options.integration_steps = std::numeric_limits<int>::max();
        require(prepare().code == ErrorCode::ResourceLimit, "Node overflow accepted");
        options.integration_steps = 2;
        options.min_segment_duration = 2.0;
        require(!prepare(), "Duration floor ignored");
        options.min_segment_duration = 0.01;
        require(prepare().ok() && basis.knotRatios() == std::vector<double>(3, 1.0), "Default uniform knots");
        Eigen::MatrixXd wrong = Eigen::MatrixXd::Zero(4, 3);
        require(basis.fitFromWaypoints(wrong, 6.0, x).code == ErrorCode::DimensionMismatch, "Wrong dimension");
        require(!basis.fitFromWaypoints(input.waypoints, 5.0, x), "Fixed time changed");
        require(!basis.fitFromSpline(QuinticSpline2D{}, x), "Invalid source accepted");
        require(basis.evaluate(x, nullptr, f, g).code == ErrorCode::DimensionMismatch, "Wrong decision size");
        require(basis.fitFromWaypoints(input.waypoints, 6.0, x).ok(), "Uniform fit failed");
        const auto reject = [](const auto &, const auto &, auto &)
        {
            return Status{ErrorCode::InvalidState, "Callback rejected sample"};
        };
        const auto failure = basis.evaluate(x, reject, f, g);
        require(failure.code == ErrorCode::InvalidState && failure.index == 0 && std::isinf(f) && g.isZero(),
                "Callback failure lost");
        DenseModel model;
        const auto negative = [](const auto &, const auto &state, auto &out)
        {
            return out.addCurvature(-1.0, state);
        };
        require(!basis.evaluateWithModel(x, negative, f, g, model), "Negative curvature accepted");
        BSplineSampleOutput<2> output;
        for (int i = 0; i < output.kCapacity; ++i)
        {
            require(output.addCurvature(1.0, output.grad).ok(), "Premature capacity limit");
        }
        require(output.addCurvature(1.0, output.grad).code == ErrorCode::ResourceLimit, "Capacity exceeded");
        x(0) = std::numeric_limits<double>::quiet_NaN();
        require(!basis.evaluate(x, nullptr, f, g), "Nonfinite decision accepted");
        options.ratios = {2, 1, 3};
        require(prepare().ok(), "Nonuniform resampling preparation");
        QuinticSpline2D source, sampled;
        require(source.update(input).ok() && basis.fitFromSpline(source, x).ok() &&
                basis.exportSpline(x, sampled).ok(), "Nonmatching knot fit");
        for (int i = 1; i < 3; ++i)
        {
            const auto point = source.polynomial().evaluate(source.startTime() + sampled.breakpoints()[i]);
            require((sampled.waypoints().row(i).transpose() - point).norm() < 1e-12, "Wrong resampling time");
        }
        options.optimize_time = true;
        options.duration_weight = 0.3;
        options.min_segment_duration = 0.15;
        input = makeInput<2>(3, 0, true);
        require(basis.prepare(input, options).ok() && basis.fitFromWaypoints(input.waypoints, 2.4, x).ok(),
                "Short time fit");
        require(x(x.size() - 1) < 0.0 && basis.knotRatios()[1] == 0.5, "Explicit ratios or inverse time");
        close(basis.totalDuration(x), 2.4, 1e-12, "Short time round trip");
        checkEvaluations(basis, x, Penalty<2>{});
        x(x.size() - 1) = -100;
        std::vector<double> durations;
        require(basis.segmentDurations(x, durations).ok() && durations[1] > options.min_segment_duration,
                "Minimum physical duration violated");
        input.boundary.end.a(0) = std::numeric_limits<double>::infinity();
        require(!basis.prepare(input) && !basis.isPrepared(), "Invalid preparation retained state");
    }

}

int main()
{
    return spline_test::run("B-spline", []
    {
        checkContracts();
        checkPhysicalTime();
        checkCaptureContracts();
        for (bool moving : {false, true})
        {
            for (bool free_time : {false, true})
            {
                checkSparseCapture<QuinticSpline1D>(3, moving, free_time);
                checkSparseCapture<CubicSpline2D>(7, moving, free_time);
                checkSparseCapture<QuinticSpline3D>(9, moving, free_time);
                checkSparseCapture<SepticSpline3D>(1, moving, free_time);
                checkSparseCapture<SepticSpline3D>(12, moving, free_time);
            }
        }
        checkModel<CubicSpline2D>(1);
        checkModel<QuinticSpline2D>(7);
        checkModel<SepticSpline3D>(7);
        checkCase<QuinticSpline1D>(3, 1, true, true);
        checkFamily<CubicSpline2D>();
        checkFamily<CubicSpline3D>();
        checkFamily<QuinticSpline2D>();
        checkFamily<QuinticSpline3D>();
        checkFamily<SepticSpline2D>();
        checkFamily<SepticSpline3D>();
    });
}
