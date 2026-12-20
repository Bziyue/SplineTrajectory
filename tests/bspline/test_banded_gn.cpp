#include "SplineBandedGN.hpp"
#include "SplineBSpline.hpp"
#include "AllocationCounter.hpp"
#include "TestSupport.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace
{
    using namespace SplineTrajectory;
    using spline_test::require;

    /** @brief Populate a strictly diagonally dominant matrix in both storage formats. */
    void checkSolve(int m, int b, int p)
    {
        const int n = m + p;
        BandedArrowheadMatrix model;
        model.reset(m, b, p);
        Eigen::MatrixXd dense = Eigen::MatrixXd::Zero(n, n);
        Eigen::VectorXd rhs(n), step(n);
        for (int i = 0; i < n; ++i)
        {
            rhs(i) = std::sin(0.75 + i);
            for (int j = 0; j <= i; ++j)
            {
                if (i < m && i - j > b)
                {
                    continue;
                }
                const double value = i == j ? 2.0 : std::cos(i + 0.5 * j) / n;
                dense(i, j) = value;
                dense(j, i) = value;
                if (i < m)
                {
                    model.addBandLower(i, j, value);
                }
                else if (j < m)
                {
                    model.addTailCross(i - m, j, value);
                }
                else
                {
                    model.addTailLower(i - m, j - m, value);
                }
            }
        }
        for (double shift : {0.0, 0.1, 1.5})
        {
            Eigen::internal::set_is_malloc_allowed(false);
            allocation_test::begin();
            const bool solved = model.factorAndSolve(shift, 2 * shift, rhs, step);
            const auto allocations = allocation_test::end();
            Eigen::internal::set_is_malloc_allowed(true);
            require(solved && allocations == 0, "Banded solve failed or allocated");
            if (n == 0)
            {
                continue;
            }
            Eigen::MatrixXd damped = dense;
            damped.diagonal().head(m).array() += shift;
            damped.diagonal().tail(p).array() += 2 * shift;
            const Eigen::VectorXd expected = damped.ldlt().solve(rhs);
            require((expected - step).norm() / expected.norm() < 1e-12, "Dense LDLT mismatch");
        }
        Eigen::internal::set_is_malloc_allowed(false);
        model.reset(m, b, p);
        const bool singular = !model.factorAndSolve(0.0, 0.0, rhs, step);
        Eigen::internal::set_is_malloc_allowed(true);
        require(singular == (n > 0), "Incorrect empty or singular solve");
    }

    void checkMatrix()
    {
        for (int m : {0, 1, 7, 64})
        {
            for (int p : {0, 1, 3})
            {
                for (int width : {0, 1, 4, 63})
                {
                    checkSolve(m, width, p);
                }
            }
        }
        BandedArrowheadMatrix model;
        Eigen::VectorXd rhs = Eigen::VectorXd::Ones(2);
        Eigen::VectorXd step;
        model.reset(1, 0, 1);
        model.addBandLower(0, 0, 1.0);
        model.addTailLower(0, 0, 1.0);
        model.addTailCross(0, 0, 2.0);
        require(!model.factorAndSolve(0, 0, rhs, step), "Indefinite Schur complement accepted");
        require(model.factorAndSolve(2, 2, rhs, step), "Shifted retry failed");
        model.addBandLower(0, 0, -2.0);
        require(!model.factorAndSolve(0, 0, rhs, step), "Negative band pivot accepted");
        model.addBandLower(0, 0, 2.0);
        model.addTailCross(0, 0, std::numeric_limits<double>::infinity());
        require(!model.factorAndSolve(2, 2, rhs, step), "Nonfinite coupling accepted");
        model.reset(2, 1, 0);
        rhs(0) = std::numeric_limits<double>::quiet_NaN();
        require(!model.factorAndSolve(1, 1, rhs, step), "Nonfinite RHS accepted");
        require(!model.factorAndSolve(1, 1, Eigen::VectorXd::Zero(3), step), "Wrong RHS size accepted");
    }

    /** @brief Warm the entire solver, then guard a complete repeat including model resets. */
    template <class Eval>
    BandedGNResult solveNoMalloc(Eigen::VectorXd &x, Eval &eval)
    {
        BandedGNSolver solver;
        BandedGNOptions options;
        options.gradient_tolerance = 1e-10;
        options.history_size = 0;
        BandedGNResult result;
        const Eigen::VectorXd initial = x;
        require(solver.solve(x, eval, options, &result).ok(), "Solver warm-up failed");
        x = initial;
        Eigen::internal::set_is_malloc_allowed(false);
        allocation_test::begin();
        const Status status = solver.solve(x, eval, options, &result);
        const auto allocations = allocation_test::end();
        Eigen::internal::set_is_malloc_allowed(true);
        require(status.ok() && allocations == 0, "Solver failed or allocated");
        require(result.reason == BandedGNStopReason::GradientTolerance &&
                result.gradient_inf_norm <= options.gradient_tolerance && result.iterations > 0,
                "Solver did not converge to gradient tolerance");
        return result;
    }

    /** @brief Each accepted trial supplies the next model without a second sampling pass. */
    void checkCapturedSolve()
    {
        SplineInput<2> input;
        input.durations = {1.0, 1.3, 1.2, 1.5};
        input.waypoints.resize(5, 2);
        input.waypoints << 0, 0, 1, 0.8, 2, -0.3, 3, 0.5, 4, 0;
        input.boundary.start.v.x() = 0.2;
        BSplineBasis<QuinticSpline2D> basis;
        Eigen::VectorXd x;
        require(basis.prepare(input).ok() && basis.fitFromWaypoints(input.waypoints, 5.0, x).ok(),
                "Capture solver preparation");
        int queries = 0;
        const auto sample = [&](const BSplineSampleInfo &, const BSplineState<2> &state,
                                BSplineSampleOutput<2> &out)
        {
            ++queries;
            out.cost = 0.5 * state.row(0).squaredNorm();
            out.grad.row(0) = state.row(0);
            return out.addIsotropicCurvature(0, 1.0);
        };
        AdaptiveDampingOptions regularization;
        regularization.minimum = 1e-8;
        regularization.initial = regularization.minimum;
        auto objective = makeCapturedBandedObjective(basis, sample, AdaptiveDiagonalDamping(regularization));
        BandedGNSolver solver;
        BandedGNOptions options;
        options.gradient_tolerance = 1e-10;
        options.history_size = 0;
        BandedGNResult result;
        const Eigen::VectorXd initial = x;
        require(solver.solveStaged(x, objective, options, result).ok(), "Staged warm-up");
        x = initial;
        queries = 0;
        Eigen::internal::set_is_malloc_allowed(false);
        allocation_test::begin();
        const auto status = solver.solveStaged(x, objective, options, result);
        const auto allocations = allocation_test::end();
        Eigen::internal::set_is_malloc_allowed(true);
        require(status.ok() && result.converged() && result.iterations > 0 && allocations == 0,
                "Staged reuse");
        require(result.initial_cost && *result.initial_cost > result.cost &&
                    result.objective_evaluations == result.line_search_trials + 1 &&
                    static_cast<std::size_t>(queries) ==
                        result.objective_evaluations * basis.quadratureNodeCount() &&
                    result.model_assemblies == static_cast<std::size_t>(result.iterations + 1),
                "Accepted points triggered repeated sampling");
        Eigen::VectorXd gradient;
        double cost;
        require(basis.evaluate(x, sample, cost, gradient).ok() && cost == result.cost &&
                gradient.lpNorm<Eigen::Infinity>() == result.gradient_inf_norm, "Stale accepted value or gradient");
    }

    void checkNonlinear()
    {
        constexpr int n = 17;
        auto eval = [](const Eigen::VectorXd &x, bool build, double &cost, Eigen::VectorXd &g,
                       BandedArrowheadMatrix &model)
        {
            if (build)
            {
                model.reset(n, 1, 0);
            }
            g.setZero();
            cost = 0.0;
            for (int i = 0; i < n; ++i)
            {
                const double residual = x(i) * x(i) - 1;
                cost += 0.5 * residual * residual;
                g(i) += 2 * x(i) * residual;
                if (build)
                {
                    model.addBandLower(i, i, 4 * x(i) * x(i));
                }
                if (i == 0)
                {
                    continue;
                }
                const double difference = x(i) - x(i - 1);
                cost += 0.5 * difference * difference;
                g(i) += difference;
                g(i - 1) -= difference;
                if (build)
                {
                    model.addBandLower(i, i, 1);
                    model.addBandLower(i - 1, i - 1, 1);
                    model.addBandLower(i, i - 1, -1);
                }
            }
            return Status::success();
        };
        Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(n, 0.01, 0.2);
        const auto result = solveNoMalloc(x, eval);
        require(result.cost < 1e-19 && (x.array() - 1).abs().maxCoeff() < 1e-10, "Wrong nonlinear solution");
        require(result.line_search_trials > static_cast<std::size_t>(result.iterations),
                "Backtracking was not exercised");
    }

    /** @brief 第一次方向搜索耗尽，第二次方向再回溯一次，验证模型与接受步归属。 */
    struct RetryObjective
    {
        int trials = 0;
        AcceptedStepInfo accepted{};
        bool exhaust_capture = false;

        /** @brief 构造一维单位模型并重置试探记录。
         * @param point 初值。
         * @param[out] cost 二次目标值。
         * @param[out] gradient 一阶导数。
         * @param[out] model 单位模型。
         * @return 成功。
         */
        Status linearizeInitial(const Eigen::VectorXd &point, double &cost, Eigen::VectorXd &gradient,
                                BandedArrowheadMatrix &model)
        {
            trials = 0;
            cost = point.squaredNorm() / 2;
            gradient = point;
            model.reset(1, 0, 0);
            model.addBandLower(0, 0, 1);
            return {};
        }

        /** @brief 数值失败应当回溯，资源错误应立即退出。
         * @param point 试探点。
         * @param[out] cost 二次代价。
         * @param[out] gradient 一阶导数。
         * @return 前三次试探数值失败，或显式资源错误。
         */
        Status evaluateTrial(const Eigen::VectorXd &point, double &cost, Eigen::VectorXd &gradient)
        {
            ++trials;
            if (exhaust_capture)
            {
                return {ErrorCode::ResourceLimit, "Capture exhausted"};
            }
            if (trials <= 3)
            {
                cost = -100;
                gradient.setConstant(100);
                return {ErrorCode::NumericalFailure, "Reject"};
            }
            cost = point.squaredNorm() / 2;
            gradient = point;
            return {};
        }

        /** @brief 保存本轮接受步，单位模型无需修改。
         * @param point 接受点。
         * @param step 方向与位移。
         * @param[in,out] model 单位模型。
         * @return 成功。
         */
        Status linearizeAccepted(const Eigen::VectorXd &point, const AcceptedStepInfo &step,
                                 BandedArrowheadMatrix &model)
        {
            require(model.bandDimension() == 1 && point[0] == 0.875, "Rejected trial corrupted model");
            accepted = step;
            return {};
        }
    };

    /** @brief 验证重试、提前终止、统计复位及可配置对角正则。 */
    void checkStagedRetry()
    {
        BandedGNSolver solver;
        BandedGNOptions options;
        options.max_iterations = 1;
        options.max_line_search = 2;
        options.band_damping = 1;
        options.damping_growth = 3;
        RetryObjective objective;
        BandedGNResult report;
        Eigen::VectorXd point = Eigen::VectorXd::Ones(1);
        require(solver.solveStaged(point, objective, options, report).ok() && !report.converged() &&
                    report.reason == BandedGNStopReason::IterationLimit && report.iterations == 1 &&
                    report.damping_retries == 1 && report.line_search_trials == 4 &&
                    report.model_assemblies == 2 && report.objective_evaluations == 5 &&
                    report.initial_cost == 0.5 && report.gradient_inf_norm == point[0],
                "Wrong staged accounting");
        const auto &step = objective.accepted;
        require(step.iteration == 1 && step.damping_attempt == 1 && step.line_search_steps == 2 &&
                    step.step_fraction == 0.5 && step.full_step_norm == 0.25 &&
                    step.actual_step_norm == 0.125 && step.directional_derivative == -0.25 &&
                    step.linear_predicted_reduction == 0.125 && step.previous_cost == 0.5 &&
                    step.accepted_cost == report.cost,
                "Wrong accepted direction");

        // 资源错误不重试，下次求解重新开始统计。
        objective.exhaust_capture = true;
        point.setOnes();
        require(solver.solveStaged(point, objective, options, report).code == ErrorCode::ResourceLimit &&
                    report.objective_evaluations == 2 && report.model_assemblies == 1 &&
                    report.damping_retries == 0 && point[0] == 1 && report.cost == 0.5,
                "Staged failure modified accepted point");
        point.setZero();
        require(solver.solveStaged(point, objective, options, report).ok() && report.converged() &&
                    report.objective_evaluations == 1 && !report.line_search_trials,
                "Immediate convergence");

        AdaptiveDampingOptions policy;
        policy.minimum = 0.25;
        policy.maximum = 4;
        policy.full_step_fraction = 0.5;
        AdaptiveDiagonalDamping damping(policy);
        damping.accepted(step);
        require(damping.value() == 0.5, "Strong progress");
        auto short_step = step;
        short_step.step_fraction = 0.1;
        damping.accepted(short_step);
        require(damping.value() == 2, "Short step");
        short_step.step_fraction = 0.75;
        short_step.accepted_cost = short_step.previous_cost;
        damping.accepted(short_step);
        damping.accepted(short_step);
        require(damping.value() == 4, "Weak gain clamp");
        damping.reset();
        policy.minimum = 2;
        require(damping.value() == 1 && !policy.isValid(), "Damping reset and validation");
    }

    void checkStopping()
    {
        Eigen::VectorXd x = Eigen::VectorXd::Ones(1);
        BandedGNSolver solver;
        BandedGNOptions options;
        BandedGNResult result;
        auto eval = [](const Eigen::VectorXd &v, bool build, double &f, Eigen::VectorXd &g,
                       BandedArrowheadMatrix &model)
        {
            f = 0.5 * v.squaredNorm();
            g = v;
            if (build)
            {
                model.reset(0, 0, 1);
                model.addTailLower(0, 0, -1.0);
            }
            return Status::success();
        };
        options.max_damping_trials = 1;
        require(!solver.solve(x, eval, options, &result) && result.reason == BandedGNStopReason::NoDescent &&
                x(0) == 1, "Unexpected acceptance after factor failure");
        options.max_damping_trials = 12;
        options.history_size = 1;
        options.relative_cost_tolerance = 0.99;
        require(solver.solve(x, eval, options, &result).ok() && result.reason == BandedGNStopReason::RelativeCost &&
                result.iterations == 1 && x(0) < 1, "Damping retry or history stop failed");
        options.max_iterations = 0;
        require(solver.solve(x, eval, options, &result).ok() && result.reason == BandedGNStopReason::IterationLimit,
                "Iteration limit ignored");
        options.armijo = 2;
        require(solver.solve(x, eval, options).code == ErrorCode::InvalidInput, "Invalid Armijo parameter");
        const auto reject = [](const auto &, bool, double &, auto &, auto &)
        {
            return Status{ErrorCode::InvalidState, "Invalid model"};
        };
        require(solver.solve(x, reject, {}, &result).code == ErrorCode::InvalidState &&
                result.reason == BandedGNStopReason::EvaluationFailure, "Evaluation error lost");
    }

    /** @brief A known feasible arch over a ball, with tracking, speed and obstacle residuals.
     * @note The reference is sampled independently from the interpolation spline.
     *       Its trajectory has zero residual in every term, including the free-time term.
     */
    template <class Spline>
    void checkTrajectory(bool moving)
    {
        constexpr int dim = Spline::kDimension;
        constexpr int n = 6;
        using State = BSplineState<dim>;
        using Row = typename Spline::RowVector;
        SplineInput<dim> input;
        input.durations = {1.3, 1.5, 1.2, 1.2, 1.5, 1.3};
        input.waypoints.setZero(n + 1, dim);
        for (int i = 0; i <= n; ++i)
        {
            input.waypoints(i, 0) = i - 3.0;
            input.waypoints(i, 1) = 0.2 * i * (n - i);
            if constexpr (dim == 3)
            {
                input.waypoints(i, 2) = 0.1 * std::sin(i);
            }
        }
        if (moving)
        {
            input.boundary.start.v.setConstant(0.18);
            input.boundary.end.v.setConstant(-0.12);
            input.boundary.start.a.setConstant(0.05);
            input.boundary.end.a.setConstant(0.08);
            input.boundary.start.j.setConstant(0.02);
            input.boundary.end.j.setConstant(-0.03);
        }
        Spline reference;
        BSplineOptions options;
        options.energy_weight = 0.0;
        options.optimize_time = true;
        options.integration_steps = 5;
        options.min_segment_duration = 0.2;
        BSplineBasis<Spline> basis;
        require(reference.update(input).ok() && basis.prepare(input, options).ok(), "Trajectory preparation");
        Eigen::VectorXd target, x;
        require(basis.fitFromSpline(reference, target).ok(), "Reference fit");
        input.waypoints.col(1).setZero();
        require(basis.fitFromWaypoints(input.waypoints, 5.0, x).ok(), "Initial fit");
        const int count = basis.quadratureNodeCount();
        SplineVector<State> targets(count);
        std::vector<double> times(count);
        double speed_limit2 = 0.0;
        for (int i = 0; i < count; ++i)
        {
            const int piece = std::min(n - 1, i / options.integration_steps);
            const double local = input.durations[piece] * (i - piece * options.integration_steps) /
                                 options.integration_steps;
            times[i] = reference.breakpoints()[piece] + local;
            for (int r = 0; r < 3; ++r)
            {
                targets[i].row(r) = reference.polynomial()[piece].evaluateLocal(local, r).transpose();
            }
            speed_limit2 = std::max(speed_limit2, targets[i].row(1).squaredNorm() + 0.05);
            require(targets[i].row(0).norm() > 1.0, "Infeasible obstacle reference");
        }
        int collisions = 0;
        int overspeed = 0;
        const auto sample = [&](const BSplineSampleInfo &info, const State &state, BSplineSampleOutput<dim> &out)
        {
            // Least squares in physical position, velocity, acceleration and time.
            const int index = info.node_index;
            const double time_error = info.trajectory_time - times[index];
            out.cost = 0.5 * time_error * time_error;
            out.trajectory_time = time_error;
            State jacobian = State::Zero();
            if (const auto status = out.addCurvature(1.0, jacobian, 1.0); !status)
            {
                return status;
            }
            for (int r = 0; r < 3; ++r)
            {
                const double weight = r == 0 ? 1.0 : 0.2;
                const Row residual = state.row(r) - targets[index].row(r);
                out.cost += 0.5 * weight * residual.squaredNorm();
                out.grad.row(r) = weight * residual;
                for (int d = 0; d < dim; ++d)
                {
                    jacobian(r, d) = 1;
                    const Status status = out.addCurvature(weight, jacobian);
                    if (!status)
                    {
                        return status;
                    }
                    jacobian(r, d) = 0;
                }
            }
            const double penetration = 1.0 - state.row(0).squaredNorm();
            if (penetration > 0.0)
            {
                ++collisions;
                jacobian.row(0) = -2 * state.row(0);
                out.cost += penetration * penetration;
                out.grad += 2 * penetration * jacobian;
                if (const auto status = out.addCurvature(2, jacobian); !status)
                {
                    return status;
                }
                jacobian.setZero();
            }
            const double excess = state.row(1).squaredNorm() - speed_limit2;
            if (excess > 0.0)
            {
                ++overspeed;
                jacobian.row(1) = 2 * state.row(1);
                out.cost += 0.5 * excess * excess;
                out.grad += excess * jacobian;
                return out.addCurvature(1, jacobian);
            }
            return Status::success();
        };
        auto eval = [&](const Eigen::VectorXd &v, bool build, double &cost, Eigen::VectorXd &gradient,
                        BandedArrowheadMatrix &model)
        {
            if (build)
            {
                return basis.evaluateWithModel(v, sample, cost, gradient, model);
            }
            return basis.evaluate(v, sample, cost, gradient);
        };
        const auto result = solveNoMalloc(x, eval);
        require(collisions > 0 && overspeed > 0, "Inactive obstacle or speed constraint");
        require(result.cost < 1e-18 && (x - target).lpNorm<Eigen::Infinity>() < 1e-8, "Trajectory residual");
        collisions = 0;
        overspeed = 0;
        Eigen::VectorXd gradient;
        double cost;
        require(basis.evaluate(x, sample, cost, gradient).ok() && collisions == 0 && overspeed == 0 &&
                gradient.lpNorm<Eigen::Infinity>() <= 1e-10, "Final trajectory constraints");
    }
}

int main()
{
    return spline_test::run("Banded Gauss-Newton", []
    {
        checkMatrix();
        checkNonlinear();
        checkCapturedSolve();
        checkStopping();
        checkStagedRetry();
        for (bool moving : {false, true})
        {
            checkTrajectory<CubicSpline2D>(moving);
            checkTrajectory<CubicSpline3D>(moving);
            checkTrajectory<QuinticSpline2D>(moving);
            checkTrajectory<QuinticSpline3D>(moving);
            checkTrajectory<SepticSpline2D>(moving);
            checkTrajectory<SepticSpline3D>(moving);
        }
    });
}
