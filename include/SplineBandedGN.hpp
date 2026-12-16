/*
    MIT License

    Copyright (c) 2025 Deping Zhang (beiyuena@foxmail.com)

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
*/

/** @file SplineBandedGN.hpp
 * @brief Damped Gauss-Newton iterations with a banded block and a small dense border.
 */

#ifndef SPLINE_BANDED_GN_HPP
#define SPLINE_BANDED_GN_HPP

#include "SplineTrajectory.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

namespace SplineTrajectory
{
    /** @brief Symmetric matrix [A B^T; B D] with a lower band in A and dense tail D.
     * @note reset() sizes both the matrix and its independent factorization workspace.
     *       Entries accumulate until the next reset. Solving leaves the original matrix
     *       available for retries with different damping. All indices are zero-based.
     */
    class BandedArrowheadMatrix
    {
        // Keep the column-slice layout even when a caller configures row-major Eigen defaults.
        using Columns = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
        Columns band_, cross_, tail_;
        Columns lower_, border_, schur_;

        /** @brief Subtract a scaled disjoint column slice, with independent contiguous lanes. */
        static void subtractColumn(double *EIGEN_RESTRICT destination, const double *EIGEN_RESTRICT source,
                                   int count, double multiplier)
        {
            for (int i = 0; i < count; ++i)
            {
                destination[i] -= source[i] * multiplier;
            }
        }

        /** @brief Factor A and compute the lower-left Cholesky block B L^{-T}.
         * @note Distribute each new column over the overlapping lower slices of later
         *       columns. This preserves the subtraction order of every pivot.
         */
        template <int Tail>
        bool factorColumns(double damping)
        {
            const int m = bandDimension();
            const int b = halfBandwidth();
            const int p = tailDimension();
            const Eigen::Index stride = lower_.outerStride();
            lower_ = band_;
            border_ = cross_;
            for (int j = 0; j < m; ++j)
            {
                lower_.data()[j * stride] += damping;
            }
            for (int j = 0; j < m; ++j)
            {
                double *column = lower_.data() + j * stride;
                if (!(column[0] > 0.0) || !std::isfinite(column[0]))
                {
                    return false;
                }
                const double diagonal = std::sqrt(column[0]);
                column[0] = diagonal;
                const int count = std::min(b, m - 1 - j);
                for (int i = 1; i <= count; ++i)
                {
                    column[i] /= diagonal;
                }
                if constexpr (Tail == 1)
                {
                    border_.data()[j] /= diagonal;
                }
                else if constexpr (Tail == Eigen::Dynamic)
                {
                    double *border = border_.data() + Eigen::Index(j) * p;
                    for (int t = 0; t < p; ++t)
                    {
                        border[t] /= diagonal;
                    }
                }
                for (int i = 1; i <= count; ++i)
                {
                    const double value = column[i];
                    subtractColumn(column + i * stride, column + i, count - i + 1, value);
                    if constexpr (Tail == 1)
                    {
                        border_.data()[j + i] -= border_.data()[j] * value;
                    }
                    else if constexpr (Tail == Eigen::Dynamic)
                    {
                        const double *border = border_.data() + Eigen::Index(j) * p;
                        subtractColumn(border_.data() + Eigen::Index(j + i) * p, border, p, value);
                    }
                }
            }
            return true;
        }

        bool factorBand(double damping)
        {
            if (tailDimension() == 0)
            {
                return factorColumns<0>(damping);
            }
            if (tailDimension() == 1)
            {
                return factorColumns<1>(damping);
            }
            return factorColumns<Eigen::Dynamic>(damping);
        }

        /** @brief Form and factor the damped Schur complement one column at a time. */
        bool factorTail(double damping)
        {
            const int m = bandDimension();
            const int p = tailDimension();
            if (p == 1)
            {
                double pivot = tail_(0, 0) + damping;
                const double *row = border_.data();
                for (int k = 0; k < m; ++k)
                {
                    pivot -= row[k] * row[k];
                }
                if (!(pivot > 0.0) || !std::isfinite(pivot))
                {
                    return false;
                }
                schur_(0, 0) = std::sqrt(pivot);
                return true;
            }
            const Eigen::Index stride = p;
            for (int j = 0; j < p; ++j)
            {
                const Eigen::Index offset = j * stride + j;
                double *column = schur_.data() + offset;
                std::copy_n(tail_.data() + offset, p - j, column);
                column[0] += damping;
                for (int k = 0; k < m; ++k)
                {
                    const double *previous = border_.data() + k * stride + j;
                    subtractColumn(column, previous, p - j, previous[0]);
                }
                for (int k = 0; k < j; ++k)
                {
                    const double *previous = schur_.data() + k * stride + j;
                    subtractColumn(column, previous, p - j, previous[0]);
                }
                if (!(column[0] > 0.0) || !std::isfinite(column[0]))
                {
                    return false;
                }
                column[0] = std::sqrt(column[0]);
                for (int i = 1; i < p - j; ++i)
                {
                    column[i] /= column[0];
                }
            }
            return true;
        }

    public:
        /** @brief Clear all entries and reuse storage for matching dimensions.
         * @param band_dim Number m of leading variables, possibly zero.
         * @param half_bandwidth Number b of subdiagonals. A uses exactly (b+1)*m scalars.
         * @param tail_dim Number p of trailing variables, possibly zero.
         * @pre All dimensions are nonnegative and storage sizes are representable.
         */
        void reset(int band_dim, int half_bandwidth, int tail_dim)
        {
            assert(band_dim >= 0 && half_bandwidth >= 0 && tail_dim >= 0);
            const Eigen::Index rows = Eigen::Index(half_bandwidth) + 1;
            band_.setZero(rows, band_dim);
            cross_.setZero(tail_dim, band_dim);
            tail_.setZero(tail_dim, tail_dim);
            lower_.resize(rows, band_dim);
            border_.resize(tail_dim, band_dim);
            schur_.resize(tail_dim, tail_dim);
        }

        /** @brief Number of leading variables. */
        int bandDimension() const noexcept
        {
            return static_cast<int>(band_.cols());
        }

        /** @brief Number of stored subdiagonals. */
        int halfBandwidth() const noexcept
        {
            return static_cast<int>(std::max<Eigen::Index>(0, band_.rows() - 1));
        }

        /** @brief Number of trailing variables. */
        int tailDimension() const noexcept
        {
            return static_cast<int>(tail_.rows());
        }

        /** @brief Add one lower-triangle entry of A within the declared band. */
        void addBandLower(int row, int column, double value)
        {
            assert(column >= 0 && row >= column && row < bandDimension() && row - column <= halfBandwidth());
            band_(row - column, column) += value;
        }

        /** @brief Add B(t,i), using a tail-local row and a band-local column. */
        void addTailCross(int t, int i, double value)
        {
            cross_(t, i) += value;
        }

        /** @brief Add one lower-triangle entry of D, using tail-local indices. */
        void addTailLower(int row, int column, double value)
        {
            assert(row >= column);
            tail_(row, column) += value;
        }

        /** @brief Solve the system after adding separate nonnegative diagonal shifts.
         * @param rhs Right-hand side in band-then-tail order.
         * @param[out] step Resized on demand. May alias rhs.
         * @return False for incompatible sizes, nonfinite arithmetic or a nonpositive pivot.
         * @note For fixed tail size the factorization costs O(m (b+1)^2).
         */
        bool factorAndSolve(double band_damping, double tail_damping, const Eigen::VectorXd &rhs,
                            Eigen::VectorXd &step)
        {
            const int m = bandDimension();
            const int p = tailDimension();
            const int b = halfBandwidth();
            if (rhs.size() != Eigen::Index(m) + p || !detail::allFinite(rhs) ||
                !std::isfinite(band_damping) || band_damping < 0.0 ||
                !std::isfinite(tail_damping) || tail_damping < 0.0 ||
                !factorBand(band_damping) || !factorTail(tail_damping))
            {
                return false;
            }

            // Forward substitution updates each contiguous column below its pivot.
            step = rhs;
            double *values = step.data();
            double *tail = p > 0 ? values + m : nullptr;
            const Eigen::Index stride = lower_.outerStride();
            for (int j = 0; j < m; ++j)
            {
                const double *column = lower_.data() + j * stride;
                const double value = values[j] / column[0];
                values[j] = value;
                subtractColumn(values + j + 1, column + 1, std::min(b, m - 1 - j), value);
                if (p > 0)
                {
                    subtractColumn(tail, border_.data() + Eigen::Index(j) * p, p, value);
                }
            }
            for (int j = 0; j < p; ++j)
            {
                const double *column = schur_.data() + Eigen::Index(j) * p;
                tail[j] /= column[j];
                subtractColumn(tail + j + 1, column + j + 1, p - j - 1, tail[j]);
            }
            // Transposed solves read the same slices in ascending row order.
            for (int j = p - 1; j >= 0; --j)
            {
                const double *column = schur_.data() + Eigen::Index(j) * p;
                double value = tail[j];
                for (int i = j + 1; i < p; ++i)
                {
                    value -= column[i] * tail[i];
                }
                tail[j] = value / column[j];
            }
            for (int j = m - 1; j >= 0; --j)
            {
                const double *column = lower_.data() + j * stride;
                const int count = std::min(b, m - 1 - j);
                double value = values[j];
                for (int i = 1; i <= count; ++i)
                {
                    value -= column[i] * values[j + i];
                }
                if (p > 0)
                {
                    const double *border = border_.data() + Eigen::Index(j) * p;
                    for (int t = 0; t < p; ++t)
                    {
                        value -= border[t] * tail[t];
                    }
                }
                values[j] = value / column[0];
            }
            return detail::allFinite(step);
        }
    };

    /** @brief Iteration limits, diagonal shifts and convergence tolerances.
     * @note A zero history size disables the relative cost test. Both shifts are
     *       multiplied by the same adaptive factor, preserving their relative units.
     */
    struct BandedGNOptions
    {
        int max_iterations = 100;
        int max_damping_trials = 12;
        int max_line_search = 20;
        int history_size = 5;
        double gradient_tolerance = 1e-8;
        double relative_cost_tolerance = 1e-12;
        double band_damping = 1e-6;
        double tail_damping = 1e-6;
        double damping_growth = 10.0;
        double damping_shrink = 0.3;
        double armijo = 1e-4;
    };

    /** @brief Termination cause, including recoverable iteration limits. */
    enum class BandedGNStopReason
    {
        InvalidInput,
        GradientTolerance,
        RelativeCost,
        IterationLimit,
        EvaluationFailure,
        NoDescent
    };

    /** @brief Diagnostics at the last accepted point. Iterations count accepted steps. */
    struct BandedGNResult
    {
        BandedGNStopReason reason = BandedGNStopReason::InvalidInput;
        int iterations = 0;
        int evaluations = 0;
        double cost = std::numeric_limits<double>::infinity();
        double gradient_inf_norm = std::numeric_limits<double>::infinity();
    };

    /** @brief Exclusive reusable workspace for Levenberg-Marquardt steps and Armijo search. */
    class BandedGNSolver
    {
        BandedArrowheadMatrix model_;
        Eigen::VectorXd gradient_, step_, trial_, trial_gradient_;
        std::vector<double> history_;

        static bool validOptions(const BandedGNOptions &o)
        {
            return o.max_iterations >= 0 && o.max_damping_trials > 0 && o.max_line_search > 0 &&
                   o.history_size >= 0 && std::isfinite(o.gradient_tolerance) && o.gradient_tolerance >= 0.0 &&
                   std::isfinite(o.relative_cost_tolerance) && o.relative_cost_tolerance >= 0.0 &&
                   std::isfinite(o.band_damping) && o.band_damping > 0.0 &&
                   std::isfinite(o.tail_damping) && o.tail_damping > 0.0 &&
                   std::isfinite(o.damping_growth) && o.damping_growth > 1.0 &&
                   o.damping_shrink > 0.0 && o.damping_shrink < 1.0 && o.armijo > 0.0 && o.armijo < 1.0;
        }

        /** @brief Interpolate a quadratic through the origin value, slope and rejected trial. */
        static double backtrack(double alpha, double change, double slope)
        {
            const double denominator = 2.0 * (change - alpha * slope);
            if (!(denominator > 0.0) || !std::isfinite(denominator))
            {
                return 0.5 * alpha;
            }
            return alpha * std::clamp(-alpha * slope / denominator, 0.1, 0.5);
        }

    public:
        /** @brief Minimize a differentiable objective in band-then-tail coordinates.
         * @param[in,out] x Finite initial guess, overwritten only on accepted steps.
         * @param eval Callable (x, need_model, cost, gradient, model) returning Status.
         *       Reset and assemble the model when requested. Leave it unchanged on trials.
         *       After acceptance the next model call receives the accepted cost and gradient.
         *       An evaluator that captured trial curvature may then assemble only the model.
         *       NumericalFailure rejects a trial. Other errors propagate immediately.
         * @param opts Solver settings. A matching repeat solve reuses all storage.
         * @param[out] result Optional diagnostics. Check reason to distinguish convergence
         *       from an iteration limit, both of which return success.
         * @note The first model evaluation sizes the matrix workspace. With a fixed layout
         *       the iteration loop allocates nothing outside the user callback.
         */
        template <class EvalFn>
        Status solve(Eigen::VectorXd &x, EvalFn &&eval, const BandedGNOptions &opts = {},
                     BandedGNResult *result = nullptr)
        {
            BandedGNResult local;
            auto &report = result ? *result : local;
            report = {};
            if (!validOptions(opts) || !detail::allFinite(x))
            {
                return {ErrorCode::InvalidInput, "Invalid initial point or solver options"};
            }
            gradient_.resize(x.size());
            step_.resize(x.size());
            trial_.resize(x.size());
            trial_gradient_.resize(x.size());
            history_.resize(opts.history_size);
            double damping = 1.0;
            for (;;)
            {
                ++report.evaluations;
                report.reason = BandedGNStopReason::EvaluationFailure;
                const Status status = eval(x, true, report.cost, gradient_, model_);
                if (!status)
                {
                    return status;
                }
                if (gradient_.size() != x.size() ||
                    Eigen::Index(model_.bandDimension()) + model_.tailDimension() != x.size())
                {
                    return {ErrorCode::DimensionMismatch, "Incompatible gradient or model size"};
                }
                if (!std::isfinite(report.cost) || !detail::allFinite(gradient_))
                {
                    return {ErrorCode::NumericalFailure, "Nonfinite objective or gradient"};
                }
                report.gradient_inf_norm = x.size() ? gradient_.lpNorm<Eigen::Infinity>() : 0.0;
                if (report.gradient_inf_norm <= opts.gradient_tolerance)
                {
                    report.reason = BandedGNStopReason::GradientTolerance;
                    return Status::success();
                }
                if (opts.history_size > 0)
                {
                    double &past = history_[report.iterations % opts.history_size];
                    if (report.iterations >= opts.history_size &&
                        std::abs(past - report.cost) <= opts.relative_cost_tolerance *
                            std::max({1.0, std::abs(past), std::abs(report.cost)}))
                    {
                        report.reason = BandedGNStopReason::RelativeCost;
                        return Status::success();
                    }
                    past = report.cost;
                }
                if (report.iterations == opts.max_iterations)
                {
                    report.reason = BandedGNStopReason::IterationLimit;
                    return Status::success();
                }

                bool accepted = false;
                for (int attempt = 0; attempt < opts.max_damping_trials && !accepted; ++attempt)
                {
                    if (attempt > 0)
                    {
                        damping *= opts.damping_growth;
                    }
                    if (!model_.factorAndSolve(damping * opts.band_damping, damping * opts.tail_damping,
                                               gradient_, step_))
                    {
                        continue;
                    }
                    step_ = -step_;
                    const double slope = gradient_.dot(step_);
                    if (!(slope < 0.0) || !std::isfinite(slope))
                    {
                        continue;
                    }
                    double alpha = 1.0;
                    for (int search = 0; search < opts.max_line_search; ++search)
                    {
                        trial_ = x + alpha * step_;
                        double cost = std::numeric_limits<double>::infinity();
                        if (detail::allFinite(trial_))
                        {
                            ++report.evaluations;
                            const Status trial_status = eval(trial_, false, cost, trial_gradient_, model_);
                            if (!trial_status && trial_status.code != ErrorCode::NumericalFailure)
                            {
                                return trial_status;
                            }
                            if (trial_status && trial_gradient_.size() != x.size())
                            {
                                return {ErrorCode::DimensionMismatch, "Incompatible trial gradient size"};
                            }
                            if (trial_status && std::isfinite(cost) && detail::allFinite(trial_gradient_) &&
                                cost <= report.cost + opts.armijo * alpha * slope)
                            {
                                x.swap(trial_);
                                gradient_.swap(trial_gradient_);
                                report.cost = cost;
                                ++report.iterations;
                                damping = std::max(damping * opts.damping_shrink, 1e-12);
                                accepted = true;
                                break;
                            }
                        }
                        alpha = backtrack(alpha, cost - report.cost, slope);
                    }
                }
                if (!accepted)
                {
                    report.reason = BandedGNStopReason::NoDescent;
                    return {ErrorCode::NumericalFailure, "No acceptable damped descent step"};
                }
            }
        }
    };
} // namespace SplineTrajectory

#endif // SPLINE_BANDED_GN_HPP
