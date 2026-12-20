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
#include <type_traits>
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

    /** @brief 已接受方向的统计，迭代及线搜索次数从一开始，阻尼尝试从零开始。 */
    struct AcceptedStepInfo
    {
        int iteration = 0;
        int damping_attempt = 0;
        int line_search_steps = 0;
        double previous_cost = 0;
        double accepted_cost = 0;
        double step_fraction = 0;
        double full_step_norm = 0;
        double actual_step_norm = 0;
        double directional_derivative = 0;
        double linear_predicted_reduction = 0;
    };

    /** @brief 按一阶预测改善率和回溯比例调整对角正则，默认保持单位正则。 */
    struct AdaptiveDampingOptions
    {
        double initial = 1;
        double minimum = 1;
        double maximum = 1;
        double short_step_fraction = 0.25;
        double full_step_fraction = 1;
        double weak_gain = 0.25;
        double strong_gain = 0.75;
        double rapid_growth = 4;
        double mild_growth = 2;
        double decay = 0.5;

        /** @brief 检查正则范围、阈值顺序与乘法因子。
         * @return 参数均有限且满足区间约束时为真。
         */
        bool isValid() const noexcept
        {
            return minimum > 0 && minimum <= initial && initial <= maximum && std::isfinite(maximum) &&
                   short_step_fraction >= 0 && short_step_fraction < full_step_fraction &&
                   full_step_fraction <= 1 && weak_gain >= 0 && weak_gain < strong_gain &&
                   std::isfinite(strong_gain) && mild_growth >= 1 && rapid_growth >= mild_growth &&
                   std::isfinite(rapid_growth) && decay > 0 && decay <= 1;
        }
    };

    /** @brief 仅接受步推进正则状态，独立于分解失败时的阻尼重试。 */
    class AdaptiveDiagonalDamping
    {
        AdaptiveDampingOptions options_;
        double value_;

    public:
        /** @brief 按值持有配置。
         * @param options 调用方指定的正则策略。
         */
        explicit AdaptiveDiagonalDamping(AdaptiveDampingOptions options)
            : options_(options), value_(options.initial)
        {
        }

        /** @brief 在每次独立求解开始时还原初始正则。 */
        void reset() noexcept
        {
            value_ = options_.initial;
        }

        /** @brief 根据已接受步的一阶预测改善率调整正则并截断。
         * @param step 求解器提供的当前方向信息，要求配置有效。
         */
        void accepted(const AcceptedStepInfo &step) noexcept
        {
            assert(options_.isValid());
            const double gain =
                step.linear_predicted_reduction > 0
                    ? (step.previous_cost - step.accepted_cost) / step.linear_predicted_reduction
                    : 0;
            if (step.step_fraction < options_.short_step_fraction)
            {
                value_ *= options_.rapid_growth;
            }
            else if (gain < options_.weak_gain)
            {
                value_ *= options_.mild_growth;
            }
            else if (step.step_fraction >= options_.full_step_fraction && gain >= options_.strong_gain)
            {
                value_ *= options_.decay;
            }
            value_ = std::clamp(value_, options_.minimum, options_.maximum);
        }

        /** @brief 读取当前对角正则。
         * @return 模型坐标下的标量。
         */
        double value() const noexcept
        {
            return value_;
        }

        /** @brief 作为捕获适配器的策略，向所有对角元追加相同正则。
         * @param variables 当前模型坐标。
         * @param step 仅在回调中借用，初始组装为空。
         * @param[in,out] model 已组装的未正则化模型。
         * @return 配置或布局错误时失败，否则完成正则化。
         */
        Status operator()(const Eigen::VectorXd &variables, const AcceptedStepInfo *step,
                          BandedArrowheadMatrix &model)
        {
            if (!options_.isValid() ||
                variables.size() != Eigen::Index(model.bandDimension()) + model.tailDimension())
            {
                return {ErrorCode::InvalidInput, "Invalid regularization options or layout"};
            }
            if (step)
            {
                accepted(*step);
            }
            else
            {
                reset();
            }
            for (int i = 0; i < model.bandDimension(); ++i)
            {
                model.addBandLower(i, i, value_);
            }
            for (int i = 0; i < model.tailDimension(); ++i)
            {
                model.addTailLower(i, i, value_);
            }
            return {};
        }
    };

    /** @brief 借用参数化和节点代价，按值持有正则策略。三阶段必须串行执行。 */
    template <class Basis, class SampleCost, class Regularization>
    class CapturedBandedObjective
    {
        Basis &basis_;
        SampleCost &sample_;
        Regularization regularization_;

        /** @brief 对成功组装的模型应用可选策略。
         * @param variables 当前坐标。
         * @param step 仅在回调中借用，初始点为空。
         * @param[in,out] model 当前带状模型。
         * @return 策略状态，无策略时成功。
         */
        Status regularize(const Eigen::VectorXd &variables, const AcceptedStepInfo *step,
                          BandedArrowheadMatrix &model)
        {
            if constexpr (!std::is_same_v<Regularization, std::nullptr_t>)
            {
                return regularization_(variables, step, model);
            }
            return {};
        }

    public:
        /** @brief 构造同步适配器。
         * @param[in,out] basis 在适配器使用期间独占的已准备工作区。
         * @param[in,out] sample_cost 生命周期覆盖求解的节点目标。
         * @param regularization 按值保存的正则策略或 nullptr。
         */
        CapturedBandedObjective(Basis &basis, SampleCost &sample_cost, Regularization regularization)
            : basis_(basis), sample_(sample_cost), regularization_(std::move(regularization))
        {
        }

        /** @brief 一次求值并直接组装初始模型。
         * @param variables 初始坐标。
         * @param[out] cost 初始目标。
         * @param[out] gradient 初始梯度。
         * @param[out] model 初始模型。
         * @return 求值或正则化状态。
         */
        Status linearizeInitial(const Eigen::VectorXd &variables, double &cost, Eigen::VectorXd &gradient,
                                BandedArrowheadMatrix &model)
        {
            if (auto status = basis_.evaluateWithModel(variables, sample_, cost, gradient, model); !status)
            {
                return status;
            }
            return regularize(variables, nullptr, model);
        }

        /** @brief 仅求值并捕获，拒绝试探不改变模型。
         * @param variables 试探坐标。
         * @param[out] cost 试探代价。
         * @param[out] gradient 试探梯度。
         * @return 求值或捕获错误。
         */
        Status evaluateTrial(const Eigen::VectorXd &variables, double &cost, Eigen::VectorXd &gradient)
        {
            return basis_.evaluateCapture(variables, sample_, cost, gradient);
        }

        /** @brief 重放刚接受的捕获，不再调用采样目标。
         * @param variables 接受点。
         * @param step 当前接受信息。
         * @param[out] model 重放并正则化的模型。
         * @return 组装或正则化状态。
         */
        Status linearizeAccepted(const Eigen::VectorXd &variables, const AcceptedStepInfo &step,
                                 BandedArrowheadMatrix &model)
        {
            if (auto status = basis_.assembleCapturedModel(model); !status)
            {
                return status;
            }
            return regularize(variables, &step, model);
        }
    };

    /** @brief 为支持捕获的参数化构造三阶段目标。
     * @param[in,out] basis 借用至求解结束的独占工作区。
     * @param[in,out] sample_cost 借用至求解结束的节点回调。
     * @param regularization 可选的按值策略，签名为 (variables, step 指针, model) -> Status。
     * @return 无额外状态缓存的适配器。
     */
    template <class Basis, class SampleCost, class Regularization = std::nullptr_t>
    auto makeCapturedBandedObjective(Basis &basis, SampleCost &sample_cost,
                                     Regularization regularization = nullptr)
    {
        return CapturedBandedObjective<Basis, SampleCost, Regularization>(basis, sample_cost,
                                                                          std::move(regularization));
    }

    /** @brief Diagnostics at the last accepted point. Iterations count accepted steps. */
    struct BandedGNResult
    {
        BandedGNStopReason reason = BandedGNStopReason::InvalidInput;
        int iterations = 0;
        std::size_t objective_evaluations = 0;
        std::size_t model_assemblies = 0;
        std::size_t line_search_trials = 0;
        std::size_t damping_retries = 0;
        std::optional<double> initial_cost;
        double cost = std::numeric_limits<double>::infinity();
        double gradient_inf_norm = std::numeric_limits<double>::infinity();

        /** @brief 区分达到容差和耗尽预算。
         * @return 梯度或相对代价收敛时为真。
         */
        bool converged() const noexcept
        {
            return reason == BandedGNStopReason::GradientTolerance ||
                   reason == BandedGNStopReason::RelativeCost;
        }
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
        /** @brief 基础目标协议，每次模型请求都重新求值。
         * @param[in,out] x 有限初值，只在接受时写入。
         * @param[in,out] eval 同步调用 (x, need_model, cost, gradient, model)，试探时必须保持模型不变。
         * @param opts 求解选项。
         * @param[out] result 可空，调用方持有的本轮报告，函数不保留指针。
         * @return 达到容差或预算时成功，其他失败见状态及停止原因。
         */
        template <class EvalFn>
        Status solve(Eigen::VectorXd &x, EvalFn &&eval, const BandedGNOptions &opts = {},
                     BandedGNResult *result = nullptr)
        {
            BandedGNResult local;
            return run<false>(x, eval, opts, result ? *result : local);
        }

        /** @brief 初始建模、隔离试探和接受后重放的同步求解协议。
         * @param[in,out] variables 初值和最后接受点。
         * @param[in,out] objective 独占借用，提供 linearizeInitial、evaluateTrial、linearizeAccepted。
         * @param options 求解预算和容差。
         * @param[out] report 本轮目标调用和模型组装统计。
         * @return 达到容差或预算时成功，试探数值失败回溯，其他错误直接传播。
         */
        template <class Objective>
        Status solveStaged(Eigen::VectorXd &variables, Objective &objective, const BandedGNOptions &options,
                           BandedGNResult &report)
        {
            return run<true>(variables, objective, options, report);
        }

    private:
        /** @brief 在当前阻尼方向上做 Armijo 回溯，仅接受时交换工作缓冲。
         * @param[in,out] x 当前接受点。
         * @param[in,out] eval 同步目标，试探不改动模型。
         * @param opts 搜索预算及充分下降系数。
         * @param[in,out] report 本轮诊断。
         * @param attempt 从零开始的阻尼尝试号。
         * @param slope 方向导数。
         * @param[out] step 三阶段协议接受后传递的步长信息。
         * @return 接受返回真，需重求方向返回假，不可恢复的回调错误直接传播。
         */
        template <bool Staged, class Objective>
        StatusOr<bool> lineSearch(Eigen::VectorXd &x, Objective &eval, const BandedGNOptions &opts,
                                  BandedGNResult &report, int attempt, double slope, AcceptedStepInfo &step)
        {
            double alpha = 1.0;
            for (int search = 0; search < opts.max_line_search; ++search)
            {
                ++report.line_search_trials;
                trial_ = x + alpha * step_;
                double cost = std::numeric_limits<double>::infinity();
                if (!detail::allFinite(trial_))
                {
                    alpha = backtrack(alpha, cost, slope);
                    continue;
                }

                // 数值失败可以回溯，但错误回调写入的代价不能用于二次插值。
                ++report.objective_evaluations;
                Status status;
                if constexpr (Staged)
                {
                    status = eval.evaluateTrial(trial_, cost, trial_gradient_);
                }
                else
                {
                    status = eval(trial_, false, cost, trial_gradient_, model_);
                }
                if (!status && status.code != ErrorCode::NumericalFailure)
                {
                    return status;
                }
                if (status && trial_gradient_.size() != x.size())
                {
                    return Status{ErrorCode::DimensionMismatch, "Incompatible trial gradient size"};
                }
                if (!status || !std::isfinite(cost) || !detail::allFinite(trial_gradient_) ||
                    cost > report.cost + opts.armijo * alpha * slope)
                {
                    const double change =
                        status ? cost - report.cost : std::numeric_limits<double>::infinity();
                    alpha = backtrack(alpha, change, slope);
                    continue;
                }

                // 只测量本次重求的完整方向及实际位移，不沿用被拒绝方向的范数。
                if constexpr (Staged)
                {
                    step = {report.iterations + 1,
                            attempt,
                            search + 1,
                            report.cost,
                            cost,
                            alpha,
                            step_.stableNorm(),
                            (trial_ - x).stableNorm(),
                            slope,
                            -alpha * slope};
                }
                x.swap(trial_);
                gradient_.swap(trial_gradient_);
                report.cost = cost;
                report.gradient_inf_norm = gradient_.lpNorm<Eigen::Infinity>();
                ++report.iterations;
                return true;
            }
            return false;
        }

        /** @brief 共享迭代、回溯、接受和阻尼重试，匹配布局时复用存储。
         * @param[in,out] x 当前接受点。
         * @param[in,out] eval 基础或三阶段目标。
         * @param opts 有限预算与容差。
         * @param[out] report 本轮统计，组装与实际求值按调用次数计。
         * @return 求解或回调状态。
         */
        template <bool Staged, class Objective>
        Status run(Eigen::VectorXd &x, Objective &eval, const BandedGNOptions &opts, BandedGNResult &report)
        {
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
            AcceptedStepInfo step;
            // 每轮只在初始点或上轮接受点组装，重试始终复用同一个模型。
            for (;;)
            {
                ++report.model_assemblies;
                report.reason = BandedGNStopReason::EvaluationFailure;
                Status status;
                if constexpr (Staged)
                {
                    if (report.iterations == 0)
                    {
                        ++report.objective_evaluations;
                        status = eval.linearizeInitial(x, report.cost, gradient_, model_);
                    }
                    else
                    {
                        status = eval.linearizeAccepted(x, step, model_);
                    }
                }
                else
                {
                    ++report.objective_evaluations;
                    status = eval(x, true, report.cost, gradient_, model_);
                }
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
                // 只记录有效的初始点，停止条件始终使用已接受点。
                if (!report.initial_cost)
                {
                    report.initial_cost = report.cost;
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
                        std::abs(past - report.cost) <=
                            opts.relative_cost_tolerance *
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
                        ++report.damping_retries;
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
                    auto search = lineSearch<Staged>(x, eval, opts, report, attempt, slope, step);
                    if (!search)
                    {
                        return search.status();
                    }
                    accepted = search.value();
                    if (accepted)
                    {
                        constexpr double kMinimumDampingFactor = 1e-12;
                        damping = std::max(damping * opts.damping_shrink, kMinimumDampingFactor);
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
