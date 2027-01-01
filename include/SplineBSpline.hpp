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

/** @file SplineBSpline.hpp
 * @brief Clamped nonuniform B-splines, differentiable quadrature and local curvature assembly.
 */

#ifndef SPLINE_BSPLINE_HPP
#define SPLINE_BSPLINE_HPP

#include "SplineTrajectory.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <type_traits>
#include <variant>
#include <vector>

namespace SplineTrajectory
{

    /** @brief 所有节点和三类曲率项共享一个预分配池。 */
    struct CurvatureCaptureOptions
    {
        std::size_t terms_per_node = 4;
        bool enabled = true;

        /** @brief 校验启用时的平均容量。
         * @return 关闭捕获或给出非零预算时为真。
         */
        bool isValid() const noexcept
        {
            return !enabled || terms_per_node > 0;
        }
    };

    /** @brief 固定拓扑的数值数组负载，不含容器头、分配器或外部模型。 */
    struct BSplineStorageRequirements
    {
        std::size_t basis_bytes = 0;
        std::size_t evaluation_bytes = 0;
        std::size_t capture_bytes = 0;
        std::size_t node_count = 0;
        std::size_t capture_capacity = 0;

        /** @brief 验证常驻负载及可选捕获的一致性。
         * @return 非空且容量与捕获存储同步启用时为真。
         */
        bool isValid() const noexcept
        {
            return basis_bytes && evaluation_bytes && node_count &&
                   (bool(capture_bytes) == bool(capture_capacity));
        }
    };

    /** @brief Weights apply to the squared minimum derivative integral and total seconds.
     * @note The shortest segment must exceed min_segment_duration. Empty ratios select
     *       equal lengths, or the relative lengths of input.durations for prepare(input).
     */
    struct BSplineOptions
    {
        std::vector<double> ratios;
        int integration_steps = 8;
        bool optimize_time = false;
        double min_segment_duration = 0.0;
        double energy_weight = 1.0;
        double duration_weight = 0.0;
        CurvatureCaptureOptions capture{};
    };

    /** @brief Merged trapezoidal node. Interior knots belong to the right segment.
     * @note node_index is contiguous in [0, N*integration_steps]. Times and the combined
     *       quadrature weight are in seconds. alpha is the local segment fraction.
     */
    struct BSplineSampleInfo
    {
        int node_index;
        int segment_index;
        int step_index;
        double alpha;
        double segment_duration;
        double trajectory_time;
        double weight;
    };

    /** @brief Physical position, velocity, acceleration and jerk in rows 0 through 3. */
    template <int DIM>
    using BSplineState = Eigen::Matrix<double, 4, DIM, PPolyND<DIM>::kMatrixOptions>;

    /** @brief One unweighted positive semidefinite contribution weight * J^T J.
     * @note jacobian holds the partials of a scalar residual with respect to the four
     *       state rows. trajectory_time is its explicit partial in physical seconds.
     */
    template <int DIM>
    struct BSplineCurvatureTerm
    {
        BSplineState<DIM> jacobian = BSplineState<DIM>::Zero();
        double weight = 0.0;
        double trajectory_time = 0.0;
    };

    /** @brief Unweighted integrand and partials, reset before each callback.
     * @note The basis differentiates the integration measure and the sampled state.
     *       Set trajectory_time only for explicit time dependence of the integrand.
     *       Only entries below each term count are valid. Appending replaces the full slot.
     */
    template <int DIM>
    struct BSplineSampleOutput
    {
        static constexpr int kCapacity = 16;
        double cost = 0.0;
        BSplineState<DIM> grad = BSplineState<DIM>::Zero();
        double trajectory_time = 0.0;
        std::array<BSplineCurvatureTerm<DIM>, kCapacity> terms;
        int term_count = 0;

        using Vector = Eigen::Matrix<double, DIM, 1>;

        /** @brief A residual depending on a single physical derivative and optionally on time. */
        struct DerivativeTerm
        {
            int order;
            double weight;
            Vector normal;
            double trajectory_time;
        };

        /** @brief Equal independent curvature in every coordinate of one state row. */
        struct IsotropicTerm
        {
            int order;
            double weight;
        };

        std::array<DerivativeTerm, kCapacity> derivative_terms{};
        int derivative_term_count = 0;
        std::array<IsotropicTerm, kCapacity> isotropic_terms{};
        int isotropic_term_count = 0;

        /** @brief Add weight * normal * normal^T in one state row, with an explicit time partial.
         * @param order Physical derivative order in [0, 3].
         * @param weight Nonnegative residual curvature before quadrature weighting.
         * @param normal Partial of the scalar residual with respect to this derivative.
         * @param time_partial Explicit partial of the residual in physical seconds.
         */
        Status addDerivativeCurvature(int order, double weight, const Vector &normal, double time_partial = 0.0)
        {
            if (order < 0 || order > 3 || !(weight >= 0.0) || !std::isfinite(weight) ||
                !std::isfinite(time_partial) || !detail::allFinite(normal))
            {
                return {ErrorCode::InvalidInput, "Invalid single-derivative curvature"};
            }
            if (derivative_term_count < 0 || derivative_term_count >= kCapacity)
            {
                return {ErrorCode::ResourceLimit, "Too many single-derivative curvature terms"};
            }
            derivative_terms[derivative_term_count++] = {order, weight, normal, time_partial};
            return Status::success();
        }

        /** @brief Add weight times the identity in derivative row order (0 through 3).
         * @note Equivalent to DIM independent unit normals, including their time pullbacks.
         */
        Status addIsotropicCurvature(int order, double weight)
        {
            if (order < 0 || order > 3 || !(weight >= 0.0) || !std::isfinite(weight))
            {
                return {ErrorCode::InvalidInput, "Invalid isotropic curvature"};
            }
            if (isotropic_term_count < 0 || isotropic_term_count >= kCapacity)
            {
                return {ErrorCode::ResourceLimit, "Too many isotropic curvature terms"};
            }
            isotropic_terms[isotropic_term_count++] = {order, weight};
            return Status::success();
        }

        /** @brief Append one active residual Jacobian to inline storage. */
        Status addCurvature(double weight, const BSplineState<DIM> &jacobian, double time_partial = 0.0)
        {
            if (term_count < 0 || term_count >= kCapacity)
            {
                return {ErrorCode::ResourceLimit, "Too many sample curvature terms"};
            }
            terms[term_count++] = {jacobian, weight, time_partial};
            return Status::success();
        }
    };

    namespace detail
    {
        /** @brief One span of a clamped basis, independent of the spatial dimension.
         * @note power[i][k] multiplies local control i and the kth power of the
         *       unit-interval coordinate. Derivative rows use normalized knot time.
         */
        template <int Degree>
        struct BSplineSpan
        {
            static constexpr int S = (Degree + 1) / 2;
            using Row = std::array<long double, Degree + 1>;
            using Weights = std::array<double, Degree + 1>;
            std::array<Row, Degree + 1> power{};
            long double width = 0.0L;

            /** @brief Apply Cox-de Boor to local polynomials, summing only nearby spans.
             * @note Mirroring the last span gives its endpoint derivatives without
             *       subtracting nearly equal powers at the far end.
             */
            void build(const std::vector<double> &ratios, int segment, bool mirror = false)
            {
                const int n = static_cast<int>(ratios.size());
                const auto length = [&](int i) -> long double
                {
                    if (i < 0 || i >= n)
                    {
                        return 0.0L;
                    }
                    return ratios[mirror ? n - 1 - i : i];
                };
                std::array<long double, 2 * Degree + 2> knots{};
                for (int k = 0; k <= Degree; ++k)
                {
                    knots[Degree + 1 + k] = knots[Degree + k] + length(segment + k);
                    if (k < Degree)
                    {
                        knots[Degree - k - 1] = knots[Degree - k] - length(segment - k - 1);
                    }
                }
                width = length(segment);
                power = {};
                power[Degree][0] = 1.0L;
                for (int d = 1; d <= Degree; ++d)
                {
                    for (int i = Degree - d; i <= Degree; ++i)
                    {
                        Row row{};
                        if (i > Degree - d)
                        {
                            const long double divisor = knots[i + d] - knots[i];
                            for (int k = 0; k < d; ++k)
                            {
                                const long double value = power[i][k] / divisor;
                                row[k] -= knots[i] * value;
                                row[k + 1] += width * value;
                            }
                        }
                        if (i < Degree)
                        {
                            const long double divisor = knots[i + d + 1] - knots[i + 1];
                            for (int k = 0; k < d; ++k)
                            {
                                const long double value = power[i + 1][k] / divisor;
                                row[k] += knots[i + d + 1] * value;
                                row[k + 1] -= width * value;
                            }
                        }
                        power[i] = row;
                    }
                }
            }

            /** @brief Differentiate ascending local powers and evaluate by Horner's rule. */
            Row derivative(long double alpha, int order) const
            {
                Row row{};
                for (int k = Degree; k >= order; --k)
                {
                    long double factor = 1.0L;
                    for (int r = 0; r < order; ++r)
                    {
                        factor *= (k - r) / width;
                    }
                    for (int i = 0; i <= Degree; ++i)
                    {
                        row[i] = row[i] * alpha + factor * power[i][k];
                    }
                }
                return row;
            }
        };
    } // namespace detail

    /** @brief 从非均匀五次 B 样条的一段提取 Bézier 控制点及局部雅可比。
     * @tparam DIM 空间维数。六个输入控制点按支撑顺序排列，输入输出采用同一长度单位。
     * @details 本段两侧各取四个相邻段长，端点重复节点补零。固定控制点对物理段长的
     * 对数求偏导。若调用方的边界控制点本身依赖段长，还须另行传递这部分导数。
     */
    template <int DIM>
    class QuinticBezierSpan
    {
    public:
        using Vector = Eigen::Matrix<double, DIM, 1>;
        using Controls = std::array<Vector, 6>;
        using Durations = std::array<double, 9>;

        struct Jacobian
        {
            Eigen::Matrix<double, 6, 6> controls; ///< 第 i 行是输出 i 对六个控制点的标量权。
            std::array<Eigen::Matrix<double, DIM, 9>, 6> log_duration; ///< 列序同段长，补零列为零。
        };

        /** @brief 固定本段归一化参数，对相邻节点间隔独立微分，不累计绝对节点时间。
         * @param[in] points,seconds 六个相邻控制点及从 i−4 至 i+4 的秒数。中心必须为正。
         * @param[out] bezier 按参数升序的六个控制点，可与输入重叠。
         * @param[out] derivative 可选雅可比。只求值时省去微分传播。
         * @return 输入非法或算术溢出时返回失败，两项输出均不修改。无堆分配。
         */
        static Status extract(const Controls &points, const Durations &seconds, Controls &bezier,
                              Jacobian *derivative = nullptr)
        {
            if (!(seconds[4] > 0))
            {
                return {ErrorCode::InvalidInput, "Invalid central interval"};
            }
            for (int k = 0; k < 9; ++k)
            {
                if (!std::isfinite(seconds[k]) || seconds[k] < 0 ||
                    (seconds[k] > 0 && ((k < 4 && !seconds[k + 1]) || (k > 4 && !seconds[k - 1]))))
                {
                    return {ErrorCode::InvalidInput, "Invalid local knot intervals", k};
                }
            }
            for (const auto &p : points)
            {
                if (!detail::allFinite(p))
                {
                    return {ErrorCode::InvalidInput, "Nonfinite spline control"};
                }
            }
            return derivative ? compute<true>(points, seconds, bezier, derivative)
                              : compute<false>(points, seconds, bezier, derivative);
        }

    private:
        struct Jet
        {
            Vector value;
            Eigen::Matrix<double, 1, 6> weights;
            Eigen::Matrix<double, DIM, 9> partials;
        };

        /** @brief 用多仿射极形式依次插入左端和右端，输出 k 对应 5−k 次左端与 k 次右端。
         * @param[in] points,h 已检查的局部数据，h[4] 为当前跨距。
         * @param[out] output,jac 成功后提交全部控制点和可选导数。
         * @return 局部间隔和或结果不可表示时失败。
         */
        template <bool Differentiate>
        static Status compute(const Controls &points, const Durations &h, Controls &output, Jacobian *jac)
        {
            using Node = std::conditional_t<Differentiate, Jet, Vector>;
            std::array<Node, 6> left, work;
            Controls result;
            Jacobian derivatives;
            for (int k = 0; k < 6; ++k)
            {
                if constexpr (Differentiate)
                {
                    left[k].value = points[k];
                    left[k].weights.setZero();
                    left[k].weights(k) = 1;
                    left[k].partials.setZero();
                }
                else
                {
                    left[k] = points[k];
                }
            }

            // 第 r 层第 j 个插值区间包含本段，局部下标为 [j−1, j+5−r)。
            // a = 左侧长度 / 总长，∂a/∂log h_l = (I_l−a) h_l / 总长。
            const auto insert = [&](std::array<Node, 6> &row, int r, int split)
            {
                for (int j = 5; j >= r; --j)
                {
                    const int lo = j - 1;
                    const int hi = j + 5 - r;
                    double before = 0;
                    double after = 0;
                    for (int k = lo; k < split; ++k)
                    {
                        before += h[k];
                    }
                    for (int k = split; k < hi; ++k)
                    {
                        after += h[k];
                    }
                    const double total = before + after;
                    if (!std::isfinite(total))
                    {
                        return false;
                    }
                    if (before == 0)
                    {
                        row[j] = row[j - 1];
                        continue;
                    }
                    if (after == 0)
                    {
                        continue;
                    }
                    const double a = before / total;
                    const double b = after / total;
                    const auto &low = row[j - 1];
                    auto &high = row[j];
                    if constexpr (Differentiate)
                    {
                        const Vector delta = high.value - low.value;
                        high.partials = b * low.partials + a * high.partials;
                        for (int k = lo; k < hi; ++k)
                        {
                            high.partials.col(k) += ((k < split ? b : -a) * (h[k] / total)) * delta;
                        }
                        high.weights = b * low.weights + a * high.weights;
                        high.value = b * low.value + a * high.value;
                    }
                    else
                    {
                        high = b * low + a * high;
                    }
                }
                return true;
            };

            for (int r = 0; r <= 5; ++r)
            {
                if (r && !insert(left, r, 4))
                {
                    return {ErrorCode::NumericalFailure, "Unrepresentable knot span"};
                }
                // 左端前缀供下一个控制点复用。最后一次插右端必取高端，可略去。
                for (int j = r; j <= 5; ++j)
                {
                    work[j] = left[j];
                }
                for (int k = r + 1; k < 5; ++k)
                {
                    if (!insert(work, k, 5))
                    {
                        return {ErrorCode::NumericalFailure, "Unrepresentable knot span"};
                    }
                }
                const int index = 5 - r;
                if constexpr (Differentiate)
                {
                    result[index] = work[5].value;
                    derivatives.controls.row(index) = work[5].weights;
                    derivatives.log_duration[index] = work[5].partials;
                    if (!detail::allFinite(work[5].partials) || !detail::allFinite(work[5].weights))
                    {
                        return {ErrorCode::NumericalFailure, "Nonfinite knot derivative"};
                    }
                }
                else
                {
                    result[index] = work[5];
                }
                if (!detail::allFinite(result[index]))
                {
                    return {ErrorCode::NumericalFailure, "Nonfinite span projection"};
                }
            }
            output = result;
            if constexpr (Differentiate)
            {
                *jac = derivatives;
            }
            return Status::success();
        }
    };

    /** @brief Prepared B-spline coordinates for a cubic, quintic or septic SplineND.
     * @tparam Spline A fixed-dimension spline family from SplineTrajectory.hpp.
     * @note Decisions are N-1 free control rows in point-major order, followed by
     *       an optional scalar time coordinate. The first and last S controls enforce
     *       position and physical derivatives through order S-1. Fits and exports may
     *       allocate. Evaluation reuses exclusive storage and matching output buffers.
     *       Allocation failures and user exceptions follow the SplineND contract.
     */
    template <class Spline>
    class BSplineBasis
    {
    public:
        static constexpr int DIM = Spline::kDimension;
        static constexpr int DEGREE = Spline::kDegree;
        static constexpr int S = Spline::kBoundaryDerivativeOrder + 1;
        static_assert(DIM >= 1 && (DEGREE == 3 || DEGREE == 5 || DEGREE == 7),
                      "Expected a fixed-dimensional cubic, quintic or septic spline");
        using Matrix = typename Spline::WaypointMatrix;
        using Vector = typename Spline::Vector;
        using State = BSplineState<DIM>;
        using Output = BSplineSampleOutput<DIM>;

    private:
        using Span = detail::BSplineSpan<DEGREE>;
        using Weights = typename Span::Weights;
        using RowVector = typename Spline::RowVector;
        using BoundaryRows = Eigen::Matrix<double, 2 * S, DIM, Spline::kMatrixOptions>;

        struct Node
        {
            int segment;
            int step;
            double alpha;
            double time;
            double weight;
            std::array<Weights, 4> basis;
        };

        int n_ = 0;
        bool moving_ = false;
        double start_time_ = 0.0;
        double fixed_scale_ = 0.0;
        double minimum_scale_ = 0.0;
        double minimum_ratio_ = 0.0;
        BSplineOptions options_;
        BoundaryConditions<DIM> boundary_;
        std::array<BoundaryRows, S> boundary_coefficients_;
        BoundaryRows boundary_derivative_;
        std::vector<Span> spans_;
        std::vector<Node> nodes_;
        std::vector<std::array<Weights, S>> energy_rows_;
        std::vector<Weights> energy_band_;
        Matrix controls_, gc_;

        using GeneralTerm = BSplineCurvatureTerm<DIM>;
        using DerivativeTerm = typename Output::DerivativeTerm;
        using IsotropicTerm = typename Output::IsotropicTerm;

        struct TimeScale
        {
            double scale;
            double ds;
            std::array<double, 4> powers;

            TimeScale(double value, double derivative) : scale(value), ds(derivative)
            {
                const double inverse = 1.0 / value;
                powers = {1.0, inverse, inverse * inverse, inverse * inverse * inverse};
            }
        };

        /** @brief One ordered stream preserves the scatter order across all three term types. */
        struct CapturedTerm
        {
            int node;
            std::variant<IsotropicTerm, DerivativeTerm, GeneralTerm> term;
        };

        /** @brief Snapshot of the projections needed by a later model assembly.
         * @note No control or sample projection is repeated. Only active states are written.
         */
        struct Capture
        {
            bool valid = false;
            TimeScale time{1.0, 0.0};
            BoundaryRows boundary;
            Matrix energy_values;
            SplineVector<State> states;
            SplineVector<CapturedTerm> terms;
            std::size_t count = 0;

            template <class Term>
            void append(int index, const Term &term)
            {
                auto &entry = terms[count++];
                entry.node = index;
                entry.term = term;
            }
        };

        Capture captured_;

        int bandSize() const noexcept
        {
            return numFreeControls() * DIM;
        }

        int boundaryIndex(int i) const noexcept
        {
            return i < S ? i : i + n_ - 1;
        }

        /** @brief Invert the triangular endpoint derivative matrix by forward substitution.
         * @param span 从该端点出发的基函数区间。
         * @param endpoint 已规范化的物理端点导数。
         * @param end 是否反向处理末端。
         * @return 成功或奇异边界矩阵错误。
         * @note Column r of the inverse multiplies the physical rth derivative times s^r.
         *       The mirrored end uses (-1)^r to undo the reversal of time.
         */
        Status prepareEndpoint(const Span &span, const EndpointDerivatives<DIM> &endpoint, bool end)
        {
            const std::array<const Vector *, 3> derivatives{&endpoint.v, &endpoint.a, &endpoint.j};
            std::array<std::array<long double, S>, S> inverse{};
            for (int r = 0; r < S; ++r)
            {
                const auto row = span.derivative(0.0L, r);
                if (!(row[r] > 0.0L) || !std::isfinite(row[r]))
                {
                    return {ErrorCode::NumericalFailure, "Singular endpoint derivative matrix"};
                }
                for (int j = 0; j <= r; ++j)
                {
                    long double value = (j == r) ? 1.0L : 0.0L;
                    for (int k = j; k < r; ++k)
                    {
                        value -= row[k] * inverse[k][j];
                    }
                    inverse[r][j] = value / row[r];
                    if (j == 0)
                    {
                        continue;
                    }
                    const int i = end ? DEGREE - r : r;
                    const double sign = (end && j % 2 != 0) ? -1.0 : 1.0;
                    const auto &derivative = *derivatives[j - 1];
                    boundary_coefficients_[j].row(i) =
                        (sign * static_cast<double>(inverse[r][j])) * derivative.transpose();
                }
            }
            return Status::success();
        }

        /** @brief Evaluate boundary polynomials and, when needed, their exact derivatives. */
        void boundaryControls(double scale, BoundaryRows &values, BoundaryRows *derivative) const
        {
            if (!moving_)
            {
                values = boundary_coefficients_[0];
                return;
            }
            values = boundary_coefficients_[S - 1];
            if (derivative)
            {
                derivative->setZero();
            }
            for (int j = S - 2; j >= 0; --j)
            {
                if (derivative)
                {
                    *derivative = scale * *derivative + values;
                }
                values = scale * values + boundary_coefficients_[j];
            }
        }

        void writeBoundary(double scale, Matrix &controls, BoundaryRows *derivative) const
        {
            BoundaryRows values;
            boundaryControls(scale, values, derivative);
            controls.topRows(S) = values.topRows(S);
            controls.bottomRows(S) = values.bottomRows(S);
        }

        void writeFreeControls(const Eigen::VectorXd &x, Matrix &controls) const
        {
            for (int i = 0; i < numFreeControls(); ++i)
            {
                controls.row(S + i) = x.template segment<DIM>(i * DIM).transpose();
            }
        }

        /** @brief Exact Gram matrix K and its local square root.
         * @param segment 归一化结距对应的原段号。
         * @return 局部投影行已准备，或 Gram 矩阵非有限。
         * @note The S-point Gauss rule integrates degree 2(S-1) exactly. Keeping
         *       the factors lets cost and gradient use differences before squaring.
         */
        Status prepareEnergy(int segment)
        {
            const auto &span = spans_[segment];
            std::array<long double, S> points;
            std::array<long double, S> weights;
            if constexpr (S == 2)
            {
                const long double a = std::sqrt(1.0L / 3.0L);
                points = {-a, a};
                weights = {1, 1};
            }
            else if constexpr (S == 3)
            {
                const long double a = std::sqrt(0.6L);
                points = {-a, 0, a};
                weights = {5.0L / 9, 8.0L / 9, 5.0L / 9};
            }
            else
            {
                const long double a = std::sqrt((3 + 2 * std::sqrt(1.2L)) / 7);
                const long double b = std::sqrt((3 - 2 * std::sqrt(1.2L)) / 7);
                const long double w = (18 - std::sqrt(30.0L)) / 36;
                points = {-a, -b, b, a};
                weights = {w, 1 - w, 1 - w, w};
            }
            for (int r = 0; r < S; ++r)
            {
                const auto derivative = span.derivative((1.0L + points[r]) / 2, S);
                const long double factor = std::sqrt(span.width * weights[r] / 2);
                auto &row = energy_rows_[segment][r];
                for (int i = 0; i <= DEGREE; ++i)
                {
                    row[i] = static_cast<double>(factor * derivative[i]);
                    if (energy_band_.empty())
                    {
                        continue;
                    }
                    for (int j = 0; j <= i; ++j)
                    {
                        double &entry = energy_band_[segment + j][i - j];
                        entry += row[i] * row[j];
                        if (!std::isfinite(entry))
                        {
                            return {ErrorCode::NumericalFailure, "Nonfinite energy basis", segment};
                        }
                    }
                }
            }
            return Status::success();
        }

        /** @brief Merge the two half weights at shared knots, using the right-hand state. */
        Status prepareNodes()
        {
            const int steps = options_.integration_steps;
            nodes_.resize(n_ * steps + 1);
            long double offset = 0.0L;
            for (int segment = 0; segment < n_; ++segment)
            {
                const double width = options_.ratios[segment];
                const int count = steps + (segment == n_ - 1);
                for (int step = 0; step < count; ++step)
                {
                    const int index = segment * steps + step;
                    auto &node = nodes_[index];
                    node.segment = segment;
                    node.step = step;
                    node.alpha = static_cast<double>(step) / steps;
                    node.time = static_cast<double>(offset + node.alpha * width);
                    node.weight = width / steps;
                    if (step == 0 || step == steps)
                    {
                        node.weight *= 0.5;
                    }
                    if (step == 0 && segment > 0)
                    {
                        node.weight += 0.5 * options_.ratios[segment - 1] / steps;
                    }
                    for (int r = 0; r <= 3; ++r)
                    {
                        const auto row = spans_[segment].derivative(node.alpha, r);
                        for (int i = 0; i <= DEGREE; ++i)
                        {
                            const double value = static_cast<double>(row[i]);
                            if (!std::isfinite(value))
                            {
                                return {ErrorCode::NumericalFailure, "Nonfinite quadrature basis", index};
                            }
                            node.basis[r][i] = value;
                        }
                    }
                }
                offset += width;
            }
            return Status::success();
        }

        /** @brief 检查决策布局和物理时间范围。
         * @param x 待解码的决策坐标。
         * @return 维数、非有限值或段时长错误，成功时允许投影。
         */
        Status validateDecision(const Eigen::VectorXd &x) const
        {
            if (!isPrepared())
            {
                return {ErrorCode::NotPrepared, "B-spline basis is not prepared"};
            }
            if (x.size() != decisionSize())
            {
                return {ErrorCode::DimensionMismatch, "Incorrect B-spline decision size"};
            }
            if (!detail::allFinite(x))
            {
                return {ErrorCode::InvalidInput, "Nonfinite B-spline decision"};
            }
            const double scale = timeScale(x);
            if (!(scale > minimum_scale_) || !(scale * minimum_ratio_ > options_.min_segment_duration) ||
                !std::isfinite(scale * n_))
            {
                return {ErrorCode::NumericalFailure, "Unrepresentable time scale"};
            }
            return Status::success();
        }

        /** @brief Factor the totally positive interior collocation band in place.
         * @note Each interior knot only sees S-1 free neighbours on either side.
         *       Extended precision reduces loss when clamped controls nearly cancel.
         */
        Status interpolate(const Matrix &points, const BoundaryRows &values, Eigen::VectorXd &x) const
        {
            constexpr int b = S - 1;
            const int m = numFreeControls();
            std::vector<std::array<long double, 2 * b + 1>> band(m);
            std::vector<std::array<long double, DIM>> rhs(m);
            for (int r = 0; r < m; ++r)
            {
                for (int d = 0; d < DIM; ++d)
                {
                    rhs[r][d] = points(r + 1, d);
                }
                const auto &power = spans_[r + 1].power;
                for (int j = 0; j < DEGREE; ++j)
                {
                    const int c = r + j - b;
                    if (c >= 0 && c < m)
                    {
                        band[r][j] = power[j][0];
                        continue;
                    }
                    const int boundary = (c < 0) ? c + S : c + S - m;
                    for (int d = 0; d < DIM; ++d)
                    {
                        rhs[r][d] -= power[j][0] * values(boundary, d);
                    }
                }
            }
            for (int k = 0; k < m; ++k)
            {
                if (!(band[k][b] > 0.0L) || !std::isfinite(band[k][b]))
                {
                    return {ErrorCode::NumericalFailure, "Singular B-spline interpolation", k};
                }
                const int last = std::min(m - 1, k + b);
                for (int i = k + 1; i <= last; ++i)
                {
                    const long double factor = band[i][b + k - i] / band[k][b];
                    for (int j = k + 1; j <= last; ++j)
                    {
                        band[i][b + j - i] -= factor * band[k][b + j - k];
                    }
                    for (int d = 0; d < DIM; ++d)
                    {
                        rhs[i][d] -= factor * rhs[k][d];
                    }
                }
            }
            for (int i = m - 1; i >= 0; --i)
            {
                for (int d = 0; d < DIM; ++d)
                {
                    for (int j = i + 1; j <= std::min(m - 1, i + b); ++j)
                    {
                        rhs[i][d] -= band[i][b + j - i] * rhs[j][d];
                    }
                    rhs[i][d] /= band[i][b];
                    x(i * DIM + d) = static_cast<double>(rhs[i][d]);
                }
            }
            return validateDecision(x);
        }

        /** @brief Form a local power coefficient with translation-invariant differences. */
        RowVector coefficient(const Matrix &controls, int segment, int k, long double scale) const
        {
            RowVector result;
            for (int d = 0; d < DIM; ++d)
            {
                const long double origin = controls(segment + S - 1, d);
                long double value = (k == 0) ? origin : 0.0L;
                for (int j = 0; j <= DEGREE; ++j)
                {
                    value += spans_[segment].power[j][k] * (controls(segment + j, d) - origin);
                }
                result(d) = static_cast<double>(scale * value);
            }
            return result;
        }

    public:
        /** @brief 估算基函数、求值和可选捕获的数组字节数，无分配。
         * @param num_segments 正段数。
         * @param options 求积、权重、时间及捕获选项。
         * @return 分项负载，或配置、索引、字节数溢出错误。
         */
        static StatusOr<BSplineStorageRequirements> storageRequirements(
            int num_segments, const BSplineOptions &options = {}) noexcept
        {
            if (num_segments < 1 || options.integration_steps < 1 || !options.capture.isValid() ||
                !std::isfinite(options.energy_weight) || options.energy_weight < 0 ||
                !std::isfinite(options.duration_weight) || options.duration_weight < 0 ||
                !PositiveDurationMap{options.min_segment_duration}.isValid())
            {
                return Status{ErrorCode::InvalidInput, "Invalid B-spline configuration"};
            }
            constexpr int limit = std::numeric_limits<int>::max();
            if (num_segments > limit / (DEGREE + 1) || num_segments > (limit - 1) / DIM ||
                num_segments > (limit - 1) / options.integration_steps)
            {
                return Status{ErrorCode::ResourceLimit, "B-spline dimensions exceed supported indices"};
            }
            const std::size_t segments = num_segments;
            if (!options.ratios.empty() && options.ratios.size() != segments)
            {
                return Status{ErrorCode::DimensionMismatch, "Expected one ratio per segment"};
            }
            for (double ratio : options.ratios)
            {
                if (!(ratio > 0) || !std::isfinite(ratio))
                {
                    return Status{ErrorCode::InvalidInput, "Invalid knot ratio"};
                }
            }

            // 未加权能量查询使用相同的局部平方根，时间尾块只在加权捕获时保存。
            BSplineStorageRequirements storage;
            storage.node_count = segments * options.integration_steps + 1;
            constexpr auto point = DIM * sizeof(double);
            using detail::addStorage;
            if (!addStorage(storage.basis_bytes, segments,
                            sizeof(double) + sizeof(Span) + sizeof(std::array<Weights, S>)) ||
                (options.energy_weight > 0 &&
                 !addStorage(storage.basis_bytes, segments + DEGREE, sizeof(Weights))) ||
                !addStorage(storage.basis_bytes, storage.node_count, sizeof(Node)) ||
                !addStorage(storage.evaluation_bytes, segments + DEGREE, 2 * point))
            {
                return Status{ErrorCode::ResourceLimit, "B-spline arrays exceed supported size"};
            }
            if (!options.capture.enabled)
            {
                return storage;
            }
            if (!addStorage(storage.capture_capacity, storage.node_count, options.capture.terms_per_node) ||
                storage.capture_capacity > SplineVector<CapturedTerm>().max_size() ||
                !addStorage(storage.capture_bytes, storage.capture_capacity, sizeof(CapturedTerm)) ||
                !addStorage(storage.capture_bytes, storage.node_count, sizeof(State)) ||
                (options.optimize_time && options.energy_weight > 0 &&
                 !addStorage(storage.capture_bytes, segments * S, point)))
            {
                return Status{ErrorCode::ResourceLimit, "Capture buffer exceeds supported size"};
            }
            return storage;
        }

        /** @brief Prepare fixed endpoints, knot ratios, integration and evaluation storage.
         * @param num_segments Positive number N of polynomial spans.
         * @param start Initial position.
         * @param end Final position.
         * @param total_duration Fixed duration or initial total seconds for free time.
         * @param boundary Physical derivatives clamped throughout optimization.
         * @param options Empty ratios mean uniform knots. Otherwise supply N positive lengths.
         * @param start_time Origin in physical seconds.
         * @return A failure invalidates the previous preparation.
         */
        Status prepare(int num_segments, const Vector &start, const Vector &end, double total_duration,
                       const BoundaryConditions<DIM> &boundary = {}, const BSplineOptions &options = {},
                       double start_time = 0.0)
        {
            captured_.valid = false;
            n_ = 0;
            const auto storage = storageRequirements(num_segments, options);
            if (!storage)
            {
                return storage.status();
            }
            if (!std::isfinite(total_duration) || total_duration <= 0.0 || !std::isfinite(start_time) ||
                !detail::allFinite(start) || !detail::allFinite(end) || !Spline::validateBoundary(boundary))
            {
                return {ErrorCode::InvalidInput, "Invalid B-spline endpoints or time"};
            }
            options_ = options;
            auto &ratios = options_.ratios;
            if (ratios.empty())
            {
                ratios.assign(num_segments, 1.0);
            }
            long double sum = 0.0L;
            for (int i = 0; i < num_segments; ++i)
            {
                sum += ratios[i];
            }
            for (double &ratio : ratios)
            {
                ratio = static_cast<double>(ratio * (num_segments / sum));
                if (!(ratio > 0.0) || !std::isfinite(ratio))
                {
                    return {ErrorCode::NumericalFailure, "Unrepresentable normalized ratio"};
                }
            }
            fixed_scale_ = total_duration / num_segments;
            minimum_ratio_ = *std::min_element(ratios.begin(), ratios.end());
            minimum_scale_ = options.min_segment_duration / minimum_ratio_;
            if (!(fixed_scale_ > minimum_scale_) ||
                !(fixed_scale_ * minimum_ratio_ > options.min_segment_duration))
            {
                return {ErrorCode::InvalidInput, "Segment duration does not exceed its minimum"};
            }
            boundary_ = Spline::canonicalBoundary(boundary);
            start_time_ = start_time;
            moving_ = !Spline::hasStationaryBoundary(boundary_);
            for (auto &matrix : boundary_coefficients_)
            {
                matrix.setZero();
            }
            boundary_coefficients_[0].topRows(S).rowwise() = start.transpose();
            boundary_coefficients_[0].bottomRows(S).rowwise() = end.transpose();
            spans_.resize(num_segments);
            // 只读能量需要局部投影行，零权重时省去模型的 Gram 带。
            if (options.energy_weight > 0)
            {
                energy_band_.assign(num_segments + DEGREE, {});
            }
            else
            {
                std::vector<Weights>().swap(energy_band_);
            }
            energy_rows_.resize(num_segments);
            for (int i = 0; i < num_segments; ++i)
            {
                spans_[i].build(ratios, i);
                if (const Status status = prepareEnergy(i); !status)
                {
                    return status;
                }
            }
            Span reversed;
            reversed.build(ratios, 0, true);
            if (const Status status = prepareEndpoint(spans_.front(), boundary_.start, false); !status)
            {
                return status;
            }
            if (const Status status = prepareEndpoint(reversed, boundary_.end, true); !status)
            {
                return status;
            }
            controls_.resize(num_segments + DEGREE, DIM);
            // Static clamps and fixed-time boundary polynomials never change during evaluation.
            writeBoundary(fixed_scale_, controls_, nullptr);
            if (!detail::allFinite(controls_.topRows(S)) || !detail::allFinite(controls_.bottomRows(S)))
            {
                return {ErrorCode::NumericalFailure, "Nonfinite endpoint controls"};
            }
            gc_.resize(num_segments + DEGREE, DIM);
            n_ = num_segments;
            if (const Status status = prepareNodes(); !status)
            {
                n_ = 0;
                return status;
            }
            // 关闭时释放旧缓冲，不能仅把逻辑长度清零。
            if (!options.capture.enabled)
            {
                SplineVector<CapturedTerm>().swap(captured_.terms);
                SplineVector<State>().swap(captured_.states);
            }
            else
            {
                captured_.terms.resize(storage.value().capture_capacity);
                captured_.states.resize(nodes_.size());
            }
            const bool record_energy =
                options.capture.enabled && options.optimize_time && options.energy_weight > 0;
            captured_.energy_values.resize(record_energy ? n_ * S : 0, DIM);
            return Status::success();
        }

        /** @brief Use the input duration sum and, unless overridden, its relative lengths.
         * @note Only the endpoints are needed here. fitFromWaypoints() uses the interior rows.
         */
        Status prepare(const SplineInput<DIM> &input, BSplineOptions options = {})
        {
            captured_.valid = false;
            n_ = 0;
            if (input.durations.empty() || input.durations.size() > std::numeric_limits<int>::max())
            {
                return {ErrorCode::InvalidInput, "Expected a nonempty duration vector"};
            }
            const int n = static_cast<int>(input.durations.size());
            if (input.waypoints.rows() != Eigen::Index(n) + 1)
            {
                return {ErrorCode::DimensionMismatch, "Expected one waypoint per knot"};
            }
            long double sum = 0.0L;
            for (double duration : input.durations)
            {
                if (!(duration > 0.0) || !std::isfinite(duration))
                {
                    return {ErrorCode::InvalidInput, "Durations must be finite and positive"};
                }
                sum += duration;
            }
            if (options.ratios.empty())
            {
                options.ratios = input.durations;
            }
            return prepare(n, input.waypoints.row(0).transpose(), input.waypoints.row(n).transpose(),
                           static_cast<double>(sum), input.boundary, options, input.start_time);
        }

        /** @brief True after successful preparation. */
        bool isPrepared() const noexcept
        {
            return n_ > 0 && !spans_.empty();
        }

        /** @brief Number of polynomial spans, or zero before preparation. */
        int numSegments() const noexcept
        {
            return n_;
        }

        /** @brief Number of interior control rows, zero for a single span. */
        int numFreeControls() const noexcept
        {
            return std::max(0, n_ - 1);
        }

        /** @brief Number of scalar free coordinates including the optional time tail. */
        int decisionSize() const noexcept
        {
            return bandSize() + (isPrepared() && options_.optimize_time);
        }

        /** @brief Maximum scalar subdiagonal index for a full local state Jacobian. */
        int halfBandwidth() const noexcept
        {
            return std::max(0, std::min(bandSize(), (DEGREE + 1) * DIM) - 1);
        }

        /** @brief Number of unique trapezoidal samples. */
        int quadratureNodeCount() const noexcept
        {
            return isPrepared() ? static_cast<int>(nodes_.size()) : 0;
        }

        /** @brief Borrow normalized segment lengths summing to N until the next preparation. */
        const std::vector<double> &knotRatios() const &
        {
            return options_.ratios;
        }

        /** @brief Prevent dangling views. */
        const std::vector<double> &knotRatios() const && = delete;

        /** @brief 检查时间尾坐标。
         * @return 已准备且时间自由时为真。
         */
        bool optimizesTime() const noexcept
        {
            return isPrepared() && options_.optimize_time;
        }

        /** @brief 读取平均段时长的严格下界。
         * @return 已准备时返回秒数，否则为零。
         */
        double minimumTimeScale() const noexcept
        {
            return isPrepared() ? minimum_scale_ : 0;
        }

        /** @brief 写入平均段时长，不改变自由控制点。非零物理边界可能改变曲线形状。
         * @param[in,out] variables 匹配布局的决策向量，失败不写入。
         * @param scale_s 新平均段时长（秒）。
         * @return 成功或准备、维数、固定时间、下限及数值错误。
         */
        Status setTimeScale(Eigen::VectorXd &variables, double scale_s) const noexcept
        {
            if (!isPrepared())
            {
                return {ErrorCode::NotPrepared, "B-spline not prepared"};
            }
            if (!optimizesTime())
            {
                return {ErrorCode::InvalidState, "Fixed duration"};
            }
            if (variables.size() != decisionSize())
            {
                return {ErrorCode::DimensionMismatch, "Incorrect decision size"};
            }
            const PositiveDurationMap map{minimum_scale_};
            const auto encoded = map.inverse(scale_s);
            if (!encoded)
            {
                return encoded.status();
            }
            const double decoded = map.forward(encoded.value()).value();
            if (!std::isfinite(decoded * n_) || !sameDuration(scale_s, decoded) ||
                !(decoded * minimum_ratio_ > options_.min_segment_duration))
            {
                return {ErrorCode::NumericalFailure, "Unrepresentable time scale"};
            }
            variables(bandSize()) = encoded.value();
            return {};
        }

        /** @brief 仅写入总时长对应的坐标。
         * @param[in,out] variables 匹配布局的决策向量。
         * @param duration_s 总秒数。
         * @return 编码状态，失败不改变输入。
         */
        Status setTotalDuration(Eigen::VectorXd &variables, double duration_s) const noexcept
        {
            if (!isPrepared())
            {
                return {ErrorCode::NotPrepared, "B-spline not prepared"};
            }
            return setTimeScale(variables, duration_s / n_);
        }

        /** @brief 按当前总时长相对缩放。
         * @param[in,out] variables 匹配布局的决策向量。
         * @param factor 正倍率。
         * @return 输入或写入错误时不改变向量。
         */
        Status scaleDuration(Eigen::VectorXd &variables, double factor) const noexcept
        {
            if (const auto status = validateDecision(variables); !status)
            {
                return status;
            }
            return setTimeScale(variables, factor * timeScale(variables));
        }

        /** @brief 向已按当前布局重置的模型追加时间度量，固定时间时无操作。
         * @param variables 决策向量。
         * @param weight 非负时间权重。
         * @param[in,out] model 同布局模型，仅追加时间尾块。
         * @return 成功或输入、数值错误。度量为 w T (s'/s)²。
         */
        template <class Model>
        Status addDurationMetric(const Eigen::VectorXd &variables, double weight, Model &model) const
        {
            if (const auto status = validateDecision(variables); !status)
            {
                return status;
            }
            if (!(weight >= 0) || !std::isfinite(weight))
            {
                return {ErrorCode::InvalidInput, "Invalid duration metric weight"};
            }
            if (optimizesTime())
            {
                const double relative = timeScaleDerivative(variables) / timeScale(variables);
                const double metric = weight * totalDuration(variables) * relative * relative;
                if (!std::isfinite(metric))
                {
                    return {ErrorCode::NumericalFailure, "Nonfinite duration metric"};
                }
                model.addTailLower(0, 0, metric);
            }
            return {};
        }

        /** @brief Mean segment duration in seconds for a prepared-size decision vector. */
        double timeScale(const Eigen::VectorXd &x) const
        {
            if (!options_.optimize_time)
            {
                return fixed_scale_;
            }
            return minimum_scale_ + SmoothPositiveTime::forward(x(bandSize()));
        }

        /** @brief Derivative of mean duration with respect to the tail, zero for fixed time. */
        double timeScaleDerivative(const Eigen::VectorXd &x) const
        {
            return options_.optimize_time ? SmoothPositiveTime::derivative(x(bandSize())) : 0.0;
        }

        /** @brief Total physical seconds for a prepared-size decision vector. */
        double totalDuration(const Eigen::VectorXd &x) const
        {
            return n_ * timeScale(x);
        }

        /** @brief Decode all segment durations, resizing the output only when needed. */
        Status segmentDurations(const Eigen::VectorXd &x, std::vector<double> &out) const
        {
            if (const Status status = validateDecision(x); !status)
            {
                return status;
            }
            const double scale = timeScale(x);
            out.resize(n_);
            for (int i = 0; i < n_; ++i)
            {
                out[i] = scale * options_.ratios[i];
            }
            return Status::success();
        }

        /** @brief Interpolate N+1 positions with the prepared endpoint conditions.
         * @param waypoints Finite positions including the two fixed endpoints.
         * @param total_duration Total seconds, equal to the prepared duration for fixed time.
         * @param[out] out_x Point-major free controls and optional time coordinate.
         * @return 输入、时间编码或插值求解状态。
         */
        Status fitFromWaypoints(const Matrix &waypoints, double total_duration, Eigen::VectorXd &out_x) const
        {
            if (!isPrepared())
            {
                return {ErrorCode::NotPrepared, "B-spline basis is not prepared"};
            }
            if (waypoints.rows() != n_ + 1)
            {
                return {ErrorCode::DimensionMismatch, "Expected one waypoint per knot"};
            }
            if (!detail::allFinite(waypoints) || waypoints.row(0) != boundary_coefficients_[0].row(0) ||
                waypoints.row(n_) != boundary_coefficients_[0].row(DEGREE))
            {
                return {ErrorCode::InvalidInput, "Invalid waypoints or mismatched endpoints"};
            }
            const double scale = total_duration / n_;
            if (!std::isfinite(scale) || scale <= minimum_scale_ ||
                (!options_.optimize_time && !sameDuration(scale, fixed_scale_)))
            {
                return {ErrorCode::InvalidInput, "Incompatible fit duration"};
            }
            out_x.resize(decisionSize());
            if (options_.optimize_time)
            {
                if (const auto status = setTimeScale(out_x, scale); !status)
                {
                    return status;
                }
            }
            BoundaryRows values;
            boundaryControls(timeScale(out_x), values, nullptr);
            return interpolate(waypoints, values, out_x);
        }

        /** @brief Check runtime matrix dimensions before converting to the owning layout. */
        template <class Derived>
        Status fitFromWaypoints(const Eigen::MatrixBase<Derived> &points, double duration,
                                Eigen::VectorXd &out_x) const
        {
            if (points.cols() != DIM)
            {
                return {ErrorCode::DimensionMismatch, "Incorrect waypoint dimension"};
            }
            return fitFromWaypoints(Matrix(points.leftCols(DIM)), duration, out_x);
        }

        /** @brief Sample a spline at the prepared knot fractions, keeping prepared clamps.
         * @note Matching knots and endpoint conditions reproduce the source spline.
         *       At matching knots use the stored interpolation values directly.
         */
        Status fitFromSpline(const Spline &source, Eigen::VectorXd &out_x) const
        {
            if (!isPrepared())
            {
                return {ErrorCode::NotPrepared, "B-spline basis is not prepared"};
            }
            if (!source.isValid())
            {
                return {ErrorCode::InvalidInput, "Expected a valid source spline"};
            }
            long double sum = 0.0L;
            for (double duration : source.durations())
            {
                sum += duration;
            }
            const double total = static_cast<double>(sum);
            bool matching = source.numSegments() == n_;
            for (int i = 0; matching && i < n_; ++i)
            {
                matching = sameDuration(source.durations()[i], options_.ratios[i] * (total / n_));
            }
            if (matching)
            {
                return fitFromWaypoints(source.waypoints(), total, out_x);
            }
            Matrix points(n_ + 1, DIM);
            points.row(0) = source.waypoints().row(0);
            points.row(n_) = source.waypoints().row(source.numSegments());
            long double time = source.startTime();
            for (int i = 1; i < n_; ++i)
            {
                time += options_.ratios[i - 1] * (sum / n_);
                points.row(i) = source.polynomial().evaluate(static_cast<double>(time)).transpose();
            }
            return fitFromWaypoints(points, total, out_x);
        }

        /** @brief 导出实际 B 样条控制点，包括已按秒制首末导数消元的端部控制点。
         * @param[in] x 当前基底的有效决策，含可选整体时标。
         * @param[out] out 每行一个控制点。失败保留原输出，成功后独立于本工作区。
         * @return 验证或数值失败的状态。分配异常向上传播，不改变已有捕获。
         */
        Status exportControls(const Eigen::VectorXd &x, Matrix &out) const
        {
            if (const Status status = validateDecision(x); !status)
            {
                return status;
            }
            Matrix values(n_ + DEGREE, DIM);
            writeBoundary(timeScale(x), values, nullptr);
            writeFreeControls(x, values);
            if (!detail::allFinite(values))
            {
                return {ErrorCode::NumericalFailure, "Nonfinite exported controls"};
            }
            out.swap(values);
            return Status::success();
        }

        /** @brief Reconstruct the equivalent minimum-effort spline at its interpolation knots. */
        Status exportSpline(const Eigen::VectorXd &x, Spline &out_spline) const
        {
            std::vector<double> durations;
            if (const Status status = segmentDurations(x, durations); !status)
            {
                return status;
            }
            Matrix controls(n_ + DEGREE, DIM);
            writeBoundary(timeScale(x), controls, nullptr);
            writeFreeControls(x, controls);
            Matrix points(n_ + 1, DIM);
            points.row(0) = controls.row(0);
            points.row(n_) = controls.row(n_ + DEGREE - 1);
            for (int i = 1; i < n_; ++i)
            {
                points.row(i) = coefficient(controls, i, 0, 1.0L);
            }
            if (!detail::allFinite(points))
            {
                return {ErrorCode::NumericalFailure, "Nonfinite exported knots"};
            }
            return out_spline.update(durations, points, start_time_, boundary_);
        }

        /** @brief Write local ascending physical-time powers directly, without an interpolation solve. */
        Status exportPolynomial(const Eigen::VectorXd &x, PPolyND<DIM> &out_poly) const
        {
            if (const Status status = validateDecision(x); !status)
            {
                return status;
            }
            const double scale = timeScale(x);
            Matrix controls(n_ + DEGREE, DIM);
            writeBoundary(scale, controls, nullptr);
            writeFreeControls(x, controls);
            Matrix coefficients(n_ * (DEGREE + 1), DIM);
            std::vector<double> knots(n_ + 1);
            knots[0] = start_time_;
            for (int i = 0; i < n_; ++i)
            {
                const double duration = scale * options_.ratios[i];
                knots[i + 1] = knots[i] + duration;
                if (!std::isfinite(knots[i + 1]) || knots[i + 1] <= knots[i])
                {
                    return {ErrorCode::NumericalFailure, "Unrepresentable time knot", i};
                }
                long double multiplier = 1.0L;
                for (int k = 0; k <= DEGREE; ++k)
                {
                    coefficients.row(i * (DEGREE + 1) + k) = coefficient(controls, i, k, multiplier);
                    multiplier /= duration;
                }
            }
            if (!detail::allFinite(coefficients))
            {
                return {ErrorCode::NumericalFailure, "Nonfinite exported coefficients"};
            }
            out_poly.update(knots, coefficients, DEGREE + 1);
            return Status::success();
        }

        /** @brief 返回当前未加权能量，即使目标中的能量权重为零。仅复用独占投影缓冲。
         * @param variables 决策坐标。
         * @return 物理能量或输入、数值错误，不修改捕获快照。
         */
        StatusOr<double> energy(const Eigen::VectorXd &variables)
        {
            if (auto status = validateDecision(variables); !status)
            {
                return status;
            }
            const double scale = timeScale(variables);
            projectControls(variables, scale);
            double sum = 0;
            for (int segment = 0; segment < n_; ++segment)
            {
                const RowVector origin = controls_.row(segment + S - 1);
                for (const auto &row : energy_rows_[segment])
                {
                    sum += energyProjection(segment, row, origin).squaredNorm();
                }
            }
            const double value = scaledEnergy<Spline>(sum, scale);
            if (!std::isfinite(value))
            {
                return Status{ErrorCode::NumericalFailure, "Nonfinite energy"};
            }
            return value;
        }

        /** @brief 按合并接缝的梯形规则只读访问物理状态，独占投影缓冲。
         * @param variables 决策坐标。
         * @param[in,out] visitor 同步调用 visitor(info,state)，参数只在回调内有效，返回 Status 或 void。
         * @return 输入、投影或访问器错误。保留已有捕获快照。
         */
        template <class Visitor>
        Status visitQuadrature(const Eigen::VectorXd &variables, Visitor &&visitor)
        {
            if (auto status = validateDecision(variables); !status)
            {
                return status;
            }
            const TimeScale time(timeScale(variables), timeScaleDerivative(variables));
            projectControls(variables, time.scale);
            for (int index = 0; index < quadratureNodeCount(); ++index)
            {
                const auto info = sampleInfo(index, time.scale);
                const State state = projectState(nodes_[index], time);
                if (!detail::allFinite(state) || !std::isfinite(info.trajectory_time))
                {
                    return {ErrorCode::NumericalFailure, "Nonfinite sample state", index};
                }
                if constexpr (std::is_void_v<decltype(visitor(info, state))>)
                {
                    visitor(info, state);
                }
                else if (Status status = visitor(info, state); !status)
                {
                    return status;
                }
            }
            return {};
        }

        /** @brief 使用共享的一阶求值协议。
         * @param variables 决策坐标。
         * @param[out] gradient 独占梯度，不能与输入重叠。
         * @param[in,out] callback 同步借用的节点代价或 nullptr。
         * @return 代价与状态，失败清零梯度并返回正无穷代价。
         */
        template <class Callback>
        EvaluationResult evaluate(const Eigen::VectorXd &variables, Eigen::VectorXd &gradient,
                                  Callback &&callback)
        {
            EvaluationResult result;
            result.status = evaluate(variables, callback, result.cost, gradient);
            return result;
        }

        /** @brief Evaluate cost and exact first derivatives.
         * @param x Finite decision vector of decisionSize() entries.
         * @param cb Callable (const BSplineSampleInfo &, const State &, Output &) -> Status.
         *       Pass nullptr to evaluate only the built-in energy and time costs.
         * @param[out] out_cost Weighted cost, or infinity on failure.
         * @param[out] out_grad Overwritten decision partials, cleared on failure. Must not alias x.
         */
        template <class Callback>
        Status evaluate(const Eigen::VectorXd &x, Callback &&cb, double &out_cost, Eigen::VectorXd &out_grad)
        {
            return evaluateImpl<void>(x, cb, out_cost, out_grad, nullptr);
        }

        /** @brief Evaluate once and assemble a positive semidefinite Gauss-Newton model.
         * @tparam Model Supplies reset(m,b,p), addBandLower(i,j,value), addTailCross(t,i,value)
         *       and addTailLower(t,u,value) using zero-based block-local indices.
         * @note The energy control block is exact. Sample curvature uses the physical
         *       state Jacobian at fixed node fraction and the current quadrature measure.
         *       Ignore the model on failure. Matching output and model sizes reuse storage.
         */
        template <class Model, class Callback>
        Status evaluateWithModel(const Eigen::VectorXd &x, Callback &&cb, double &out_cost,
                                 Eigen::VectorXd &out_grad, Model &model)
        {
            return evaluateImpl<Model>(x, cb, out_cost, out_grad, &model);
        }

        /** @brief Evaluate a trial and retain its active curvature without assembling a model.
         * @note Same callback and outputs as evaluate(). Preparation reserves capture.terms_per_node terms
         * per quadrature node, shared across nodes and term types. Exhaustion returns ResourceLimit. A new
         * capture attempt or prepare() invalidates the preceding capture. Ordinary evaluations and exports
         * leave a successful snapshot unchanged.
         */
        template <class Callback>
        Status evaluateCapture(const Eigen::VectorXd &x, Callback &&cb, double &out_cost, Eigen::VectorXd &out_grad)
        {
            captured_.valid = false;
            captured_.count = 0;
            if (isPrepared() && !options_.capture.enabled)
            {
                out_cost = std::numeric_limits<double>::infinity();
                out_grad.setZero(decisionSize());
                return {ErrorCode::InvalidState, "Curvature capture disabled"};
            }
            return evaluateImpl<void, true>(x, cb, out_cost, out_grad, nullptr);
        }

        /** @brief Assemble the last successfully captured trial without invoking a callback.
         * @tparam Model Same protocol as evaluateWithModel(). Matching storage is reused.
         * @return InvalidState if no successful capture is available. May be called repeatedly.
         */
        template <class Model>
        Status assembleCapturedModel(Model &model) const
        {
            if (!isPrepared() || !captured_.valid)
            {
                return {ErrorCode::InvalidState, "No captured B-spline evaluation"};
            }
            model.reset(bandSize(), halfBandwidth(), options_.optimize_time ? 1 : 0);
            const auto &time = captured_.time;
            if (options_.energy_weight > 0.0)
            {
                const double weight = options_.energy_weight * std::pow(time.scale, -DEGREE);
                addEnergyBand(weight, model);
                if (options_.optimize_time)
                {
                    for (int segment = 0; segment < n_; ++segment)
                    {
                        for (int r = 0; r < S; ++r)
                        {
                            addEnergyTail(segment, energy_rows_[segment][r], captured_.energy_values.row(segment * S + r),
                                          captured_.boundary, time, weight, model);
                        }
                    }
                }
            }
            for (std::size_t i = 0; i < captured_.count; ++i)
            {
                const auto &record = captured_.terms[i];
                const auto &node = nodes_[record.node];
                const auto &state = captured_.states[record.node];
                std::visit([&](const auto &term)
                {
                    addCurvature(node, state, time, captured_.boundary, term, model);
                }, record.term);
            }
            return Status::success();
        }

    private:
        static bool sameDuration(double a, double b)
        {
            return std::abs(a - b) <= 32.0 * std::numeric_limits<double>::epsilon() * std::max(a, b);
        }

        /** @brief 将自由控制点与由时间决定的端点写入复用缓冲。
         * @param variables 已验证决策。
         * @param scale 平均段时长（秒）。
         */
        void projectControls(const Eigen::VectorXd &variables, double scale)
        {
            if (moving_ && options_.optimize_time)
            {
                writeBoundary(scale, controls_, &boundary_derivative_);
            }
            writeFreeControls(variables, controls_);
        }

        /** @brief 生成合并求积点的物理时间和权重。
         * @param index 节点序号。
         * @param scale 平均段时长（秒）。
         * @return 秒制节点元数据。
         */
        BSplineSampleInfo sampleInfo(int index, double scale) const
        {
            const auto &node = nodes_[index];
            return {index,
                    node.segment,
                    node.step,
                    node.alpha,
                    options_.ratios[node.segment] * scale,
                    start_time_ + scale * node.time,
                    node.weight * scale};
        }

        /** @brief 以局部原点消除平移对能量投影的影响。
         * @param segment 原段索引。
         * @param row 归一化求积行。
         * @param origin 局部控制点原点。
         * @return 未乘物理时间倍率的能量残量。
         */
        RowVector energyProjection(int segment, const Weights &row, const RowVector &origin) const
        {
            RowVector value = RowVector::Zero();
            for (int i = 0; i <= DEGREE; ++i)
            {
                value += row[i] * (controls_.row(segment + i) - origin);
            }
            return value;
        }

        /** @brief Share each local control difference across all four derivative rows. */
        State projectState(const Node &node, const TimeScale &time) const
        {
            const RowVector origin = controls_.row(node.segment + S - 1);
            State state = State::Zero();
            for (int i = 0; i <= DEGREE; ++i)
            {
                const RowVector delta = controls_.row(node.segment + i) - origin;
                for (int r = 0; r < 4; ++r)
                {
                    state.row(r) += node.basis[r][i] * delta;
                }
            }
            state.row(0) += origin;
            for (int r = 1; r < 4; ++r)
            {
                state.row(r) *= time.powers[r];
            }
            return state;
        }

        /** @brief Project just the moving clamps onto one normalized derivative row. */
        RowVector boundaryPartial(int segment, const Weights &row, const BoundaryRows &boundary) const
        {
            RowVector partial = RowVector::Zero();
            const int stop = S + numFreeControls();
            for (int i = 0; i < S - segment; ++i)
            {
                partial += row[i] * boundary.row(segment + i);
            }
            for (int i = std::max(0, stop - segment); i <= DEGREE; ++i)
            {
                partial += row[i] * boundary.row(segment + i - numFreeControls());
            }
            return partial;
        }

        /** @brief Exact free-control block of the energy Hessian. */
        template <class Model>
        void addEnergyBand(double weight, Model &model) const
        {
            const int stop = S + numFreeControls();
            for (int j = S; j < stop; ++j)
            {
                for (int i = j; i <= std::min(j + DEGREE, stop - 1); ++i)
                {
                    const double h = 2.0 * weight * energy_band_[j][i - j];
                    for (int d = 0; d < DIM; ++d)
                    {
                        model.addBandLower((i - S) * DIM + d, (j - S) * DIM + d, h);
                    }
                }
            }
        }

        /** @brief Pull back the time column of sqrt(weight) s^(-degree/2) L P(s). */
        template <class Model>
        void addEnergyTail(int segment, const Weights &row, const RowVector &value, const BoundaryRows &boundary,
                           const TimeScale &time, double weight, Model &model) const
        {
            RowVector partial = (-0.5 * DEGREE / time.scale) * value;
            if (moving_)
            {
                partial += boundaryPartial(segment, row, boundary);
            }
            partial *= time.ds;
            model.addTailLower(0, 0, 2.0 * weight * partial.squaredNorm());
            const int stop = std::min(segment + DEGREE + 1, S + numFreeControls());
            for (int j = std::max(segment, S); j < stop; ++j)
            {
                const double factor = 2.0 * weight * row[j - segment];
                for (int d = 0; d < DIM; ++d)
                {
                    model.addTailCross(0, (j - S) * DIM + d, factor * partial(d));
                }
            }
        }

        /** @brief 一阶导数和可选曲率共享能量投影。
         * @param time 平均秒数、坐标导数和逆幂。
         * @param[in,out] model 本次借用的模型，仅一阶或捕获时为空。
         * @return 加权能量。
         */
        template <bool Record, class Model>
        double accumulateEnergy(const TimeScale &time, Model *model)
        {
            if (options_.energy_weight == 0.0)
            {
                return 0.0;
            }
            const double weight = options_.energy_weight * std::pow(time.scale, -DEGREE);
            if constexpr (!std::is_void_v<Model>)
            {
                addEnergyBand(weight, *model);
            }
            double sum = 0.0;
            for (int segment = 0; segment < n_; ++segment)
            {
                const RowVector origin = controls_.row(segment + S - 1);
                for (int r = 0; r < S; ++r)
                {
                    const auto &row = energy_rows_[segment][r];
                    const RowVector value = energyProjection(segment, row, origin);
                    sum += value.squaredNorm();
                    for (int j = 0; j <= DEGREE; ++j)
                    {
                        gc_.row(segment + j) += (2.0 * weight * row[j]) * value;
                    }
                    if (!options_.optimize_time)
                    {
                        continue;
                    }
                    if constexpr (Record)
                    {
                        captured_.energy_values.row(segment * S + r) = value;
                    }
                    else if constexpr (!std::is_void_v<Model>)
                    {
                        addEnergyTail(segment, row, value, boundary_derivative_, time, weight, *model);
                    }
                }
            }
            return weight * sum;
        }

        /** @brief Scatter a rank-one update in storage-column order for contiguous band writes. */
        template <class Model>
        void scatterNormal(int base, int count, const double *jacobian, double weight, double tpart,
                           Model &model) const
        {
            for (int j = 0; j < count; ++j)
            {
                const double value = weight * jacobian[j];
                for (int i = j; i < count; ++i)
                {
                    model.addBandLower(base + i, base + j, value * jacobian[i]);
                }
                if (options_.optimize_time)
                {
                    model.addTailCross(0, base + j, value * tpart);
                }
            }
            if (options_.optimize_time)
            {
                model.addTailLower(0, 0, weight * tpart * tpart);
            }
        }

        /** @brief Add one nonzero state row to a scalar residual's time partial. */
        template <class Normal>
        void addTimePartial(const Node &node, const State &state, const TimeScale &time, const BoundaryRows &boundary,
                            int r, const Normal &normal, double &tpart) const
        {
            tpart -= (r / time.scale) * normal.dot(state.row(r));
            if (moving_)
            {
                tpart += time.powers[r] * normal.dot(boundaryPartial(node.segment, node.basis[r], boundary));
            }
        }

        /** @brief General residual coupling any subset of position through jerk. */
        template <class Model>
        void addCurvature(const Node &node, const State &state, const TimeScale &time, const BoundaryRows &boundary,
                          const GeneralTerm &term, Model &model) const
        {
            const int first = std::max(S, node.segment);
            const int stop = std::min(S + numFreeControls(), node.segment + DEGREE + 1);
            std::array<double, (DEGREE + 1) * DIM> jacobian{};
            double tpart = term.trajectory_time * node.time;
            for (int r = 0; r < 4; ++r)
            {
                const auto partial = term.jacobian.row(r);
                if ((partial.array() == 0.0).all())
                {
                    continue;
                }
                for (int j = first; j < stop; ++j)
                {
                    const double entry = time.powers[r] * node.basis[r][j - node.segment];
                    for (int d = 0; d < DIM; ++d)
                    {
                        jacobian[(j - first) * DIM + d] += entry * partial(d);
                    }
                }
                if (options_.optimize_time)
                {
                    addTimePartial(node, state, time, boundary, r, partial, tpart);
                }
            }
            scatterNormal((first - S) * DIM, (stop - first) * DIM, jacobian.data(),
                          node.weight * time.scale * term.weight, tpart * time.ds, model);
        }

        /** @brief Single-row residual, with no zero filling or scans of the other state rows. */
        template <class Model>
        void addCurvature(const Node &node, const State &state, const TimeScale &time, const BoundaryRows &boundary,
                          const DerivativeTerm &term, Model &model) const
        {
            const int first = std::max(S, node.segment);
            const int stop = std::min(S + numFreeControls(), node.segment + DEGREE + 1);
            const int r = term.order;
            std::array<double, (DEGREE + 1) * DIM> jacobian;
            for (int j = first; j < stop; ++j)
            {
                const double entry = time.powers[r] * node.basis[r][j - node.segment];
                for (int d = 0; d < DIM; ++d)
                {
                    jacobian[(j - first) * DIM + d] = entry * term.normal(d);
                }
            }
            double tpart = term.trajectory_time * node.time;
            if (options_.optimize_time)
            {
                addTimePartial(node, state, time, boundary, r, term.normal, tpart);
            }
            scatterNormal((first - S) * DIM, (stop - first) * DIM, jacobian.data(),
                          node.weight * time.scale * term.weight, tpart * time.ds, model);
        }

        /** @brief Each control pair contributes a scalar times the spatial identity. */
        template <class Model>
        void addCurvature(const Node &node, const State &state, const TimeScale &time, const BoundaryRows &boundary,
                          const IsotropicTerm &term, Model &model) const
        {
            const int first = std::max(S, node.segment);
            const int stop = std::min(S + numFreeControls(), node.segment + DEGREE + 1);
            const int r = term.order;
            const double weight = node.weight * time.scale * term.weight;
            const auto &row = node.basis[r];
            Weights entries;
            for (int j = first; j < stop; ++j)
            {
                entries[j - first] = time.powers[r] * row[j - node.segment];
            }
            for (int j = first; j < stop; ++j)
            {
                const double factor = weight * entries[j - first];
                for (int i = j; i < stop; ++i)
                {
                    const double value = factor * entries[i - first];
                    for (int d = 0; d < DIM; ++d)
                    {
                        model.addBandLower((i - S) * DIM + d, (j - S) * DIM + d, value);
                    }
                }
            }
            if (!options_.optimize_time)
            {
                return;
            }
            RowVector tpart = (-r / time.scale) * state.row(r);
            if (moving_)
            {
                tpart += time.powers[r] * boundaryPartial(node.segment, row, boundary);
            }
            tpart *= time.ds;
            for (int j = first; j < stop; ++j)
            {
                const double factor = weight * entries[j - first];
                for (int d = 0; d < DIM; ++d)
                {
                    model.addTailCross(0, (j - S) * DIM + d, factor * tpart(d));
                }
            }
            for (int d = 0; d < DIM; ++d)
            {
                model.addTailLower(0, 0, weight * tpart(d) * tpart(d));
            }
        }

        /** @brief Check the active prefixes, then capture or scatter them in the same order. */
        template <bool Record, class Model>
        Status processTerms(int index, const State &state, const TimeScale &time, const Output &output, Model *model)
        {
            const int count = output.term_count + output.derivative_term_count + output.isotropic_term_count;
            if (count == 0)
            {
                return Status::success();
            }
            if constexpr (Record)
            {
                if (static_cast<std::size_t>(count) > captured_.terms.size() - captured_.count)
                {
                    return {ErrorCode::ResourceLimit, "B-spline curvature capture buffer full", index};
                }
                captured_.states[index] = state;
            }
            const auto consume = [&](const auto &term)
            {
                if constexpr (Record)
                {
                    captured_.append(index, term);
                }
                else
                {
                    addCurvature(nodes_[index], state, time, boundary_derivative_, term, *model);
                }
            };
            for (int i = 0; i < output.term_count; ++i)
            {
                const auto &term = output.terms[i];
                if (!std::isfinite(term.weight) || term.weight < 0.0 ||
                    !detail::allFinite(term.jacobian) || !std::isfinite(term.trajectory_time))
                {
                    return {ErrorCode::InvalidInput, "Invalid sample curvature", index};
                }
                consume(term);
            }
            for (int i = 0; i < output.derivative_term_count; ++i)
            {
                const auto &term = output.derivative_terms[i];
                if (term.order < 0 || term.order > 3 || !std::isfinite(term.weight) || term.weight < 0.0 ||
                    !detail::allFinite(term.normal) || !std::isfinite(term.trajectory_time))
                {
                    return {ErrorCode::InvalidInput, "Invalid single-derivative curvature", index};
                }
                consume(term);
            }
            for (int i = 0; i < output.isotropic_term_count; ++i)
            {
                const auto &term = output.isotropic_terms[i];
                if (term.order < 0 || term.order > 3 || !std::isfinite(term.weight) || term.weight < 0.0)
                {
                    return {ErrorCode::InvalidInput, "Invalid isotropic curvature", index};
                }
                consume(term);
            }
            return Status::success();
        }

        /** @brief 汇总节点偏导，再统一反传边界。
         * @param[in,out] cb 同步借用的节点目标。
         * @param time 本轮秒制尺度和导数。
         * @param[in,out] cost 累计代价。
         * @param[in,out] scale_grad 对时间尺度的累计偏导。
         * @param[in,out] model 仅本次借用的模型，一阶或捕获模式为空。
         * @return 目标、数值或曲率容量错误，正常完成返回成功。
         */
        template <bool Record, class Model, class Callback>
        Status integrate(Callback &cb, const TimeScale &time, double &cost, double &scale_grad, Model *model)
        {
            Output output;
            for (int index = 0; index < quadratureNodeCount(); ++index)
            {
                const auto &node = nodes_[index];
                const auto info = sampleInfo(index, time.scale);
                const double weight = info.weight;
                const State state = projectState(node, time);
                if (!detail::allFinite(state) || !std::isfinite(info.trajectory_time))
                {
                    return {ErrorCode::NumericalFailure, "Nonfinite sample state", index};
                }
                // Only the counted prefixes are live. Appending overwrites each reused slot.
                output.cost = 0.0;
                output.grad.setZero();
                output.trajectory_time = 0.0;
                output.term_count = 0;
                output.derivative_term_count = 0;
                output.isotropic_term_count = 0;
                if (Status status = cb(info, state, output); !status)
                {
                    if (status.index < 0)
                    {
                        status.index = index;
                    }
                    return status;
                }
                if (!std::isfinite(output.cost) || !detail::allFinite(output.grad) ||
                    !std::isfinite(output.trajectory_time))
                {
                    return {ErrorCode::NumericalFailure, "Nonfinite sample output", index};
                }
                if (output.term_count < 0 || output.term_count > Output::kCapacity ||
                    output.derivative_term_count < 0 || output.derivative_term_count > Output::kCapacity ||
                    output.isotropic_term_count < 0 || output.isotropic_term_count > Output::kCapacity)
                {
                    return {ErrorCode::ResourceLimit, "Invalid curvature count", index};
                }
                cost += weight * output.cost;
                if (options_.optimize_time)
                {
                    scale_grad += node.weight * output.cost + weight * node.time * output.trajectory_time;
                }
                for (int r = 0; r < 4; ++r)
                {
                    const auto partial = output.grad.row(r);
                    if ((partial.array() == 0.0).all())
                    {
                        continue;
                    }
                    if (options_.optimize_time && r > 0)
                    {
                        scale_grad -= node.weight * r * partial.dot(state.row(r));
                    }
                    const double factor = weight * time.powers[r];
                    for (int j = 0; j <= DEGREE; ++j)
                    {
                        gc_.row(node.segment + j) += (factor * node.basis[r][j]) * partial;
                    }
                }
                if constexpr (Record || !std::is_void_v<Model>)
                {
                    if (const Status status = processTerms<Record>(index, state, time, output, model); !status)
                    {
                        return status;
                    }
                }
            }
            return Status::success();
        }

        /** @brief 按编译期模式执行投影、求积和梯度反传。
         * @param x 有限决策坐标。
         * @param[in,out] cb 同步目标或 nullptr。
         * @param[out] out_cost 失败时返回正无穷。
         * @param[out] out_grad 失败清零的决策梯度。
         * @param[in,out] model 调用期间借用的模型，一阶或捕获模式为空。
         * @return 输入、回调或数值错误，成功捕获后方可重放。
         */
        template <class Model, bool Record = false, class Callback>
        Status evaluateImpl(const Eigen::VectorXd &x, Callback &cb, double &out_cost,
                            Eigen::VectorXd &out_grad, Model *model)
        {
            out_cost = std::numeric_limits<double>::infinity();
            out_grad.setZero(decisionSize());
            if (const Status status = validateDecision(x); !status)
            {
                return status;
            }
            if constexpr (!std::is_void_v<Model>)
            {
                model->reset(bandSize(), halfBandwidth(), options_.optimize_time ? 1 : 0);
            }
            const double scale = timeScale(x);
            const double ds = timeScaleDerivative(x);
            projectControls(x, scale);
            gc_.setZero();
            const TimeScale time(scale, ds);
            const double energy = accumulateEnergy<Record>(time, model);
            double cost = energy + options_.duration_weight * (n_ * scale);
            double scale_grad = options_.duration_weight * n_ - DEGREE * energy / scale;
            if constexpr (!std::is_same_v<std::decay_t<Callback>, std::nullptr_t>)
            {
                if (const Status status = integrate<Record>(cb, time, cost, scale_grad, model); !status)
                {
                    return status;
                }
            }
            if (options_.optimize_time)
            {
                if (moving_)
                {
                    // All energy and sample forces now share this single chain rule.
                    for (int i = 0; i < 2 * S; ++i)
                    {
                        scale_grad += gc_.row(boundaryIndex(i)).dot(boundary_derivative_.row(i));
                    }
                }
                out_grad(bandSize()) = scale_grad * ds;
            }
            for (int i = 0; i < numFreeControls(); ++i)
            {
                out_grad.template segment<DIM>(i * DIM) = gc_.row(i + S).transpose();
            }
            if (!std::isfinite(cost) || !detail::allFinite(out_grad))
            {
                out_grad.setZero();
                return {ErrorCode::NumericalFailure, "Nonfinite B-spline objective or gradient"};
            }
            if constexpr (Record)
            {
                captured_.time = time;
                if (moving_ && options_.optimize_time)
                {
                    captured_.boundary = boundary_derivative_;
                }
                captured_.valid = true;
            }
            out_cost = cost;
            return Status::success();
        }
    };
} // namespace SplineTrajectory

#endif // SPLINE_BSPLINE_HPP
