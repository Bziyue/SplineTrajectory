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

/** @file SplineTrajectory.hpp
 * @brief Owning piecewise polynomials and independent cubic, quintic and septic splines.
 */

#ifndef SPLINE_TRAJECTORY_HPP
#define SPLINE_TRAJECTORY_HPP

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace SplineTrajectory
{
    /** @brief Recoverable input, state, resource and numerical failures across the library. */
    enum class ErrorCode
    {
        Ok,
        InvalidInput,
        DimensionMismatch,
        InvalidState,
        OutOfRange,
        ResourceLimit,
        NumericalFailure,
        NotPrepared,
        SamplingNotPrepared,
        GradientMismatch
    };

    /** @brief Allocation-free operation status; diagnostic text has static storage duration. */
    struct [[nodiscard]] Status
    {
        ErrorCode code = ErrorCode::Ok;
        int index = -1;
        const char *message = "";

        /** @brief Construct success without allocating. */
        constexpr Status() noexcept = default;

        /** @brief Describe a failure or success without owning dynamic text.
         * @param value Error category.
         * @param text Non-null immutable static text.
         * @param location Relevant segment, sample or input index; -1 when not applicable.
         */
        constexpr Status(ErrorCode value, const char *text, int location = -1) noexcept
            : code(value), index(location), message(text)
        {
        }

        /** @brief Check success.
         * @return True exactly when the error code is Ok.
         */
        constexpr bool ok() const noexcept
        {
            return code == ErrorCode::Ok;
        }

        /** @brief Check success in a condition.
         * @return Same as ok().
         */
        constexpr explicit operator bool() const noexcept
        {
            return ok();
        }

        /** @brief Construct success.
         * @return An allocation-free successful status.
         */
        static constexpr Status success() noexcept
        {
            return {};
        }
    };

    /** @brief An owned successful value or a failure; only T itself may allocate.
     * @tparam T Owned value type. Check ok() before accessing value(); no exceptions are
     *       used for access-contract violations. Independent objects are reentrant.
     */
    template <class T>
    class [[nodiscard]] StatusOr
    {
        Status status_;
        std::optional<T> value_;

    public:
        /** @brief Copy a successful value.
         * @param value Value copied into this result.
         */
        StatusOr(const T &value) : value_(value)
        {
        }

        /** @brief Move a successful value into this result.
         * @param value Owned source value.
         */
        StatusOr(T &&value) : value_(std::move(value))
        {
        }

        /** @brief Own a failure without constructing T.
         * @param status Non-success status; passing success violates the constructor contract.
         */
        StatusOr(Status status) : status_(status)
        {
            assert(!status.ok());
        }

        /** @brief Inspect success.
         * @return True when an owned value is present.
         */
        bool ok() const noexcept
        {
            return value_.has_value();
        }

        /** @brief Inspect success in a condition.
         * @return Same as ok().
         */
        explicit operator bool() const noexcept
        {
            return ok();
        }

        /** @brief Inspect status.
         * @return Status valid independently of the result's lifetime.
         */
        Status status() const noexcept
        {
            return status_;
        }

        /** @brief Borrow the successful value.
         * @return Reference valid until this result changes.
         * @pre ok() is true; concurrent mutation is not allowed.
         */
        const T &value() const &
        {
            assert(ok());
            return *value_;
        }

        /** @brief Borrow the successful value for exclusive mutation.
         * @return Reference valid until this result changes.
         * @pre ok() is true.
         */
        T &value() &
        {
            assert(ok());
            return *value_;
        }

        /** @brief Move the successful value out.
         * @return Rvalue reference to owned storage.
         * @pre ok() is true; the caller must finish moving before this result is destroyed.
         */
        T &&value() &&
        {
            assert(ok());
            return std::move(*value_);
        }
    };

    namespace detail
    {
        /** @brief Check dense numeric buffers without an early-exit branch per coefficient.
         * @param values Borrowed dense Eigen object; strided references are supported.
         * @return True exactly when every entry is finite, including empty buffers.
         * @note Integer flags allow the compiler to vectorize the scan with ordinary CPU
         *       instructions; no fast-math assumptions, allocation or shared writes are used.
         */
        template <class Derived>
        inline bool allFinite(const Eigen::DenseBase<Derived> &values)
        {
            unsigned int nonfinite = 0;
            if constexpr (Derived::Flags & Eigen::LinearAccessBit)
            {
                // Owned buffers expose one contiguous scan, including row-major 3D matrices.
                for (Eigen::Index i = 0; i < values.size(); ++i)
                {
                    nonfinite |= !std::isfinite(values.derived().coeff(i));
                }
            }
            else
            {
                for (Eigen::Index outer = 0; outer < values.outerSize(); ++outer)
                {
                    for (Eigen::Index inner = 0; inner < values.innerSize(); ++inner)
                    {
                        const auto value = Derived::IsRowMajor ? values.derived().coeff(outer, inner)
                                                               : values.derived().coeff(inner, outer);
                        nonfinite |= !std::isfinite(value);
                    }
                }
            }
            return nonfinite == 0;
        }
    } // namespace detail

    /** @brief Cost and explicit status for callbacks and optimizer evaluations.
     * @note The optimizer clears the decision gradient and returns infinity on failure.
     *       Callbacks report failures directly; any partial output from a failed callback is discarded.
     */
    struct [[nodiscard]] EvaluationResult
    {
        double cost = std::numeric_limits<double>::infinity();
        Status status{ErrorCode::NotPrepared, "No successful evaluation"};

        /** @brief Check the evaluation status.
         * @return True on success.
         */
        bool ok() const noexcept
        {
            return status.ok();
        }

        /** @brief Test the result in a condition.
         * @return True when the operation succeeded.
         */
        explicit operator bool() const noexcept
        {
            return ok();
        }
    };

    /** @brief Owning finite-difference diagnostics; never part of normal objective evaluation. */
    struct GradientCheckResult
    {
        Status status{ErrorCode::NotPrepared, "No successful evaluation"};
        Eigen::VectorXd analytical;
        Eigen::VectorXd numerical;
        double error_norm = std::numeric_limits<double>::infinity();
        double relative_error = std::numeric_limits<double>::infinity();
        double max_absolute_error = std::numeric_limits<double>::infinity();
        Eigen::Index max_error_index = -1;

        /** @brief Test the result in a condition.
         * @return True when the operation succeeded.
         */
        explicit operator bool() const noexcept
        {
            return static_cast<bool>(status);
        }
    };

    /** @brief 中心差分的坐标步长、绝对验收容差和相对误差分母下界。 */
    struct GradientCheckOptions
    {
        double absolute_step = 1e-6;
        double relative_step = 0.0;
        double absolute_tolerance = 1e-4;
        double relative_scale_floor = 1e-9;

        /** @brief 校验差分尺度。
         * @return 至少一种步长为正且容差和分母下界有限为正时成功。
         */
        bool isValid() const noexcept
        {
            return std::isfinite(absolute_step) && absolute_step >= 0 && std::isfinite(relative_step) &&
                   relative_step >= 0 && (absolute_step > 0 || relative_step > 0) &&
                   std::isfinite(absolute_tolerance) && absolute_tolerance > 0 &&
                   std::isfinite(relative_scale_floor) && relative_scale_floor > 0;
        }
    };

    /** @brief 用中心差分检查梯度，扰动失败后也重评基准点。诊断向量独立分配。
     * @param x 有限基准坐标。
     * @param[in,out] evaluate 同步独占调用 evaluate(x, gradient)，返回 EvaluationResult。
     * @param options 差分尺度和绝对二范数验收条件。
     * @return 独立的绝对及相对误差，求值失败、不可表示或超差时附错误状态。
     */
    template <class Evaluate>
    GradientCheckResult checkGradient(const Eigen::VectorXd &x, Evaluate &&evaluate,
                                      const GradientCheckOptions &options = {})
    {
        GradientCheckResult result;
        if (!options.isValid() || !detail::allFinite(x))
        {
            result.status = {ErrorCode::InvalidInput, "Invalid gradient check options or coordinates"};
            return result;
        }
        result.analytical.resize(x.size());
        result.numerical.setZero(x.size());
        const auto base = evaluate(x, result.analytical);
        result.status = base.status;
        if (!base)
        {
            return result;
        }
        if (result.analytical.size() != x.size() || !std::isfinite(base.cost) ||
            !detail::allFinite(result.analytical))
        {
            result.status = {ErrorCode::NumericalFailure, "Invalid base cost or gradient"};
            return result;
        }
        Eigen::VectorXd perturbed = x;
        Eigen::VectorXd scratch(x.size());
        for (Eigen::Index i = 0; i < x.size(); ++i)
        {
            // 两侧都必须能与基准坐标区分。
            const double step = std::max(options.absolute_step, options.relative_step * std::abs(x(i)));
            const double upper = x(i) + step;
            const double lower = x(i) - step;
            if (!(upper > x(i) && lower < x(i)) || !std::isfinite(upper - lower))
            {
                result.status = {ErrorCode::NumericalFailure, "Unrepresentable finite-difference step",
                                 static_cast<int>(i)};
                break;
            }
            perturbed(i) = upper;
            const auto plus = evaluate(perturbed, scratch);
            if (!plus)
            {
                result.status = plus.status;
                break;
            }
            perturbed(i) = lower;
            const auto minus = evaluate(perturbed, scratch);
            if (!minus)
            {
                result.status = minus.status;
                break;
            }
            result.numerical(i) = (plus.cost - minus.cost) / (upper - lower);
            perturbed(i) = x(i);
        }

        // 任何一次扰动都可能改写缓存，返回前恢复基准点。
        const auto restored = evaluate(x, scratch);
        if (!restored)
        {
            result.status = restored.status;
        }
        if (!result.status)
        {
            return result;
        }
        const Eigen::VectorXd difference = result.analytical - result.numerical;
        result.error_norm = difference.stableNorm();
        result.relative_error =
            result.error_norm / std::max(options.relative_scale_floor, result.analytical.stableNorm());
        result.max_absolute_error =
            difference.size() ? difference.cwiseAbs().maxCoeff(&result.max_error_index) : 0.0;
        if (!std::isfinite(result.error_norm) || !std::isfinite(result.relative_error))
        {
            result.status = {ErrorCode::NumericalFailure, "Nonfinite gradient difference"};
        }
        else if (result.error_norm > options.absolute_tolerance)
        {
            result.status = {ErrorCode::GradientMismatch, "Analytical and numerical gradients differ"};
        }
        return result;
    }

    /** @brief 检查使用三参数求值协议的参数化。
     * @param[in,out] optimizer 独占的已准备工作区。
     * @param x 基准决策向量。
     * @param[in,out] objective 借用至基准点恢复完成的目标。
     * @param step 绝对扰动步长。
     * @param tolerance 绝对二范数容差。
     * @return 差分诊断或求值、超差错误。
     */
    template <class Optimizer, class Objective>
    GradientCheckResult checkGradients(Optimizer &optimizer, const Eigen::VectorXd &x, Objective &objective,
                                       double step = 1e-6, double tolerance = 1e-4)
    {
        return checkGradient(x, [&](const Eigen::VectorXd &point, Eigen::VectorXd &gradient)
        { return optimizer.evaluate(point, gradient, objective); }, {step, 0.0, tolerance});
    }

    /** @brief 无状态的 C² 正时间映射。调用方保证输入在可表示域内。 */
    struct SmoothPositiveTime
    {
        /** @brief 将无量纲坐标映射到正半轴。
         * @param tau 有限坐标。
         * @return 正时长（秒）。
         */
        static double forward(double tau) noexcept
        {
            if (tau > 0.0)
            {
                return (0.5 * tau + 1.0) * tau + 1.0;
            }
            const double denominator = (0.5 * tau - 1.0) * tau + 1.0;
            return std::isfinite(denominator) ? 1.0 / denominator : (2.0 / tau) / tau;
        }

        /** @brief 反解物理时间坐标。
         * @param seconds 有限正时长（秒）。
         * @return 无量纲坐标。
         */
        static double inverse(double seconds) noexcept
        {
            if (seconds > 1.0)
            {
                if (seconds > std::numeric_limits<double>::max() / 2)
                {
                    return std::sqrt(seconds - 0.5) * std::sqrt(2.0) - 1.0;
                }
                return std::sqrt(2.0 * seconds - 1.0) - 1.0;
            }
            if (seconds < std::numeric_limits<double>::min())
            {
                return 1.0 - std::sqrt(2.0) / std::sqrt(seconds);
            }
            return 1.0 - std::sqrt(2.0 / seconds - 1.0);
        }

        /** @brief 求时间对坐标的导数，避免负半轴分母平方溢出。
         * @param tau 有限坐标。
         * @return 秒对坐标的导数。
         */
        static double derivative(double tau) noexcept
        {
            if (tau > 0.0)
            {
                return tau + 1.0;
            }
            const double phi = forward(tau);
            return (1.0 - tau) * phi * phi;
        }

        /** @brief 将时长偏导反传至决策坐标。
         * @param tau 前向坐标。
         * @param duration_s 映射所得秒数，解析导数只依赖坐标。
         * @param partial 对秒数的偏导。
         * @return 坐标偏导。
         */
        static double backward(double tau, double duration_s, double partial) noexcept
        {
            (void)duration_s;
            return partial * derivative(tau);
        }
    };

    /** @brief 带开下界的时间映射，拒绝舍入到下界的值。 */
    struct PositiveDurationMap
    {
        double floor_s = 0.0;

        /** @brief 校验时长下界。
         * @return 下界有限非负时为真。
         */
        bool isValid() const noexcept
        {
            return std::isfinite(floor_s) && floor_s >= 0;
        }

        /** @brief 解码并检查加法舍入。
         * @param tau 无量纲坐标。
         * @return 严格超过下限的秒数，或输入、表示范围错误。
         */
        StatusOr<double> forward(double tau) const noexcept
        {
            if (!isValid() || !std::isfinite(tau))
            {
                return Status{ErrorCode::InvalidInput, "Invalid duration map or coordinate"};
            }
            const double seconds = floor_s + SmoothPositiveTime::forward(tau);
            if (!std::isfinite(seconds) || !(seconds > floor_s))
            {
                return Status{ErrorCode::NumericalFailure, "Unrepresentable duration"};
            }
            return seconds;
        }

        /** @brief 将时长编码为决策坐标，不投影到可行域。
         * @param duration_s 有限物理时长（秒）。
         * @return 可解码坐标，或越界、不可表示错误。
         */
        StatusOr<double> inverse(double duration_s) const noexcept
        {
            if (!isValid() || !std::isfinite(duration_s) || !(duration_s > floor_s))
            {
                return Status{ErrorCode::InvalidInput, "Duration must exceed floor"};
            }
            const double tau = SmoothPositiveTime::inverse(duration_s - floor_s);
            if (const auto decoded = forward(tau); !decoded)
            {
                return decoded.status();
            }
            return tau;
        }

        /** @brief 固定偏移不改变导数。
         * @param tau 前向坐标。
         * @param duration_s 物理时长（秒）。
         * @param partial 时长偏导。
         * @return 决策坐标偏导。
         */
        double backward(double tau, double duration_s, double partial) const noexcept
        {
            return SmoothPositiveTime::backward(tau, duration_s, partial);
        }
    };

    namespace detail
    {
        /** @brief 安全累计数组负载，拒绝乘加越界。
         * @param[in,out] bytes 已累计的字节数。
         * @param count 元素数。
         * @param width 单个元素字节数。
         * @return 成功时累加，溢出时保持原值。
         */
        inline bool addStorage(std::size_t &bytes, std::size_t count, std::size_t width) noexcept
        {
            if (count && width > (std::numeric_limits<std::size_t>::max() - bytes) / count)
            {
                return false;
            }
            bytes += count * width;
            return true;
        }
    }

    // Piecewise polynomials and shared input/output types.

    template <typename T>
    using SplineVector = std::vector<T, Eigen::aligned_allocator<T>>;

    /** @brief Physical derivatives at one endpoint; positions belong to the waypoint matrix. */
    template <int DIM>
    struct EndpointDerivatives
    {
        using Vector = Eigen::Matrix<double, DIM, 1>;
        Vector v = Vector::Zero();
        Vector a = Vector::Zero();
        Vector j = Vector::Zero();
    };

    /** @brief Endpoint derivatives: cubic uses v, quintic uses v/a, septic uses v/a/j.
     * @note Higher input fields are ignored by lower-degree splines; their energy gradient fields are zero.
     */
    template <int DIM>
    struct BoundaryConditions
    {
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        using Vector = Eigen::Matrix<double, DIM, 1>;
        EndpointDerivatives<DIM> start, end;

        /** @brief Clamp physical endpoint derivatives, setting unspecified orders to zero. */
        BoundaryConditions() = default;

        /** @brief Clamp physical endpoint derivatives, setting unspecified orders to zero.
         * @param start_vel Initial velocity in source coordinates with seconds as the time unit.
         * @param end_vel Final velocity in source coordinates with seconds as the time unit.
         */
        BoundaryConditions(const Vector &start_vel, const Vector &end_vel) : start{start_vel}, end{end_vel}
        {
        }

        /** @brief Clamp physical endpoint derivatives, setting unspecified orders to zero.
         * @param start_vel Initial velocity in source coordinates with seconds as the time unit.
         * @param start_acc Initial acceleration in source coordinates with seconds as the time unit.
         * @param end_vel Final velocity in source coordinates with seconds as the time unit.
         * @param end_acc Final acceleration in source coordinates with seconds as the time unit.
         */
        BoundaryConditions(const Vector &start_vel, const Vector &start_acc, const Vector &end_vel,
                           const Vector &end_acc)
            : start{start_vel, start_acc}, end{end_vel, end_acc}
        {
        }

        /** @brief Clamp physical endpoint derivatives, setting unspecified orders to zero.
         * @param start_vel Initial velocity in source coordinates with seconds as the time unit.
         * @param start_acc Initial acceleration in source coordinates with seconds as the time unit.
         * @param start_jerk Initial jerk in source coordinates with seconds as the time unit.
         * @param end_vel Final velocity in source coordinates with seconds as the time unit.
         * @param end_acc Final acceleration in source coordinates with seconds as the time unit.
         * @param end_jerk Final jerk in source coordinates with seconds as the time unit.
         */
        BoundaryConditions(const Vector &start_vel, const Vector &start_acc, const Vector &start_jerk,
                           const Vector &end_vel, const Vector &end_acc, const Vector &end_jerk)
            : start{start_vel, start_acc, start_jerk}, end{end_vel, end_acc, end_jerk}
        {
        }
    };

    enum class Deriv : int
    {
        Pos = 0,
        Vel = 1,
        Acc = 2,
        Jerk = 3,
        Snap = 4,
        Crackle = 5,
        Pop = 6
    };

    /** @brief Physical derivative order, accepting named and general nonnegative orders. */
    class DerivativeOrder
    {
        int value_ = 0;

    public:
        /** @brief Select a physical derivative order, defaulting to position. */
        constexpr DerivativeOrder() noexcept = default;

        /** @brief Select a physical derivative order, defaulting to position.
         * @param value Named or numeric nonnegative derivative order.
         */
        constexpr DerivativeOrder(int value) noexcept : value_(value)
        {
        }

        /** @brief Select a physical derivative order, defaulting to position.
         * @param value Named or numeric nonnegative derivative order.
         */
        constexpr DerivativeOrder(Deriv value) noexcept : value_(static_cast<int>(value))
        {
        }

        /** @brief Read the numeric order.
         * @return Zero for position and a positive integer for a derivative.
         */
        constexpr int value() const noexcept
        {
            return value_;
        }

        /** @brief Compare two physical derivative orders.
         * @param left First derivative order.
         * @param right Second derivative order.
         * @return True for equal orders.
         */
        friend constexpr bool operator==(DerivativeOrder left, DerivativeOrder right) noexcept
        {
            return left.value_ == right.value_;
        }

        /** @brief Compare two physical derivative orders.
         * @param left First derivative order.
         * @param right Second derivative order.
         * @return True for different orders.
         */
        friend constexpr bool operator!=(DerivativeOrder left, DerivativeOrder right) noexcept
        {
            return !(left == right);
        }
    };

    namespace detail
    {
        template <int DIM, int DEGREE>
        class SplineKernel;

        template <int DIM, int Degree>
        struct KnotEquations;
    }

    /** @brief Owning piecewise polynomial in caller-defined coordinates and seconds.
     * @tparam DIM Positive spatial dimension.
     * @tparam MaxCoefficients Compile-time coefficient capacity, or Eigen::Dynamic.
     * @note Rows are piece-major, then ascending powers of local physical time. Actual
     *       coefficient count may be smaller than capacity. Const queries never write
     *       shared state. Updates invalidate every borrowed segment, iterator and sampler.
     *       Callers guarantee finite inputs, valid orders/indices and matching input/output shapes.
     *       Knots must be strictly increasing, with at least one piece; coefficient count and total
     *       rows must fit capacity and int indices. These input preconditions are not checked.
     *       Owning queries return values; output-reference queries return void. Querying requires an
     *       initialized polynomial, asserted at entry. Query and coefficient-transform arithmetic is not scanned for overflow;
     *       callers guarantee a representable working range, including any extrapolation.
     *       Borrowed samplers/segments require an initialized immutable source and return values directly.
     *       Source mutation invalidates these views. Allocation
     *       failures and external callback exceptions are not translated into library statuses.
     */
    template <int DIM, int MaxCoefficients = Eigen::Dynamic>
    class PPolyND
    {
    public:
        static_assert(DIM > 0, "Spatial dimension must be positive");
        static_assert(MaxCoefficients == Eigen::Dynamic || MaxCoefficients > 0,
                      "Coefficient capacity must be positive or dynamic");
        static constexpr int kDimension = DIM;
        static constexpr int kMaxCoefficients = MaxCoefficients;
        using Vector = Eigen::Matrix<double, DIM, 1>;
        using RowVector = Eigen::Matrix<double, 1, DIM>;
        static constexpr int kMatrixOptions = (DIM == 1) ? Eigen::ColMajor : Eigen::RowMajor;
        using CoefficientMatrix = Eigen::Matrix<double, Eigen::Dynamic, DIM, kMatrixOptions>;
        using PointMatrix = CoefficientMatrix;
        /** @brief Owned single-time values indexed by physical derivative order, including position. */
        template <int MAX_DERIVATIVE>
        using Derivatives = std::array<Vector, MAX_DERIVATIVE + 1>;
        /** @brief Owned batch matrices indexed by derivative order, with one row per query time. */
        template <int MAX_DERIVATIVE>
        using DerivativeBatch = std::array<PointMatrix, MAX_DERIVATIVE + 1>;
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    private:
        static constexpr bool kHasFixedCapacity = (MaxCoefficients != Eigen::Dynamic);
        static constexpr int kCapacity = MaxCoefficients;

        std::vector<double> breakpoints_;
        CoefficientMatrix coefficients_;
        int num_segments_{0};
        int num_coeffs_{0};
        bool is_initialized_{false};

        static constexpr int kStaticFactorMaxOrder = 8;
        using DerivativeFactorTable =
            std::array<std::array<double, kStaticFactorMaxOrder>, kStaticFactorMaxOrder>;

        /** @brief Tabulate falling factorials for common monomial degrees.
         * @return Derivative multipliers indexed by power and derivative order.
         */
        static constexpr DerivativeFactorTable makeStaticDerivativeFactorTable()
        {
            DerivativeFactorTable table{};
            for (int n = 0; n < kStaticFactorMaxOrder; ++n)
            {
                table[n][0] = 1.0;
                double acc = 1.0;
                for (int k = 1; k <= n; ++k)
                {
                    acc *= static_cast<double>(n - k + 1);
                    table[n][k] = acc;
                }
            }
            return table;
        }
        static constexpr DerivativeFactorTable kStaticDerivativeFactorTable_ =
            makeStaticDerivativeFactorTable();

        /** @brief Compute a falling factorial for an in-range derivative.
         * @param n Nonnegative monomial power.
         * @param k Derivative order in [0, n].
         * @return n!/(n-k)!; callers establish the index bounds before entering this helper.
         */
        inline double derivativeFactor(int n, int k) const
        {
            if (n >= 0 && n < kStaticFactorMaxOrder && k >= 0 && k <= n)
            {
                return kStaticDerivativeFactorTable_[n][k];
            }
            double factor = 1.0;
            for (int i = 0; i < k; ++i)
            {
                factor *= n - i;
            }
            return factor;
        }

        // Safe power range where t^2 (Count <= 4) or t^4 (Count <= 8) stays normal and finite.
        static constexpr double kEstrinMinPower = 1e-300;
        static constexpr double kEstrinMaxPower = 1e300;

        EIGEN_ALWAYS_INLINE static bool isUnlikely(bool cond) noexcept
        {
#if defined(__GNUC__) || defined(__clang__)
            return __builtin_expect(cond, 0);
#else
            return cond;
#endif
        }

        EIGEN_ALWAYS_INLINE static bool isEstrinPowerSafe(double t, double highest_power) noexcept
        {
            return ((highest_power >= kEstrinMinPower) & (highest_power <= kEstrinMaxPower)) | (t == 0.0);
        }

        EIGEN_ALWAYS_INLINE static bool isFiniteSum(double sum) noexcept
        {
            return (sum - sum) == 0.0;
        }

        /** @brief Scalar binary64 Estrin polynomial evaluation for 1..8 coefficients. */
        template <int Rem, typename CoeffFn>
        EIGEN_ALWAYS_INLINE static double evalEstrinScalar(double t, double t2, double t4, CoeffFn &&c)
        {
            static_assert(Rem >= 1 && Rem <= 8);
            if constexpr (Rem == 1)
            {
                return c(0);
            }
            else if constexpr (Rem == 2)
            {
                return c(0) + t * c(1);
            }
            else if constexpr (Rem == 3)
            {
                return (c(0) + t * c(1)) + t2 * c(2);
            }
            else if constexpr (Rem == 4)
            {
                return (c(0) + t * c(1)) + t2 * (c(2) + t * c(3));
            }
            else if constexpr (Rem == 5)
            {
                return ((c(0) + t * c(1)) + t2 * (c(2) + t * c(3))) + t4 * c(4);
            }
            else if constexpr (Rem == 6)
            {
                return ((c(0) + t * c(1)) + t2 * (c(2) + t * c(3))) + t4 * (c(4) + t * c(5));
            }
            else if constexpr (Rem == 7)
            {
                return ((c(0) + t * c(1)) + t2 * (c(2) + t * c(3))) +
                       t4 * ((c(4) + t * c(5)) + t2 * c(6));
            }
            else
            {
                return ((c(0) + t * c(1)) + t2 * (c(2) + t * c(3))) +
                       t4 * ((c(4) + t * c(5)) + t2 * (c(6) + t * c(7)));
            }
        }

        template <int Count, int Order>
        EIGEN_ALWAYS_INLINE Vector evaluateSegmentEstrinStatic(int segment_idx, double t, double t2,
                                                               double t4) const
        {
            constexpr int kRem = Count - Order;
            if constexpr (kRem <= 0)
            {
                return Vector::Zero();
            }
            else
            {
                const double *base = coefficients_.data() + (segment_idx * Count + Order) * DIM;
                Vector out;
                for (int axis = 0; axis < DIM; ++axis)
                {
                    out[axis] = evalEstrinScalar<kRem>(t, t2, t4, [&](int i) -> double {
                        return kStaticDerivativeFactorTable_[Order + i][Order] * base[i * DIM + axis];
                    });
                }
                return out;
            }
        }

        /** @brief Inline Horner fallback when fixed-capacity Estrin sees extreme t or non-finite output. */
        template <int Count>
        EIGEN_ALWAYS_INLINE Vector evaluateSegmentHornerFallback(int segment_idx, double t, int derivative_order) const
        {
            const int count = Count == Eigen::Dynamic ? num_coeffs_ : Count;
            if (derivative_order >= count)
            {
                return Vector::Zero();
            }

            const int base_row = segment_idx * count;
            Vector result = derivativeFactor(count - 1, derivative_order) *
                            coefficients_.row(base_row + count - 1).transpose();
            for (int k = count - 2; k >= derivative_order; --k)
            {
                result = result * t +
                         derivativeFactor(k, derivative_order) * coefficients_.row(base_row + k).transpose();
            }
            return result;
        }

        /** @brief Evaluate one piece with Estrin's scheme (fixed degrees <= 7) or Horner's rule.
         * @param segment_idx Valid piece index in this polynomial.
         * @param t Local physical time in seconds, measured from the piece's left endpoint.
         * @param derivative_order Physical derivative order; out-of-degree orders produce zero.
         * @return Derivative in the caller's coordinates; the source must remain unmodified.
         */
        template <int Count>
        EIGEN_ALWAYS_INLINE Vector evaluateSegmentHorner(int segment_idx, double t, int derivative_order) const
        {
            assert(derivative_order >= 0);
            if constexpr (Count != Eigen::Dynamic && Count <= 8)
            {
                if (derivative_order >= Count)
                {
                    return Vector::Zero();
                }
                const double t2 = t * t;
                const double t4 = (Count > 4) ? (t2 * t2) : t2;
                Vector out = Vector::Zero();
                switch (derivative_order)
                {
                case 0:
                    out = evaluateSegmentEstrinStatic<Count, 0>(segment_idx, t, t2, t4);
                    break;
                case 1:
                    if constexpr (Count > 1)
                        out = evaluateSegmentEstrinStatic<Count, 1>(segment_idx, t, t2, t4);
                    break;
                case 2:
                    if constexpr (Count > 2)
                        out = evaluateSegmentEstrinStatic<Count, 2>(segment_idx, t, t2, t4);
                    break;
                case 3:
                    if constexpr (Count > 3)
                        out = evaluateSegmentEstrinStatic<Count, 3>(segment_idx, t, t2, t4);
                    break;
                case 4:
                    if constexpr (Count > 4)
                        out = evaluateSegmentEstrinStatic<Count, 4>(segment_idx, t, t2, t4);
                    break;
                case 5:
                    if constexpr (Count > 5)
                        out = evaluateSegmentEstrinStatic<Count, 5>(segment_idx, t, t2, t4);
                    break;
                case 6:
                    if constexpr (Count > 6)
                        out = evaluateSegmentEstrinStatic<Count, 6>(segment_idx, t, t2, t4);
                    break;
                case 7:
                    if constexpr (Count > 7)
                        out = evaluateSegmentEstrinStatic<Count, 7>(segment_idx, t, t2, t4);
                    break;
                default:
                    return Vector::Zero();
                }
                if (isUnlikely(!(isEstrinPowerSafe(t, t4) & isFiniteSum(out.sum()))))
                {
                    return evaluateSegmentHornerFallback<Count>(segment_idx, t, derivative_order);
                }
                return out;
            }

            const int count = Count == Eigen::Dynamic ? num_coeffs_ : Count;
            if (derivative_order >= count)
            {
                return Vector::Zero();
            }

            const int base_row = segment_idx * count;
            Vector result = derivativeFactor(count - 1, derivative_order) *
                            coefficients_.row(base_row + count - 1).transpose();
            for (int k = count - 2; k >= derivative_order; --k)
            {
                result = result * t +
                         derivativeFactor(k, derivative_order) * coefficients_.row(base_row + k).transpose();
            }
            return result;
        }

        /** @brief Select a fixed bound only when actual degree fills the static capacity.
         * @param segment_idx Valid piece index.
         * @param t Local physical seconds.
         * @param derivative_order Nonnegative physical derivative order.
         * @return Owned derivative; reduced-degree and dynamic polynomials use their actual count.
         */
        EIGEN_ALWAYS_INLINE Vector evaluateSegmentHorner(int segment_idx, double t, int derivative_order) const
        {
            if constexpr (kHasFixedCapacity)
            {
                if (num_coeffs_ == kCapacity)
                {
                    return evaluateSegmentHorner<kCapacity>(segment_idx, t, derivative_order);
                }
            }
            return evaluateSegmentHorner<Eigen::Dynamic>(segment_idx, t, derivative_order);
        }

        /** @brief Evaluate all requested derivatives of an already located piece.
         * @tparam MAX_DERIVATIVE Nonnegative highest physical derivative order.
         * @param segment Valid piece index in this initialized polynomial.
         * @param local_time Physical time in seconds from the piece's left endpoint.
         * @return Owned derivative array in source coordinates, with zeros above degree.
         * @note No allocation or source mutation occurs; concurrent reads are independent.
         */
        template <int MAX_DERIVATIVE>
        Derivatives<MAX_DERIVATIVE> evaluateSegmentDerivatives(int segment, double local_time) const
        {
            static_assert(MAX_DERIVATIVE >= 0, "Derivative order must be nonnegative");
            Derivatives<MAX_DERIVATIVE> values;
            if constexpr (kHasFixedCapacity && kCapacity <= 8)
            {
                if (num_coeffs_ == kCapacity)
                {
                    const double t2 = local_time * local_time;
                    const double t4 = (kCapacity > 4) ? (t2 * t2) : t2;
                    values[0] = evaluateSegmentEstrinStatic<kCapacity, 0>(segment, local_time, t2, t4);
                    double check_sum = values[0].sum();
                    if constexpr (MAX_DERIVATIVE >= 1)
                    {
                        values[1] = evaluateSegmentEstrinStatic<kCapacity, 1>(segment, local_time, t2, t4);
                        check_sum += values[1].sum();
                    }
                    if constexpr (MAX_DERIVATIVE >= 2)
                    {
                        values[2] = evaluateSegmentEstrinStatic<kCapacity, 2>(segment, local_time, t2, t4);
                        check_sum += values[2].sum();
                    }
                    if constexpr (MAX_DERIVATIVE >= 3)
                    {
                        values[3] = evaluateSegmentEstrinStatic<kCapacity, 3>(segment, local_time, t2, t4);
                        check_sum += values[3].sum();
                    }
                    if (isUnlikely(!(isEstrinPowerSafe(local_time, t4) & isFiniteSum(check_sum))))
                    {
                        for (int d = 0; d <= MAX_DERIVATIVE; ++d)
                        {
                            values[d] = evaluateSegmentHornerFallback<kCapacity>(segment, local_time, d);
                        }
                        return values;
                    }
                    for (int d = 4; d <= MAX_DERIVATIVE; ++d)
                    {
                        values[d] = evaluateSegmentHorner<kCapacity>(segment, local_time, d);
                    }
                    return values;
                }
            }
            for (int d = 0; d <= MAX_DERIVATIVE; ++d)
            {
                values[d] = evaluateSegmentHorner(segment, local_time, d);
            }
            return values;
        }

        // Eight doubles fit a 512-bit register. Eigen splits the block on narrower targets.
        static constexpr int kWideBlock = 8;
        static constexpr int kNarrowBlock = kWideBlock / 2;

        template <int Width>
        using TimeBlock = Eigen::Array<double, Width, 1>;

        /** @brief Check whether a full block can share the first query's polynomial.
         * @param segment Piece selected for the first query.
         * @param times Borrowed block of finite physical query times in seconds.
         * @return True when every query uses this piece, including endpoint extrapolation.
         */
        template <int Width>
        bool fitsSegment(int segment, const Eigen::Map<const TimeBlock<Width>> &times) const
        {
            // Reject most sparse and shuffled blocks before loading the entire vector.
            const double last = times[Width - 1];
            const bool check_left = segment > 0;
            const bool check_right = segment + 1 < num_segments_;
            if ((check_left && last < breakpoints_[segment]) ||
                (check_right && last >= breakpoints_[segment + 1]))
            {
                return false;
            }

            // Shuffled queries can leave this piece and return before the last sample.
            return (!check_left || (times >= breakpoints_[segment]).all()) &&
                   (!check_right || (times < breakpoints_[segment + 1]).all());
        }

        /** @brief Evaluate a fixed-length Estrin tree across a SIMD time block. */
        template <int Rem, int Width, typename CoeffFn>
        EIGEN_ALWAYS_INLINE static TimeBlock<Width> evalEstrinBlock(const TimeBlock<Width> &t,
                                                                    const TimeBlock<Width> &t2,
                                                                    const TimeBlock<Width> &t4,
                                                                    CoeffFn &&c)
        {
            static_assert(Rem >= 1 && Rem <= 8);
            if constexpr (Rem == 1)
            {
                return TimeBlock<Width>::Constant(c(0));
            }
            else if constexpr (Rem == 2)
            {
                return c(0) + t * c(1);
            }
            else if constexpr (Rem == 3)
            {
                return (c(0) + t * c(1)) + t2 * c(2);
            }
            else if constexpr (Rem == 4)
            {
                return (c(0) + t * c(1)) + t2 * (c(2) + t * c(3));
            }
            else if constexpr (Rem == 5)
            {
                return ((c(0) + t * c(1)) + t2 * (c(2) + t * c(3))) + t4 * c(4);
            }
            else if constexpr (Rem == 6)
            {
                return ((c(0) + t * c(1)) + t2 * (c(2) + t * c(3))) + t4 * (c(4) + t * c(5));
            }
            else if constexpr (Rem == 7)
            {
                return ((c(0) + t * c(1)) + t2 * (c(2) + t * c(3))) +
                       t4 * ((c(4) + t * c(5)) + t2 * c(6));
            }
            else
            {
                return ((c(0) + t * c(1)) + t2 * (c(2) + t * c(3))) +
                       t4 * ((c(4) + t * c(5)) + t2 * (c(6) + t * c(7)));
            }
        }

        template <int Count, int Order, int Width, class Matrix>
        EIGEN_ALWAYS_INLINE bool writeTimeBlockStatic(int segment, const TimeBlock<Width> &local,
                                                      const TimeBlock<Width> &local2,
                                                      const TimeBlock<Width> &local4,
                                                      Eigen::Index first, Matrix &output) const
        {
            constexpr int kRem = Count - Order;
            if constexpr (kRem <= 0)
            {
                output.template middleRows<Width>(first).setZero();
                return true;
            }
            else
            {
                const double *base = coefficients_.data() + (segment * Count + Order) * DIM;
                TimeBlock<Width> acc = TimeBlock<Width>::Zero();
                for (int axis = 0; axis < DIM; ++axis)
                {
                    TimeBlock<Width> value = evalEstrinBlock<kRem>(local, local2, local4, [&](int i) -> double {
                        return kStaticDerivativeFactorTable_[Order + i][Order] * base[i * DIM + axis];
                    });
                    acc += value;
                    output.col(axis).template segment<Width>(first) = value.matrix();
                }
                return isFiniteSum(acc.sum());
            }
        }

        template <int Count, int Width, class Matrix>
        inline void writeTimeBlockHornerFallback(int segment, const TimeBlock<Width> &local, int order,
                                                 Eigen::Index first, Matrix &output) const
        {
            const int count = Count == Eigen::Dynamic ? num_coeffs_ : Count;
            if (order >= count)
            {
                output.template middleRows<Width>(first).setZero();
                return;
            }

            const int base = segment * count;
            const int last = count - 1;
            for (int axis = 0; axis < DIM; ++axis)
            {
                TimeBlock<Width> value = TimeBlock<Width>::Constant(derivativeFactor(last, order) *
                                                                    coefficients_(base + last, axis));
                for (int power = last - 1; power >= order; --power)
                {
                    value = value * local + derivativeFactor(power, order) * coefficients_(base + power, axis);
                }
                output.col(axis).template segment<Width>(first) = value.matrix();
            }
        }

        /** @brief Evaluate one derivative at several local times with Estrin (fixed degrees <= 7) or Horner.
         * @tparam Count Actual coefficient count or Eigen::Dynamic for a runtime degree.
         * @param segment Common source piece.
         * @param local Local physical times in seconds for this piece.
         * @param order Nonnegative physical derivative order.
         * @param first First destination row.
         * @param[out] output Pre-sized batch matrix with one column per spatial coordinate.
         */
        template <int Count, int Width, class Matrix>
        EIGEN_ALWAYS_INLINE void writeTimeBlock(int segment, const TimeBlock<Width> &local, int order,
                                                Eigen::Index first, Matrix &output) const
        {
            if constexpr (Count != Eigen::Dynamic && Count <= 8)
            {
                if (order >= Count)
                {
                    output.template middleRows<Width>(first).setZero();
                    return;
                }
                const TimeBlock<Width> local2 = local * local;
                const TimeBlock<Width> local4 = (Count > 4) ? (local2 * local2) : local2;
                bool ok = true;
                switch (order)
                {
                case 0:
                    ok = writeTimeBlockStatic<Count, 0>(segment, local, local2, local4, first, output);
                    break;
                case 1:
                    if constexpr (Count > 1)
                        ok = writeTimeBlockStatic<Count, 1>(segment, local, local2, local4, first, output);
                    break;
                case 2:
                    if constexpr (Count > 2)
                        ok = writeTimeBlockStatic<Count, 2>(segment, local, local2, local4, first, output);
                    break;
                case 3:
                    if constexpr (Count > 3)
                        ok = writeTimeBlockStatic<Count, 3>(segment, local, local2, local4, first, output);
                    break;
                case 4:
                    if constexpr (Count > 4)
                        ok = writeTimeBlockStatic<Count, 4>(segment, local, local2, local4, first, output);
                    break;
                case 5:
                    if constexpr (Count > 5)
                        ok = writeTimeBlockStatic<Count, 5>(segment, local, local2, local4, first, output);
                    break;
                case 6:
                    if constexpr (Count > 6)
                        ok = writeTimeBlockStatic<Count, 6>(segment, local, local2, local4, first, output);
                    break;
                case 7:
                    if constexpr (Count > 7)
                        ok = writeTimeBlockStatic<Count, 7>(segment, local, local2, local4, first, output);
                    break;
                default:
                    return;
                }
                const bool fast_safe = (local4.minCoeff() >= kEstrinMinPower) & (local4.maxCoeff() <= kEstrinMaxPower);
                if (isUnlikely(!(ok & (fast_safe ||
                                       (((local4 >= kEstrinMinPower) && (local4 <= kEstrinMaxPower)) || (local == 0.0))
                                           .all()))))
                {
                    writeTimeBlockHornerFallback<Count>(segment, local, order, first, output);
                }
                return;
            }

            const int count = Count == Eigen::Dynamic ? num_coeffs_ : Count;
            if (order >= count)
            {
                output.template middleRows<Width>(first).setZero();
                return;
            }

            const int base = segment * count;
            const int last = count - 1;
            for (int axis = 0; axis < DIM; ++axis)
            {
                TimeBlock<Width> value = TimeBlock<Width>::Constant(derivativeFactor(last, order) *
                                                                    coefficients_(base + last, axis));
                for (int power = last - 1; power >= order; --power)
                {
                    value = value * local + derivativeFactor(power, order) * coefficients_(base + power, axis);
                }
                output.col(axis).template segment<Width>(first) = value.matrix();
            }
        }

        /** @brief Evaluate a block only if all queries use the same piece.
         * @param segment Piece selected by the first time in the block.
         * @param times Borrowed block of finite physical query times in seconds.
         * @param first_order Lowest physical derivative order.
         * @param first First output row for this block.
         * @param[out] output Exclusive, pre-sized matrices, unchanged for a mixed block.
         * @return True if every requested derivative has been written for this block.
         */
        template <int Width, class Matrix, std::size_t Orders>
        EIGEN_ALWAYS_INLINE bool tryWriteBlock(int segment, const Eigen::Map<const TimeBlock<Width>> &times,
                                               int first_order, Eigen::Index first,
                                               std::array<Matrix, Orders> &output) const
        {
            if (!fitsSegment(segment, times))
            {
                return false;
            }

            // Share the local times across axes and derivative orders.
            const TimeBlock<Width> local = times - breakpoints_[segment];
            for (int d = 0; d < static_cast<int>(Orders); ++d)
            {
                if (kHasFixedCapacity && num_coeffs_ == kCapacity)
                {
                    writeTimeBlock<kCapacity>(segment, local, first_order + d, first, output[d]);
                }
                else
                {
                    writeTimeBlock<Eigen::Dynamic>(segment, local, first_order + d, first, output[d]);
                }
            }
            return true;
        }

        /** @brief Locate a block of queries using independent binary searches on one knot vector.
         * @param times Borrowed finite times in seconds, in any order.
         * @return Piece indices in input order. Interior knots select the piece on the right.
         * @note Searching only interior knots extends the first and last pieces for extrapolation.
         */
        template <int Width>
        std::array<int, Width> findSegments(const Eigen::Map<const TimeBlock<Width>> &times) const
        {
            std::array<int, Width> pieces{};
            int span = num_segments_;
            while (span > 1)
            {
                // Keep ceil(span / 2) candidates on both branches. Only the starting
                // index depends on the query, so every lane takes the same number of steps.
                const int half = span / 2;
                for (int lane = 0; lane < Width; ++lane)
                {
                    const int candidate = pieces[lane] + half;
                    if (breakpoints_[candidate] <= times[lane])
                    {
                        pieces[lane] = candidate;
                    }
                }
                span -= half;
            }
            return pieces;
        }

        /** @brief Write the derivatives of an individual query in a mixed block or tail.
         * @param segment Piece containing the query.
         * @param time Physical query time in seconds on the polynomial's axis.
         * @param first_order Lowest requested derivative order.
         * @param row Output row corresponding to the query.
         * @param[out] output Pre-sized derivative matrices with exclusive write access.
         */
        template <class Matrix, std::size_t Orders>
        EIGEN_ALWAYS_INLINE void writeBatchRow(int segment, double time, int first_order, Eigen::Index row,
                                               std::array<Matrix, Orders> &output) const
        {
            const double local = time - breakpoints_[segment];
            for (int d = 0; d < static_cast<int>(Orders); ++d)
            {
                output[d].row(row) = evaluateSegmentHorner(segment, local, first_order + d).transpose();
            }
        }

        /** @brief Evaluate blocks of consecutive queries while preserving their input order.
         * @tparam Width Number of times evaluated together for a shared piece.
         * @param times Borrowed sequence of finite physical query times in seconds.
         * @param single_order Order for one output. Multiple outputs always start with position.
         * @param[out] output Pre-sized, disjoint matrices indexed by derivative offset.
         * @param segment Previous piece index or -1 when no cursor is available.
         * @return Final piece index, or the incoming cursor for an empty batch.
         */
        template <int Width, class Matrix, std::size_t Orders>
        int sampleBlocks(const std::vector<double> &times, int single_order, std::array<Matrix, Orders> &output,
                         int segment) const
        {
            const int first_order = Orders == 1 ? single_order : 0;
            std::size_t index = 0;
            for (; times.size() - index >= Width; index += Width)
            {
                const Eigen::Map<const TimeBlock<Width>> block(times.data() + index);
                const Eigen::Index first = static_cast<Eigen::Index>(index);
                // The current or next piece is a cheap prediction for an ordered grid.
                // A miss is harmless because the interval check covers the entire block.
                if (segment < 0)
                {
                    segment = findSegment(block[0]);
                }
                else if (segment + 1 < num_segments_ && block[0] >= breakpoints_[segment + 1])
                {
                    ++segment;
                }

                if (tryWriteBlock(segment, block, first_order, first, output))
                {
                    continue;
                }

                // Mixed blocks share a search span, even for completely shuffled query times.
                const auto pieces = findSegments(block);
                for (int lane = 0; lane < Width; ++lane)
                {
                    segment = pieces[lane];
                    writeBatchRow(segment, block[lane], first_order, first + lane, output);
                }
            }

            // Read the last partial block one query at a time.
            for (; index < times.size(); ++index)
            {
                segment = findSegment(times[index], segment);
                writeBatchRow(segment, times[index], first_order, static_cast<Eigen::Index>(index), output);
            }
            return segment;
        }

        /** @brief Select a block size from the average number of samples per piece.
         * @param times Borrowed finite query times on the polynomial's time axis, in seconds.
         * @param single_order Order for one output. Multiple outputs always start with position.
         * @param[out] output Exclusive, pre-sized matrices indexed by derivative offset.
         * @param segment Previous piece or -1 on the first lookup.
         * @return Final piece index, or the existing cursor for an empty batch.
         */
        template <class Matrix, std::size_t Orders>
        int sampleBatch(const std::vector<double> &times, int single_order, std::array<Matrix, Orders> &output,
                        int segment) const
        {
            // Narrow blocks cross fewer knots on sparse grids. Both paths check every time.
            if (times.size() / kWideBlock < static_cast<std::size_t>(num_segments_))
            {
                return sampleBlocks<kNarrowBlock>(times, single_order, output, segment);
            }
            return sampleBlocks<kWideBlock>(times, single_order, output, segment);
        }

        /** @brief Evaluate a batch element using the previous element's piece as a lookup hint.
         * @param t Time on the polynomial's axis, in seconds; outside times extrapolate.
         * @param derivative_order Nonnegative physical derivative order, checked by the caller.
         * @param[in,out] segment Previous piece index, initially -1; updated for finite in-degree queries.
         * @return Owned derivative; derivatives above degree are zero.
         * @pre The source is initialized and the caller guarantees representable arithmetic.
         * @note Only the caller's hint changes; independent batches may read the same source.
         */
        EIGEN_ALWAYS_INLINE Vector evaluateWithHint(double t, int derivative_order, int &segment) const
        {
            if (derivative_order >= num_coeffs_)
            {
                return Vector::Zero();
            }
            segment = findSegment(t, segment);
            return evaluateSegmentHorner(segment, t - breakpoints_[segment], derivative_order);
        }

    public:
        /**
         * @brief Caller-owned evaluator with a segment cursor and current-piece derivative cache.
         * @tparam MAX_DERIVATIVE Highest supported derivative; zero supports position only.
         * @note Borrows its source, which must remain alive and unmodified. Source updates,
         *       assignment or moves invalidate this sampler. Each independent traversal owns
         *       a separate sampler; no query state is stored in the polynomial. Query order is
         *       unrestricted; nearby forward queries benefit most from cursor reuse.
         */
        template <int MAX_DERIVATIVE>
        class Sampler
        {
            static_assert(MAX_DERIVATIVE >= 0, "Derivative order must be nonnegative");
            using PieceMatrix = Eigen::Matrix<double, MaxCoefficients, DIM, kMatrixOptions>;
            const PPolyND *source_;
            std::array<PieceMatrix, MAX_DERIVATIVE + 1> coefficients_;
            int segment_ = -1;

            /** @brief Cache physical derivative coefficients for one source piece.
             * @param segment Valid source piece index; the source must remain unmodified.
             * @note Only this sampler's cursor and already allocated coefficient storage change.
             */
            void preparePiece(int segment)
            {
                segment_ = segment;
                const int count = source_->num_coeffs_;
                for (int d = 0; d <= MAX_DERIVATIVE && d < count; ++d)
                {
                    for (int k = d; k < count; ++k)
                    {
                        coefficients_[d].row(k - d) =
                            source_->derivativeFactor(k, d) * source_->coefficients_.row(segment * count + k);
                    }
                }
            }

            /** @brief Locate a finite query and refresh the cache only when its piece changes.
             * @param t Time on the valid source's axis, in seconds; outside times extrapolate.
             * @return Physical time in seconds relative to the selected piece's start.
             */
            double prepareQuery(double t)
            {
                const int segment = source_->findSegment(t, segment_);
                if (segment != segment_)
                {
                    preparePiece(segment);
                }
                return t - source_->breakpoints_[segment];
            }

            /** @brief Evaluate one cached derivative without locating or allocating.
             * @param local_time Physical time in seconds from the cached piece's start.
             * @param derivative_order Supported order in [0, MAX_DERIVATIVE].
             * @return Owned vector in the source coordinates, or zero above the source degree.
             * @note Requires a prepared piece. The sampler and source remain unmodified.
             */
            template <int Count>
            Vector evaluateCached(double local_time, int derivative_order) const
            {
                const int count = (Count == Eigen::Dynamic ? source_->num_coeffs_ : Count) - derivative_order;
                if (count <= 0)
                {
                    return Vector::Zero();
                }
                Vector value = coefficients_[derivative_order].row(count - 1).transpose();
                for (int k = count - 2; k >= 0; --k)
                {
                    value = value * local_time + coefficients_[derivative_order].row(k).transpose();
                }
                return value;
            }

            /** @brief Use a static loop bound for full-capacity pieces and actual count otherwise.
             * @param local_time Seconds relative to the cached piece.
             * @param derivative_order Order in [0, MAX_DERIVATIVE].
             * @return Owned derivative; requires a prepared immutable source piece.
             */
            Vector evaluateCached(double local_time, int derivative_order) const
            {
                if constexpr (kHasFixedCapacity)
                {
                    if (source_->num_coeffs_ == kCapacity)
                    {
                        return evaluateCached<kCapacity>(local_time, derivative_order);
                    }
                }
                return evaluateCached<Eigen::Dynamic>(local_time, derivative_order);
            }

        public:
            using Sample = Derivatives<MAX_DERIVATIVE>;
            using Batch = DerivativeBatch<MAX_DERIVATIVE>;

            /** @brief Bind an independent sampler without changing or warming the source.
             * @param source Initialized immutable polynomial; must outlive this sampler.
             * @pre Source validity is asserted here; subsequent queries rely on this lifetime contract.
             * @note Dynamic-capacity polynomials allocate piece storage here; fixed-capacity
             *       ones do not. Evaluation reuses this storage without allocating.
             */
            explicit Sampler(const PPolyND &source) : source_(&source)
            {
                assert(source.isValid() && "Sampler requires an initialized, immutable source");
                if constexpr (!kHasFixedCapacity)
                {
                    for (int d = 0; d <= MAX_DERIVATIVE && d < source.num_coeffs_; ++d)
                    {
                        coefficients_[d].resize(source.num_coeffs_ - d, DIM);
                    }
                }
            }

            /** @brief Prevent a dangling view into a temporary owner. */
            Sampler(PPolyND &&) = delete;

            /** @brief Prevent a dangling view into a temporary owner. */
            Sampler(const PPolyND &&) = delete;

            /** @brief Evaluate one physical derivative using this sampler's cursor and cache.
             * @param t Time on the source axis, in seconds; outside times extrapolate.
             * @param order Requested order in [0, MAX_DERIVATIVE].
             * @return Owned vector; derivatives above the source degree are zero.
             * @note Interior knots use the right piece. Requires exclusive access to this
             *       sampler and an unmodified source; no allocation occurs.
             */
            Vector evaluate(double t, DerivativeOrder order = Deriv::Pos)
            {
                const int derivative_order = order.value();
                assert(derivative_order >= 0 && derivative_order <= MAX_DERIVATIVE);
                const double local_time = prepareQuery(t);
                return evaluateCached(local_time, derivative_order);
            }

            /** @brief Evaluate physical derivatives 0..MAX_DERIVATIVE with one piece lookup.
             * @param t Time on the source axis, in seconds; outside times extrapolate.
             * @return Owned derivative array, with zero entries above degree.
             * @note Updates only this sampler's cursor/cache. Above-degree derivatives are zero;
             *       source lifetime, exclusive sampler access and knot rules match evaluate().
             */
            Sample evaluateDerivatives(double t)
            {
                Sample values;
                const double local_time = prepareQuery(t);
                for (int d = 0; d <= MAX_DERIVATIVE; ++d)
                {
                    values[d] = evaluateCached(local_time, d);
                }
                return values;
            }

            /** @brief Overwrite an owning batch matrix, resizing only when its shape changes.
             * @param times Query times on the source axis in seconds, in any order.
             * @param[out] output Exclusive matrix resized to one row per query, disjoint from the source.
             * @param order Physical derivative order within the supported range.
             * @note Matching storage is reused; values and cursor behavior match the Ref overload.
             */
            void evaluate(const std::vector<double> &times, PointMatrix &output,
                          DerivativeOrder order = Deriv::Pos)
            {
                output.resize(static_cast<Eigen::Index>(times.size()), DIM);
                evaluate(times, Eigen::Ref<PointMatrix>(output), order);
            }

            /** @brief Write one derivative for a batch while retaining the sampler's cursor.
             * @param times Query times on the source axis, in seconds, in any order.
             * @param[out] output Pre-sized view with times.size() rows and DIM columns.
             * @param order Supported physical derivative order; defaults to position.
             * @note No allocation or source mutation occurs. Per-query values follow evaluate();
             *       requires exclusive sampler/output access. Cursor state survives this call.
             */
            void evaluate(const std::vector<double> &times, Eigen::Ref<PointMatrix> output,
                          DerivativeOrder order = Deriv::Pos)
            {
                const int derivative_order = order.value();
                assert(derivative_order >= 0 && derivative_order <= MAX_DERIVATIVE);
                if (derivative_order >= source_->num_coeffs_)
                {
                    output.setZero();
                    return;
                }
                std::array<Eigen::Ref<PointMatrix>, 1> view{output};
                const int last = source_->sampleBatch(times, derivative_order, view, segment_);
                if (last != segment_)
                {
                    preparePiece(last);
                }
            }

            /** @brief Allocate a batch result and evaluate one supported derivative into it.
             * @param times Query times on the source axis, in seconds, in any order.
             * @param order Requested order in [0, MAX_DERIVATIVE].
             * @return Owning matrix with one row per time; values follow evaluate().
             * @note Updates this sampler's cursor/cache while leaving its source unmodified.
             */
            PointMatrix evaluate(const std::vector<double> &times, DerivativeOrder order = Deriv::Pos)
            {
                PointMatrix output;
                evaluate(times, output, order);
                return output;
            }

            /** @brief Write every supported derivative for a batch, locating each time once.
             * @param times Query times on the source axis, in seconds, in any order.
             * @param[out] output Owning matrices indexed by derivative order; resized to times.size()
             *        rows and DIM columns. Matrices must not alias source coefficient storage.
             * @note Matching storage is reused. Per-query values follow evaluateDerivatives(); only
             *       this sampler's cursor/cache and the caller's output change.
             */
            void evaluateDerivatives(const std::vector<double> &times, Batch &output)
            {
                for (auto &matrix : output)
                {
                    matrix.resize(static_cast<Eigen::Index>(times.size()), DIM);
                }
                const int last = source_->sampleBatch(times, 0, output, segment_);
                if (last != segment_)
                {
                    preparePiece(last);
                }
            }

            /** @brief Allocate a batch of every supported physical derivative.
             * @param times Query times on the source axis, in seconds, in any order.
             * @return Owning matrices indexed by derivative order, with one row per time.
             * @note Delegates to evaluateDerivatives(); the sampler's cursor is retained.
             */
            Batch evaluateDerivatives(const std::vector<double> &times)
            {
                Batch output;
                evaluateDerivatives(times, output);
                return output;
            }
        };

        /** @brief Create an independent sequential evaluator borrowing this polynomial.
         * @tparam MAX_DERIVATIVE Highest requested derivative; zero means position only.
         * @return Sampler valid while this polynomial remains alive and unmodified.
         * @note Construction never changes the polynomial and does not require prewarming.
         */
        template <int MAX_DERIVATIVE>
        Sampler<MAX_DERIVATIVE> makeSampler() const &
        {
            return Sampler<MAX_DERIVATIVE>(*this);
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        template <int MAX_DERIVATIVE>
        Sampler<MAX_DERIVATIVE> makeSampler() const && = delete;

        class Segment
        {
            friend class PPolyND;
            const PPolyND *parent_;
            int idx_;

            /** @brief Bind a piece of an initialized immutable source.
             * @param parent Non-null borrowed source, alive and unchanged for this view's lifetime.
             * @param idx Piece index in [0, parent->numSegments()).
             */
            Segment(const PPolyND *parent, int idx) : parent_(parent), idx_(idx)
            {
                assert(parent->isValid() && idx >= 0 && idx < parent->numSegments());
            }

        public:
            EIGEN_MAKE_ALIGNED_OPERATOR_NEW

            /** @brief Measure elapsed physical time.
             * @return Difference between end and start in seconds.
             */
            double duration() const
            {
                return parent_->breakpoints_[idx_ + 1] - parent_->breakpoints_[idx_];
            }

            /** @brief Inspect the first physical time.
             * @return Seconds on the trajectory axis.
             */
            double startTime() const
            {
                return parent_->breakpoints_[idx_];
            }

            /** @brief Inspect the last physical time.
             * @return Seconds on the trajectory axis.
             */
            double endTime() const
            {
                return parent_->breakpoints_[idx_ + 1];
            }

            /** @brief Locate this segment in the source polynomial.
             * @return Zero-based segment index.
             */
            int index() const
            {
                return idx_;
            }

            /** @brief Evaluate a derivative on this borrowed piece without locating a segment.
             * @param t Local physical seconds from this piece's start; extrapolation is allowed.
             * @param order Nonnegative physical derivative order.
             * @return Owned vector; the view requires a valid, unchanged source.
             * @pre The source remains alive and unchanged; arithmetic is representable.
             * @note Const queries are reentrant and do not allocate.
             */
            Vector evaluateLocal(double t, DerivativeOrder order = Deriv::Pos) const
            {
                const int derivative_order = order.value();
                return parent_->evaluateSegmentHorner(idx_, t, derivative_order);
            }

            /** @brief Borrow local physical-time coefficients in ascending powers.
             * @return Read-only rows valid until source mutation or destruction.
             */
            auto coefficients() const -> decltype(parent_->coefficients_.block(0, 0, 0, 0))
            {
                return parent_->coefficients_.block(idx_ * parent_->num_coeffs_, 0, parent_->num_coeffs_, DIM);
            }
        };

        /** @brief Random-access iterator over borrowed segment proxies; compare only within one source. */
        class ConstIterator
        {
            const PPolyND *ptr_ = nullptr;
            int idx_ = 0;

        public:
            using iterator_category = std::random_access_iterator_tag;
            using value_type = Segment;
            using difference_type = std::ptrdiff_t;
            using pointer = Segment *;
            using reference = Segment;

            /** @brief Create a segment cursor. A default cursor cannot be dereferenced. */
            ConstIterator() = default;

            /** @brief Create a segment cursor. A default cursor cannot be dereferenced.
             * @param ptr Non-null borrowed polynomial, alive and unmodified throughout iteration.
             * @param idx Position from the first segment through the past-the-end position.
             */
            ConstIterator(const PPolyND *ptr, int idx) : ptr_(ptr), idx_(idx)
            {
            }

            /** @brief Dereference a cursor before the end position.
             * @return Segment view borrowing the unchanged polynomial.
             */
            reference operator*() const
            {
                return Segment(ptr_, idx_);
            }

            class Proxy
            {
                Segment seg;

            public:
                /** @brief Keep a segment view alive for an arrow expression.
                 * @param s Read-only view of the current segment.
                 */
                Proxy(Segment s) : seg(s)
                {
                }

                /** @brief Borrow the segment stored in this proxy.
                 * @return Non-null pointer valid only while this proxy lives.
                 */
                const Segment *operator->() const
                {
                    return &seg;
                }
            };

            /** @brief Access the current segment through a temporary proxy.
             * @return Read-only proxy valid for this expression.
             */
            Proxy operator->() const
            {
                return Proxy(Segment(ptr_, idx_));
            }

            /** @brief Advance by one segment.
             * @return Reference to the updated iterator.
             */
            ConstIterator &operator++()
            {
                ++idx_;
                return *this;
            }

            /** @brief Advance by one segment.
             * @return Iterator value before the move.
             */
            ConstIterator operator++(int)
            {
                ConstIterator previous = *this;
                ++idx_;
                return previous;
            }

            /** @brief Retreat by one segment.
             * @return Reference to the updated iterator.
             */
            ConstIterator &operator--()
            {
                --idx_;
                return *this;
            }

            /** @brief Retreat by one segment.
             * @return Iterator value before the move.
             */
            ConstIterator operator--(int)
            {
                ConstIterator previous = *this;
                --idx_;
                return previous;
            }

            /** @brief Compare iterator positions.
             * @param other Another iterator over the same polynomial.
             * @return True for equal positions.
             */
            bool operator==(const ConstIterator &other) const
            {
                return idx_ == other.idx_ && ptr_ == other.ptr_;
            }

            /** @brief Compare iterator positions.
             * @param other Another iterator over the same polynomial.
             * @return True for different positions.
             */
            bool operator!=(const ConstIterator &other) const
            {
                return !(*this == other);
            }

            /** @brief Compute the signed distance between positions.
             * @param other Another iterator over the same polynomial.
             * @return Difference in segment indices.
             */
            difference_type operator-(const ConstIterator &other) const
            {
                return idx_ - other.idx_;
            }

            /** @brief Apply a forward displacement.
             * @param n Signed displacement measured in segments.
             * @return Shifted iterator.
             */
            ConstIterator operator+(difference_type n) const
            {
                return ConstIterator(ptr_, idx_ + n);
            }

            /** @brief Apply a backward displacement.
             * @param n Signed displacement measured in segments.
             * @return Shifted iterator.
             */
            ConstIterator operator-(difference_type n) const
            {
                return *this + (-n);
            }

            /** @brief Advance in place.
             * @param n Signed displacement measured in segments.
             * @return Reference to the updated iterator.
             */
            ConstIterator &operator+=(difference_type n)
            {
                idx_ += n;
                return *this;
            }

            /** @brief Retreat in place.
             * @param n Signed displacement measured in segments.
             * @return Reference to the updated iterator.
             */
            ConstIterator &operator-=(difference_type n)
            {
                return *this += -n;
            }

            /** @brief Access the selected segment.
             * @param n Signed displacement measured in segments.
             * @return Read-only segment view borrowing the unchanged polynomial.
             */
            reference operator[](difference_type n) const
            {
                return *(*this + n);
            }

            /** @brief Compare segment order.
             * @param other Another iterator over the same polynomial.
             * @return True when this position is earlier than the other.
             */
            bool operator<(const ConstIterator &other) const
            {
                return idx_ < other.idx_;
            }

            /** @brief Compare segment order.
             * @param other Another iterator over the same polynomial.
             * @return True when this position is later than the other.
             */
            bool operator>(const ConstIterator &other) const
            {
                return other < *this;
            }

            /** @brief Compare segment order.
             * @param other Another iterator over the same polynomial.
             * @return True when this position is no later than the other.
             */
            bool operator<=(const ConstIterator &other) const
            {
                return !(other < *this);
            }

            /** @brief Compare segment order.
             * @param other Another iterator over the same polynomial.
             * @return True when this position is no earlier than the other.
             */
            bool operator>=(const ConstIterator &other) const
            {
                return !(*this < other);
            }

            /** @brief Apply a forward displacement.
             * @param n Signed displacement measured in segments.
             * @param it Iterator over the unchanged source.
             * @return Shifted iterator.
             */
            friend ConstIterator operator+(difference_type n, ConstIterator it)
            {
                return it + n;
            }
        };

        /** @brief Construct an empty polynomial. */
        PPolyND() = default;

        /** @brief Copy N+1 knots and N*coefficient_count ascending-power coefficient rows.
         * @param breakpoints Strictly increasing physical times in seconds.
         * @param coefficients Piece-major ascending-power rows in the caller's coordinate frame.
         * @param coefficient_count Positive coefficient count within the declared capacity.
         * @pre Inputs satisfy update()'s finite-value, shape and capacity contract; not checked.
         * @return Independent owning polynomial; allocation failures propagate normally.
         */
        static PPolyND create(const std::vector<double> &breakpoints, const CoefficientMatrix &coefficients,
                              int coefficient_count)
        {
            PPolyND result;
            result.update(breakpoints, coefficients, coefficient_count);
            return result;
        }

        /** @brief Make an independent owning copy across coefficient capacities.
         * @param source Valid polynomial fitting this capacity, or an empty source.
         * @pre A valid source fits this polynomial's capacity. An invalid source copies as empty.
         * @return An owning copy, empty if the source is invalid.
         */
        template <int SourceCapacity>
        static PPolyND copyOf(const PPolyND<DIM, SourceCapacity> &source)
        {
            if (!source.isValid())
            {
                return {};
            }
            return create(source.breakpoints(), source.coefficients(), source.coefficientCount());
        }

        /** @brief Copy the polynomial into independent storage.
         * @param other Source polynomial, unchanged by the copy.
         */
        PPolyND(const PPolyND &other) = default;

        /** @brief Copy the polynomial into independent storage.
         * @param other Source polynomial, unchanged by the copy.
         * @return Reference to this object.
         */
        PPolyND &operator=(const PPolyND &other) = default;

        /** @brief Transfer the polynomial and clear the source.
         * @param[in,out] other Source object. Moving invalidates its views and resets its state.
         */
        PPolyND(PPolyND &&other)
        {
            *this = std::move(other);
        }

        /** @brief Transfer the polynomial and clear the source.
         * @param[in,out] other Source object. Moving invalidates its views and resets its state.
         * @return Reference to this object.
         */
        PPolyND &operator=(PPolyND &&other)
        {
            if (this != &other)
            {
                breakpoints_ = std::move(other.breakpoints_);
                coefficients_ = std::move(other.coefficients_);
                num_segments_ = other.num_segments_;
                num_coeffs_ = other.num_coeffs_;
                is_initialized_ = other.is_initialized_;
                other.clear();
            }
            return *this;
        }

        /** @brief Invalidate the polynomial and all its borrowed views. */
        void clear()
        {
            invalidate();
            coefficients_.resize(0, DIM);
        }

        /** @brief Locate the first piece.
         * @return Iterator borrowing this polynomial.
         */
        ConstIterator begin() const &
        {
            return ConstIterator(this, 0);
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        ConstIterator begin() const && = delete;

        /** @brief Locate the position following the last piece.
         * @return Past-the-end iterator borrowing this polynomial.
         */
        ConstIterator end() const &
        {
            return ConstIterator(this, num_segments_);
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        ConstIterator end() const && = delete;

        /** @brief Access the selected segment.
         * @param idx Valid segment index.
         * @return Read-only segment view borrowing the unchanged polynomial.
         */
        Segment operator[](int idx) const &
        {
            return Segment(this, idx);
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        Segment operator[](int) const && = delete;

        /** @brief Query the trajectory time axis in seconds, extrapolating outside its domain.
         * @param t Physical query time in seconds on the trajectory axis.
         * @param order Nonnegative physical derivative order.
         * @return Owned physical derivative; derivatives above degree are zero.
         * @pre The polynomial is initialized and query inputs satisfy the caller contract.
         */
        Vector evaluate(double t, DerivativeOrder order = Deriv::Pos) const
        {
            const int derivative_order = order.value();
            assert(is_initialized_);
            int segment = -1;
            return evaluateWithHint(t, derivative_order, segment);
        }

        /** @brief Evaluate derivatives 0..MAX_DERIVATIVE with one segment lookup and no shared writes.
         * @param t Time on this spline's axis; endpoints use the adjacent end piece, interior knots use the right piece.
         * @return Owned derivative array. Outside times extrapolate the end piece.
         * @pre The polynomial is initialized and query times are finite.
         * @note Const calls are reentrant; update requires exclusive ownership. No heap allocation occurs during evaluation.
         */
        template <int MAX_DERIVATIVE>
        Derivatives<MAX_DERIVATIVE> evaluateDerivatives(double t) const
        {
            static_assert(MAX_DERIVATIVE >= 0, "Derivative order must be nonnegative");
            assert(is_initialized_);
            const int segment = findSegment(t);
            auto values = evaluateSegmentDerivatives<MAX_DERIVATIVE>(segment, t - breakpoints_[segment]);
            return values;
        }

        /** @brief Overwrite an owning batch matrix, resizing only when its shape changes.
         * @param times Query times on the source axis in seconds, in any order.
         * @param[out] output Exclusive matrix resized to one row per query, disjoint from the source.
         * @param order Physical derivative order within the supported range.
         * @note Matching storage is reused; values and source preconditions match the Ref overload.
         */
        void evaluate(const std::vector<double> &times, PointMatrix &output,
                      DerivativeOrder order = Deriv::Pos) const
        {
            output.resize(static_cast<Eigen::Index>(times.size()), DIM);
            evaluate(times, Eigen::Ref<PointMatrix>(output), order);
        }

        /** @brief Evaluate one derivative into pre-sized rows without allocating.
         * @param times Query times on the trajectory axis.
         * @param[out] output View with times.size() rows and DIM columns; must not alias source storage.
         * @param order Nonnegative physical derivative order.
         * @pre The polynomial is initialized; inputs and pre-sized outputs satisfy the caller contract.
         * @note Query order is unrestricted; no order scan or input reordering occurs. Each
         *       block shares a piece only after every query passes its interval checks.
         *       The cursor is local to this call and never stored in the polynomial.
         *       Times must be finite; values follow the single-query evaluate() contract.
         */
        void evaluate(const std::vector<double> &times, Eigen::Ref<PointMatrix> output,
                      DerivativeOrder order = Deriv::Pos) const
        {
            const int derivative_order = order.value();
            assert(is_initialized_);
            assert(derivative_order >= 0);
            if (derivative_order >= num_coeffs_)
            {
                output.setZero();
                return;
            }
            std::array<Eigen::Ref<PointMatrix>, 1> view{output};
            sampleBatch(times, derivative_order, view, -1);
        }

        /** @brief Allocate and evaluate one physical derivative for a batch.
         * @param times Query times on the trajectory axis, in seconds, in any order.
         * @param order Nonnegative physical derivative order.
         * @return Owning matrix with one row per query time and DIM columns.
         * @note Delegates to evaluate(); no query state is retained in the polynomial.
         */
        PointMatrix evaluate(const std::vector<double> &times, DerivativeOrder order = Deriv::Pos) const
        {
            PointMatrix output;
            evaluate(times, output, order);
            return output;
        }

        /** @brief Write physical derivatives 0..MAX_DERIVATIVE for each time with one lookup.
         * @tparam MAX_DERIVATIVE Nonnegative highest requested physical derivative order.
         * @param times Query times on the trajectory axis, in seconds, in any order.
         * @param[out] output Owning matrices indexed by derivative order; resized to times.size()
         *        rows and DIM columns. Output must not alias source coefficient storage.
         * @pre The polynomial is initialized and query inputs satisfy the caller contract.
         * @note Matching storage is reused; no order scan or source mutation occurs. A call-local cursor checks
         *       the current and next piece before a regular lookup, for queries in any order.
         *       Requires an initialized source; above-degree derivatives return zero, and outside
         *       queries extrapolate. Independent calls with separate outputs are reentrant.
         */
        template <int MAX_DERIVATIVE>
        void evaluateDerivatives(const std::vector<double> &times,
                                 DerivativeBatch<MAX_DERIVATIVE> &output) const
        {
            static_assert(MAX_DERIVATIVE >= 0, "Derivative order must be nonnegative");
            assert(is_initialized_);
            for (auto &matrix : output)
            {
                matrix.resize(static_cast<Eigen::Index>(times.size()), DIM);
            }
            sampleBatch(times, 0, output, -1);
        }

        /** @brief Allocate a batch of physical derivatives 0..MAX_DERIVATIVE.
         * @tparam MAX_DERIVATIVE Nonnegative highest requested physical derivative order.
         * @param times Query times on the trajectory axis, in seconds, in any order.
         * @return Owning matrices indexed by derivative order, with one row per query time.
         * @note Delegates to evaluateDerivatives(); source data remains unmodified.
         */
        template <int MAX_DERIVATIVE>
        DerivativeBatch<MAX_DERIVATIVE> evaluateDerivatives(const std::vector<double> &times) const
        {
            static_assert(MAX_DERIVATIVE >= 0, "Derivative order must be nonnegative");
            DerivativeBatch<MAX_DERIVATIVE> output;
            evaluateDerivatives<MAX_DERIVATIVE>(times, output);
            return output;
        }

        /** @brief Approximate arc length over the full domain using left-endpoint velocities.
         * @param dt Positive sampling step in seconds.
         * @return Length in the caller's spatial units, or a state/time-sequence failure.
         * @note Const and reentrant; allocates sample times. Arithmetic range is a precondition.
         */
        StatusOr<double> length(double dt = 0.01) const
        {
            return length(startTime(), endTime(), dt);
        }

        /** @brief Integrate speed over a caller-selected interval using left-endpoint samples.
         * @param start_t Finite interval start on the trajectory axis, in seconds.
         * @param end_t Finite interval end at or after start_t, in seconds.
         * @param dt Positive sampling step in seconds.
         * @return Length in the caller's spatial units, or a state/time-sequence failure.
         * @note Const and reentrant; allocates sample times and reuses a local segment cursor.
         */
        StatusOr<double> length(double start_t, double end_t, double dt = 0.01) const
        {
            if (!is_initialized_)
            {
                return Status{ErrorCode::InvalidState, "Polynomial is not initialized"};
            }
            auto sequence = generateTimeSequence(start_t, end_t, dt);
            if (!sequence)
            {
                return sequence.status();
            }
            const auto &time_sequence = sequence.value();

            double total_length = 0.0;
            int segment = -1;
            for (size_t i = 0; i < time_sequence.size() - 1; ++i)
            {
                double t_current = time_sequence[i];
                double t_next = time_sequence[i + 1];
                double dt_actual = t_next - t_current;

                const auto velocity = evaluateWithHint(t_current, static_cast<int>(Deriv::Vel), segment);
                total_length += velocity.norm() * dt_actual;
            }

            return total_length;
        }

        /** @brief Copy caller-validated polynomial data, invalidating all borrowed views.
         * @param breakpoints Finite strictly increasing seconds on the trajectory time axis, at least two entries.
         * @param coefficients Finite piece-major ascending-power coefficients, (knots - 1) * count rows.
         * @param num_coefficients Positive count within static capacity; total rows fit int indices.
         * @pre Inputs satisfy the class contract; no input scan is performed. Requires exclusive access.
         * @note Allocation failures propagate normally.
         */
        void update(const std::vector<double> &breakpoints, const CoefficientMatrix &coefficients,
                    int num_coefficients)
        {
            is_initialized_ = false;
            breakpoints_ = breakpoints;
            coefficients_ = coefficients;
            num_coeffs_ = num_coefficients;
            num_segments_ = static_cast<int>(breakpoints.size()) - 1;
            is_initialized_ = true;
        }

        /** @brief Inspect publication state.
         * @return True when coefficients and breakpoints are ready for queries.
         */
        bool isValid() const
        {
            return is_initialized_;
        }

        /** @brief Inspect the spatial dimension.
         * @return Number of coordinates per coefficient.
         */
        int dimension() const
        {
            return DIM;
        }

        /** @brief Inspect actual storage per piece.
         * @return Number of ascending powers per segment, zero when empty.
         */
        int coefficientCount() const
        {
            return num_coeffs_;
        }

        /** @brief Inspect the polynomial degree.
         * @return Actual degree, zero for an empty object.
         */
        int degree() const
        {
            return num_coeffs_ > 0 ? num_coeffs_ - 1 : 0;
        }

        /** @brief Inspect the current topology.
         * @return Number of polynomial pieces, zero when empty.
         */
        int numSegments() const
        {
            return num_segments_;
        }

        /** @brief Inspect the first physical time.
         * @return Seconds on the trajectory axis.
         */
        double startTime() const
        {
            return breakpoints_.empty() ? 0.0 : breakpoints_.front();
        }

        /** @brief Inspect the last physical time.
         * @return Seconds on the trajectory axis.
         */
        double endTime() const
        {
            return breakpoints_.empty() ? 0.0 : breakpoints_.back();
        }

        /** @brief Measure elapsed physical time.
         * @return Difference between end and start in seconds.
         */
        double duration() const
        {
            return endTime() - startTime();
        }

        /** @brief Borrow the physical time axis.
         * @return Read-only knots in seconds until mutation or destruction.
         */
        const std::vector<double> &breakpoints() const &
        {
            return breakpoints_;
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        const std::vector<double> &breakpoints() const && = delete;

        /** @brief Borrow local physical-time coefficients in ascending powers.
         * @return Read-only rows valid until source mutation or destruction.
         */
        const CoefficientMatrix &coefficients() const &
        {
            if (is_initialized_)
            {
                return coefficients_;
            }

            // Failed candidates retain private storage, but must not publish stale coefficients.
            static const CoefficientMatrix empty;
            return empty;
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        const CoefficientMatrix &coefficients() const && = delete;

        /** @brief Generate increasing query times on the caller's time axis, including both endpoints.
         * @param start_t Finite interval start in seconds.
         * @param end_t Finite end, at or after start.
         * @param dt Positive finite step in seconds.
         * @pre The time range must be finite. A reversed range or invalid step returns InvalidInput.
         * @return Owned times (one for a zero-length interval), or ResourceLimit/NumericalFailure
         *         when the computed count or progression is not representable.
         */
        StatusOr<std::vector<double>> generateTimeSequence(double start_t, double end_t, double dt) const
        {
            if (!(dt > 0.0) || !std::isfinite(dt) || !(start_t <= end_t))
            {
                return Status{ErrorCode::InvalidInput, "Invalid time range or sampling step"};
            }
            const double steps = std::floor((end_t - start_t) / dt);
            if (!std::isfinite(steps) || steps > static_cast<double>(std::numeric_limits<int>::max() - 2) ||
                (start_t < end_t && start_t + dt <= start_t))
            {
                return Status{ErrorCode::ResourceLimit, "Time sequence cannot be represented"};
            }
            std::vector<double> result;
            result.reserve(static_cast<std::size_t>(steps) + 2);
            result.push_back(start_t);
            for (int i = 1; i <= static_cast<int>(steps); ++i)
            {
                const double t = start_t + i * dt;
                if (t >= end_t)
                {
                    break;
                }
                if (t <= result.back())
                {
                    return Status{ErrorCode::NumericalFailure, "Time sequence cannot advance", i};
                }
                result.push_back(t);
            }
            if (end_t != start_t)
            {
                result.push_back(end_t);
            }
            return result;
        }

        /** @brief Sample the entire time axis, including both endpoints.
         * @param dt Positive finite sampling step in seconds.
         * @return Owned time sequence or a state, input or numerical range error.
         */
        StatusOr<std::vector<double>> generateTimeSequence(double dt) const
        {
            if (!is_initialized_)
            {
                return Status{ErrorCode::InvalidState, "Polynomial is not initialized"};
            }
            return generateTimeSequence(startTime(), endTime(), dt);
        }

        /** @brief Differentiate the local-power coefficients into an owning polynomial.
         * @param order Nonnegative physical derivative order.
         * @return Owned polynomial or a state/order error. Above-degree derivatives are zero.
         * @pre The coefficient arithmetic is representable. Const calls are reentrant.
         */
        StatusOr<PPolyND> derivative(DerivativeOrder order = Deriv::Vel) const
        {
            const int derivative_order = order.value();
            if (derivative_order < 0)
            {
                return Status{ErrorCode::InvalidInput, "Negative derivative order"};
            }
            if (num_segments_ == 0 || derivative_order >= num_coeffs_)
            {
                if (num_segments_ == 0)
                {
                    return Status{ErrorCode::InvalidState, "Polynomial is not initialized"};
                }
                CoefficientMatrix zero_coeffs = CoefficientMatrix::Zero(num_segments_, DIM);
                return fromStorage(breakpoints_, std::move(zero_coeffs), 1);
            }

            int new_order = num_coeffs_ - derivative_order;
            CoefficientMatrix new_coeffs(num_segments_ * new_order, DIM);

            for (int seg = 0; seg < num_segments_; ++seg)
            {
                for (int k = 0; k < new_order; ++k)
                {
                    int orig_k = k + derivative_order;
                    double coeff_factor = derivativeFactor(orig_k, derivative_order);
                    RowVector orig_coeff = coefficients_.row(seg * num_coeffs_ + orig_k);
                    new_coeffs.row(seg * new_order + k) = coeff_factor * orig_coeff;
                }
            }

            return fromStorage(breakpoints_, std::move(new_coeffs), new_order);
        }

        /** @brief Extract an interval on the original time axis using exact coefficient translation.
         * @param start Start on the original time axis, within the source domain.
         * @param end End on the original axis, strictly after start and within the source domain.
         * @return Owned polynomial on [start, end], or failure for invalid state or an out-of-domain interval.
         * @note Preserves piece boundaries and coefficients outside the first clipped piece; const and reentrant.
         */
        StatusOr<PPolyND> extractInterval(double start, double end) const
        {
            if (!is_initialized_)
            {
                return Status{ErrorCode::InvalidState, "Polynomial is not initialized"};
            }
            if (!(start >= startTime() && start < end && end <= endTime()))
            {
                return Status{ErrorCode::OutOfRange, "Invalid extraction interval"};
            }
            const int first = findSegment(start);
            const int last = static_cast<int>(
                std::lower_bound(breakpoints_.begin() + 1, breakpoints_.end(), end) - breakpoints_.begin());
            CoefficientMatrix coefficients =
                coefficients_.middleRows(first * num_coeffs_, (last - first) * num_coeffs_);
            const double delta = start - breakpoints_[first];
            if (delta != 0.0)
            {
                // Translate p(t + delta) in place. Ascending rows read the next coefficient before it changes.
                for (int first_power = num_coeffs_ - 2; first_power >= 0; --first_power)
                {
                    for (int power = first_power; power < num_coeffs_ - 1; ++power)
                    {
                        coefficients.row(power) += delta * coefficients.row(power + 1);
                    }
                }
            }
            std::vector<double> times(breakpoints_.begin() + first, breakpoints_.begin() + last + 1);
            times.front() = start;
            times.back() = end;

            return fromStorage(std::move(times), std::move(coefficients), num_coeffs_);
        }

        /** @brief Copy a polynomial onto a new time origin, preserving local coefficients.
         * @param new_start Finite start on the caller's trajectory time axis.
         * @return Owned shifted polynomial, or a state/unrepresentable-knot failure.
         */
        StatusOr<PPolyND> rebased(double new_start) const
        {
            if (!is_initialized_)
            {
                return Status{ErrorCode::InvalidState, "Polynomial is not initialized"};
            }
            std::vector<double> times{new_start};
            times.reserve(breakpoints_.size());
            for (int i = 1; i <= num_segments_; ++i)
            {
                const double next = new_start + (breakpoints_[i] - startTime());
                if (!std::isfinite(next) || next <= times.back())
                {
                    return Status{ErrorCode::NumericalFailure, "Unrepresentable rebased time knot", i};
                }
                times.push_back(next);
            }
            return fromStorage(std::move(times), CoefficientMatrix(coefficients_), num_coeffs_);
        }

        /** @brief Append a polynomial after this value, shifting its time origin to the seam.
         * @param suffix Valid same-order polynomial with any start time.
         * @return Owned concatenated spline, or failure for invalid inputs, mismatched orders or unrepresentable knots.
         * @note Callers own seam acceptance policy; inputs are read-only, no fitting or resampling occurs.
         */
        StatusOr<PPolyND> appendRebased(const PPolyND &suffix) const
        {
            if (!is_initialized_)
            {
                return Status{ErrorCode::InvalidState, "Polynomial is not initialized"};
            }
            if (!suffix.isValid())
            {
                return Status{ErrorCode::InvalidState, "Suffix is not initialized"};
            }
            if (num_coeffs_ != suffix.num_coeffs_)
            {
                return Status{ErrorCode::DimensionMismatch, "Coefficient counts must match"};
            }
            if (coefficients_.rows() > std::numeric_limits<int>::max() - suffix.coefficients_.rows())
            {
                return Status{ErrorCode::ResourceLimit, "Too many concatenated coefficients"};
            }

            std::vector<double> times;
            times.reserve(breakpoints_.size() + suffix.num_segments_);
            times.insert(times.end(), breakpoints_.begin(), breakpoints_.end());
            for (auto it = suffix.breakpoints_.begin() + 1; it != suffix.breakpoints_.end(); ++it)
            {
                const double next = endTime() + (*it - suffix.startTime());
                if (!std::isfinite(next) || next <= times.back())
                {
                    return Status{ErrorCode::NumericalFailure, "Unrepresentable appended time knot"};
                }
                times.push_back(next);
            }
            CoefficientMatrix coefficients(coefficients_.rows() + suffix.coefficients_.rows(), DIM);
            coefficients.topRows(coefficients_.rows()) = coefficients_;
            coefficients.bottomRows(suffix.coefficients_.rows()) = suffix.coefficients_;
            return fromStorage(std::move(times), std::move(coefficients), num_coeffs_);
        }

        /** @brief Construct an owning zero polynomial; coefficient count must fit the capacity.
         * @param breakpoints Caller-validated physical knots in seconds.
         * @param num_coefficients Positive number of ascending-power coefficients per piece.
         * @return Independent owning polynomial; allocation failures propagate normally.
         */
        static PPolyND zero(const std::vector<double> &breakpoints, int num_coefficients = 1)
        {
            int num_segments = static_cast<int>(breakpoints.size()) - 1;
            CoefficientMatrix zero_coeffs = CoefficientMatrix::Zero(num_segments * num_coefficients, DIM);
            return fromStorage(breakpoints, std::move(zero_coeffs), num_coefficients);
        }

        /** @brief Create an owning constant polynomial from caller-validated knots and value.
         * @param breakpoints Strictly increasing physical knots in seconds.
         * @param constant_value Finite value in the caller's coordinate frame.
         * @return Independent owning polynomial; allocation failures propagate normally.
         */
        static PPolyND constant(const std::vector<double> &breakpoints, const Vector &constant_value)
        {
            int num_segments = static_cast<int>(breakpoints.size()) - 1;
            CoefficientMatrix coeffs = CoefficientMatrix::Zero(num_segments, DIM);
            for (int i = 0; i < num_segments; ++i)
            {
                coeffs.row(i) = constant_value.transpose();
            }
            return fromStorage(breakpoints, std::move(coeffs), 1);
        }

    private:
        template <int, int>
        friend class SplineND;
        template <int, int>
        friend class detail::SplineKernel;
        template <int, int>
        friend struct detail::KnotEquations;

        /** @brief Adopt the computed coefficient matrix without another full copy.
         * @param times Strictly increasing physical breakpoints in seconds, passed by value.
         * @param coefficients Piece-major ascending-power rows matching the supplied breakpoints.
         * @param count Number of coefficients per piece.
         * @return Independent polynomial owning both buffers.
         */
        static PPolyND fromStorage(std::vector<double> times, CoefficientMatrix &&coefficients, int count)
        {
            PPolyND result;
            result.breakpoints_ = std::move(times);
            result.coefficients_ = std::move(coefficients);
            result.num_segments_ = static_cast<int>(result.breakpoints_.size() - 1);
            result.num_coeffs_ = count;
            result.is_initialized_ = true;
            return result;
        }

        /** @brief Withdraw the polynomial but retain workspace capacity for a later retry. */
        void invalidate()
        {
            is_initialized_ = false;
            num_segments_ = 0;
            num_coeffs_ = 0;
            breakpoints_.clear();
        }

        /** @brief Evaluate a continuous derivative at the right boundary of a spline piece.
         * @tparam Order Physical derivative order guaranteed continuous by the calling spline.
         * @param segment Valid zero-based segment index.
         * @param duration_s Positive duration used in the solve, in seconds.
         * @return One derivative per coordinate in physical units.
         * @pre The spline fills the fixed coefficient capacity. Arbitrary piecewise polynomials
         *      need not have continuous derivatives and must use the ordinary evaluation path.
         */
        template <int Order>
        RowVector rightKnotDerivative(int segment, double duration_s) const
        {
            static_assert(Order >= 0 && Order < kCapacity, "Derivative must fit the spline degree");
            if (segment + 1 < num_segments_)
            {
                // The next piece is centered on this knot, so all positive time powers vanish.
                const int next = (segment + 1) * kCapacity;
                return derivativeFactor(Order, Order) * coefficients_.row(next + Order);
            }
            return evaluateSegmentHorner<kCapacity>(segment, duration_s, Order).transpose();
        }

        /** @brief Prepare owning polynomial storage for exclusive coefficient writes.
         * @param durations Positive physical piece durations in seconds.
         * @param start Finite start time on the caller's time axis, in seconds.
         * @param count Positive coefficient count per piece, within the static capacity.
         * @return Success with writable storage, or failure with an invalid polynomial.
         * @note Requires validated input shape, start time and coefficient capacity. Reuses
         *       same-size storage and stays invalid until publishCoefficients(); the spline
         *       must finish writing every coefficient before publishing.
         */
        Status prepareCoefficients(const std::vector<double> &durations, double start, int count)
        {
            // Invalidate before writing; the caller has already validated the input shape.
            is_initialized_ = false;

            // Build a strictly increasing physical time axis before exposing coefficient storage.
            breakpoints_.resize(durations.size() + 1);
            breakpoints_[0] = start;
            for (std::size_t i = 0; i < durations.size(); ++i)
            {
                const double next = breakpoints_[i] + durations[i];
                if (!std::isfinite(next) || next <= breakpoints_[i])
                {
                    invalidate();
                    return {ErrorCode::NumericalFailure, "Unrepresentable time knot", static_cast<int>(i)};
                }
                breakpoints_[i + 1] = next;
            }
            num_segments_ = static_cast<int>(durations.size());
            num_coeffs_ = count;
            coefficients_.resize(num_segments_ * count, DIM);
            return Status::success();
        }

        /** @brief Publish the coefficients after a successful spline solve.
         * @pre Exclusive access after prepareCoefficients() and a complete coefficient write.
         *      The caller guarantees a representable numerical range.
         * @note Knots and coefficients remain in owning storage without a copy or output scan.
         */
        void publishCoefficients()
        {
            is_initialized_ = true;
        }

        /** @brief Locate a piece with right-sided interior knots and endpoint extrapolation.
         * @param t Finite time on the polynomial's axis, in seconds.
         * @return Piece index; no shared state is changed.
         * @pre The polynomial is initialized; public query entries check this once.
         */
        inline int findSegment(double t) const
        {
            if (t <= breakpoints_.front())
            {
                return 0;
            }
            if (t >= breakpoints_.back())
            {
                return num_segments_ - 1;
            }
            constexpr int kLinearSearchThreshold = 32;
            if (num_segments_ < kLinearSearchThreshold)
            {
                for (int i = 0; i < num_segments_; ++i)
                {
                    if (t < breakpoints_[i + 1])
                    {
                        return i;
                    }
                }
                return num_segments_ - 1;
            }

            const Eigen::Map<const TimeBlock<1>> query(&t);
            return findSegments(query).front();
        }

        /** @brief Reuse the current or next piece before searching for a distant query.
         * @param t Finite time on this valid polynomial's axis, in seconds.
         * @param hint Previous valid piece index, or -1 for the first query.
         * @return Piece index with the same knot/extrapolation contract as findSegment(t).
         * @note The hint belongs to the caller; the polynomial remains immutable.
         */
        inline int findSegment(double t, int hint) const
        {
            if (hint >= 0 && t >= breakpoints_[hint])
            {
                if (hint + 1 == num_segments_ || t < breakpoints_[hint + 1])
                {
                    return hint;
                }
                if (hint + 2 == num_segments_ || t < breakpoints_[hint + 2])
                {
                    return hint + 1;
                }
            }
            return findSegment(t);
        }
    };

    /** @brief Owning physical input shared by spline construction and optimizer preparation. */
    template <int DIM>
    struct SplineInput
    {
        using WaypointMatrix = typename PPolyND<DIM>::PointMatrix;
        std::vector<double> durations;
        WaypointMatrix waypoints;
        BoundaryConditions<DIM> boundary;
        double start_time = 0.0;
    };

    namespace detail
    {
        /** @brief Accumulate a row or column partial in the matching waypoint row.
         * @param[in,out] waypoints Exclusive waypoint gradient matrix, including endpoints.
         * @param knot Target row in the waypoint matrix.
         * @param partial Position partial in physical coordinates, as a row or column.
         */
        template <class Matrix, class Derived>
        inline void addWaypointGradient(Matrix &waypoints, int knot, const Eigen::MatrixBase<Derived> &partial)
        {
            static_assert(Derived::IsVectorAtCompileTime, "Waypoint partial must be a row or column vector");
            static_assert(Derived::SizeAtCompileTime == static_cast<int>(Matrix::ColsAtCompileTime) ||
                              Derived::SizeAtCompileTime == Eigen::Dynamic,
                          "Waypoint partial must match the spatial dimension");
            if constexpr (Derived::RowsAtCompileTime == 1)
            {
                waypoints.row(knot) += partial;
            }
            else
            {
                waypoints.row(knot) += partial.transpose();
            }
        }
    } // namespace detail

    /** @brief Total derivatives with respect to interpolation data, in physical coordinates. */
    template <int DIM>
    struct SplineGradients
    {
        using WaypointMatrix = typename PPolyND<DIM>::PointMatrix;
        WaypointMatrix waypoints;
        Eigen::VectorXd durations;
        BoundaryConditions<DIM> boundary;

        /** @brief Query the segment count represented by these gradients.
         * @return Number of duration entries; zero for a default-constructed output.
         */
        int size() const noexcept
        {
            return static_cast<int>(durations.size());
        }

        /** @brief Clear all gradients while retaining their current sizes.
         * @note Requires exclusive access; storage is reused, including fixed-size boundary fields.
         */
        void setZero()
        {
            waypoints.setZero();
            durations.setZero();
            boundary = {};
        }

        /** @brief Prepare zero gradients for additive accumulation over a segment count.
         * @param segments Nonnegative segment count; zero prepares an empty output.
         * @note Requires exclusive access. Matching sizes reuse existing storage.
         */
        void setZero(int segments)
        {
            waypoints.resize(segments > 0 ? segments + 1 : 0, DIM);
            durations.resize(segments);
            setZero();
        }

        /** @brief Accumulate a position partial at an endpoint or interior waypoint.
         * @param knot Waypoint index in [0, N], with N given by the prepared durations size.
         * @param partial Physical position partials in the caller's coordinates; borrowed for this call.
         * @note Requires a prepared N-segment topology and exclusive access to this output.
         *       Row and column expressions update the same waypoint row without allocation.
         */
        template <class Derived>
        void addWaypoint(int knot, const Eigen::MatrixBase<Derived> &partial)
        {
            detail::addWaypointGradient(waypoints, knot, partial);
        }
    };

    namespace detail
    {
        /** @brief Convert caller-validated trajectory breakpoints to physical durations.
         * @param knots At least two finite, strictly increasing times in seconds.
         * @param[out] durations Consecutive time differences; storage is reused.
         * @param[out] start First knot on the original time axis.
         */
        inline void durationsFromKnots(const std::vector<double> &knots, std::vector<double> &durations,
                                       double &start)
        {
            start = knots.front();
            durations.resize(knots.size() - 1);
            for (std::size_t i = 0; i < durations.size(); ++i)
            {
                durations[i] = knots[i + 1] - knots[i];
            }
        }

        /** @brief Store one gradient expression using the caller's overwrite or additive contract.
         * @tparam Add True to accumulate, false to overwrite; resolved at compile time.
         * @param[in,out] destination Scalar or Eigen output with the required shape.
         * @param value Evaluated in the caller's physical gradient units.
         * @note Requires non-aliasing inputs and exclusive output access; never resizes storage.
         */
        template <bool Add, class Destination, class Value>
        inline void storeGradient(Destination &&destination, const Value &value)
        {
            if constexpr (Add)
            {
                destination += value;
            }
            else
            {
                destination = value;
            }
        }

        /** @brief Initialize physical gradients with independent duration partials.
         * @param duration_partials Direct physical-duration partials; borrowed for this call.
         *        May refer to gradient.durations itself.
         * @param[out] gradient Receives duration partials and zero position/boundary gradients.
         * @note Sizes output storage to the duration partials and requires exclusive output access.
         *       Matching sizes reuse storage; durations are overwritten without first zeroing them.
         */
        template <int DIM>
        inline void initializeGradients(const Eigen::VectorXd &duration_partials,
                                        SplineGradients<DIM> &gradient)
        {
            gradient.waypoints.setZero(duration_partials.size() > 0 ? duration_partials.size() + 1 : 0, DIM);
            gradient.durations = duration_partials;
            gradient.boundary = {};
        }

    } // namespace detail

    // Compact knot factors shared by quintic and septic splines.

    namespace detail
    {
        /** @brief One 2-by-2 diagonal factor and its coupling to the preceding knot.
         * @note A = L D L^T. Only the strict lower triangle, reciprocal pivots and coupling
         *       are stored (7 doubles). The unaligned matrix avoids padding between records.
         */
        struct BlockLDLT2
        {
            using Block = Eigen::Matrix<double, 2, 2, Eigen::RowMajor | Eigen::DontAlign>;
            double l10 = 0.0;
            double inverse_d0 = 0.0;
            double inverse_d1 = 0.0;
            Block coupling = Block::Zero();

            /** @brief Eliminate the preceding knot and factor the symmetric Schur block.
             * @param diagonal Symmetric physical diagonal block; only its lower triangle is read.
             * @param previous Coupling to the preceding knot in physical derivative coordinates.
             * @param prior Borrowed preceding factor, or nullptr at the first interior knot;
             *        it must remain valid for this call and is never retained.
             * @return True for finite positive pivots; false on numerical breakdown, without regularization.
             */
            bool factorize(const Block &diagonal, const Block &previous, const BlockLDLT2 *prior)
            {
                double s00 = diagonal(0, 0);
                double s10 = diagonal(1, 0);
                double s11 = diagonal(1, 1);

                // Transform the off-diagonal block through the preceding unit-lower factor.
                if (prior != nullptr)
                {
                    const double t00 = previous(0, 0);
                    const double t01 = previous(0, 1) - t00 * prior->l10;
                    coupling(0, 0) = t00 * prior->inverse_d0;
                    coupling(0, 1) = t01 * prior->inverse_d1;
                    const double t10 = previous(1, 0);
                    const double t11 = previous(1, 1) - t10 * prior->l10;
                    coupling(1, 0) = t10 * prior->inverse_d0;
                    coupling(1, 1) = t11 * prior->inverse_d1;

                    // Form only the lower triangle of the Schur complement.
                    s00 -= coupling(0, 0) * t00 + coupling(0, 1) * t01;
                    s10 -= coupling(1, 0) * t00 + coupling(1, 1) * t01;
                    s11 -= coupling(1, 0) * t10 + coupling(1, 1) * t11;
                }

                // Factor the small Schur block without an explicit matrix inverse.
                const double d0 = s00;
                if (!(d0 > 0.0) || !std::isfinite(d0))
                {
                    return false;
                }
                inverse_d0 = 1.0 / d0;
                l10 = s10 * inverse_d0;
                const double d1 = s11 - l10 * s10;
                if (!(d1 > 0.0) || !std::isfinite(d1))
                {
                    return false;
                }
                inverse_d1 = 1.0 / d1;
                return true;
            }

            /** @brief Apply one forward substitution block in place.
             * @param[in,out] values Knot-major right-hand sides; preceding rows already hold L^-1 b.
             * @param row First row of this interior knot; the first interior row is 2.
             * @note The matrix is exclusively borrowed for this call. Endpoint rows are untouched.
             */
            template <typename Matrix>
            void forward(Matrix &values, int row) const
            {
                for (int coordinate = 0; coordinate < values.cols(); ++coordinate)
                {
                    double y0 = values(row + 0, coordinate);
                    double y1 = values(row + 1, coordinate);
                    if (row > 2)
                    {
                        y0 -= coupling(0, 0) * values(row - 2, coordinate) +
                              coupling(0, 1) * values(row - 1, coordinate);
                        y1 -= coupling(1, 0) * values(row - 2, coordinate) +
                              coupling(1, 1) * values(row - 1, coordinate);
                    }
                    y1 -= l10 * y0;
                    values(row + 0, coordinate) = y0;
                    values(row + 1, coordinate) = y1;
                }
            }

            /** @brief Apply one backward substitution block in place.
             * @param[in,out] values Forward-substituted rows; following rows already hold the solution.
             * @param row First row of this interior knot.
             * @param next Borrowed following factor, or nullptr at the last interior knot;
             *        valid for this call only, never retained. Endpoint rows are untouched.
             */
            template <typename Matrix>
            void backward(Matrix &values, int row, const BlockLDLT2 *next) const
            {
                for (int coordinate = 0; coordinate < values.cols(); ++coordinate)
                {
                    double x0 = inverse_d0 * values(row + 0, coordinate);
                    double x1 = inverse_d1 * values(row + 1, coordinate);
                    if (next != nullptr)
                    {
                        x0 -= next->coupling(0, 0) * values(row + 2, coordinate) +
                              next->coupling(1, 0) * values(row + 3, coordinate);
                        x1 -= next->coupling(0, 1) * values(row + 2, coordinate) +
                              next->coupling(1, 1) * values(row + 3, coordinate);
                    }
                    x0 -= l10 * x1;
                    values(row + 0, coordinate) = x0;
                    values(row + 1, coordinate) = x1;
                }
            }
        };

        /** @brief One 3-by-3 diagonal factor and its coupling to the preceding knot.
         * @note A = L D L^T. Only the strict lower triangle, reciprocal pivots and coupling
         *       are stored (15 doubles). The unaligned matrix avoids padding between records.
         */
        struct BlockLDLT3
        {
            using Block = Eigen::Matrix<double, 3, 3, Eigen::RowMajor | Eigen::DontAlign>;
            double l10 = 0.0;
            double l20 = 0.0;
            double l21 = 0.0;
            double inverse_d0 = 0.0;
            double inverse_d1 = 0.0;
            double inverse_d2 = 0.0;
            Block coupling = Block::Zero();

            /** @brief Eliminate the preceding knot and factor the symmetric Schur block.
             * @param diagonal Symmetric physical diagonal block; only its lower triangle is read.
             * @param previous Coupling to the preceding knot in physical derivative coordinates.
             * @param prior Borrowed preceding factor, or nullptr at the first interior knot;
             *        it must remain valid for this call and is never retained.
             * @return True for finite positive pivots; false on numerical breakdown, without regularization.
             */
            bool factorize(const Block &diagonal, const Block &previous, const BlockLDLT3 *prior)
            {
                double s00 = diagonal(0, 0);
                double s10 = diagonal(1, 0);
                double s11 = diagonal(1, 1);
                double s20 = diagonal(2, 0);
                double s21 = diagonal(2, 1);
                double s22 = diagonal(2, 2);

                // Transform the off-diagonal block through the preceding unit-lower factor.
                if (prior != nullptr)
                {
                    const double t00 = previous(0, 0);
                    const double t01 = previous(0, 1) - t00 * prior->l10;
                    const double t02 = previous(0, 2) - t00 * prior->l20 - t01 * prior->l21;
                    coupling(0, 0) = t00 * prior->inverse_d0;
                    coupling(0, 1) = t01 * prior->inverse_d1;
                    coupling(0, 2) = t02 * prior->inverse_d2;
                    const double t10 = previous(1, 0);
                    const double t11 = previous(1, 1) - t10 * prior->l10;
                    const double t12 = previous(1, 2) - t10 * prior->l20 - t11 * prior->l21;
                    coupling(1, 0) = t10 * prior->inverse_d0;
                    coupling(1, 1) = t11 * prior->inverse_d1;
                    coupling(1, 2) = t12 * prior->inverse_d2;
                    const double t20 = previous(2, 0);
                    const double t21 = previous(2, 1) - t20 * prior->l10;
                    const double t22 = previous(2, 2) - t20 * prior->l20 - t21 * prior->l21;
                    coupling(2, 0) = t20 * prior->inverse_d0;
                    coupling(2, 1) = t21 * prior->inverse_d1;
                    coupling(2, 2) = t22 * prior->inverse_d2;

                    // Form only the lower triangle of the Schur complement.
                    s00 -= coupling(0, 0) * t00 + coupling(0, 1) * t01 + coupling(0, 2) * t02;
                    s10 -= coupling(1, 0) * t00 + coupling(1, 1) * t01 + coupling(1, 2) * t02;
                    s11 -= coupling(1, 0) * t10 + coupling(1, 1) * t11 + coupling(1, 2) * t12;
                    s20 -= coupling(2, 0) * t00 + coupling(2, 1) * t01 + coupling(2, 2) * t02;
                    s21 -= coupling(2, 0) * t10 + coupling(2, 1) * t11 + coupling(2, 2) * t12;
                    s22 -= coupling(2, 0) * t20 + coupling(2, 1) * t21 + coupling(2, 2) * t22;
                }

                // Factor the small Schur block without an explicit matrix inverse.
                const double d0 = s00;
                if (!(d0 > 0.0) || !std::isfinite(d0))
                {
                    return false;
                }
                inverse_d0 = 1.0 / d0;
                l10 = s10 * inverse_d0;
                l20 = s20 * inverse_d0;
                const double d1 = s11 - l10 * s10;
                if (!(d1 > 0.0) || !std::isfinite(d1))
                {
                    return false;
                }
                inverse_d1 = 1.0 / d1;
                // Reuse the eliminated off-diagonal entry in both remaining factors.
                const double reduced_s21 = s21 - l20 * s10;
                l21 = reduced_s21 * inverse_d1;
                const double d2 = s22 - l20 * s20 - l21 * reduced_s21;
                if (!(d2 > 0.0) || !std::isfinite(d2))
                {
                    return false;
                }
                inverse_d2 = 1.0 / d2;
                return true;
            }

            /** @brief Apply one forward substitution block in place.
             * @param[in,out] values Knot-major right-hand sides; preceding rows already hold L^-1 b.
             * @param row First row of this interior knot; the first interior row is 3.
             * @note The matrix is exclusively borrowed for this call. Endpoint rows are untouched.
             */
            template <typename Matrix>
            void forward(Matrix &values, int row) const
            {
                for (int coordinate = 0; coordinate < values.cols(); ++coordinate)
                {
                    double y0 = values(row + 0, coordinate);
                    double y1 = values(row + 1, coordinate);
                    double y2 = values(row + 2, coordinate);
                    if (row > 3)
                    {
                        y0 -= coupling(0, 0) * values(row - 3, coordinate) +
                              coupling(0, 1) * values(row - 2, coordinate) +
                              coupling(0, 2) * values(row - 1, coordinate);
                        y1 -= coupling(1, 0) * values(row - 3, coordinate) +
                              coupling(1, 1) * values(row - 2, coordinate) +
                              coupling(1, 2) * values(row - 1, coordinate);
                        y2 -= coupling(2, 0) * values(row - 3, coordinate) +
                              coupling(2, 1) * values(row - 2, coordinate) +
                              coupling(2, 2) * values(row - 1, coordinate);
                    }
                    // These two updates are independent and can issue together.
                    y1 -= l10 * y0;
                    y2 -= l20 * y0;
                    y2 -= l21 * y1;
                    values(row + 0, coordinate) = y0;
                    values(row + 1, coordinate) = y1;
                    values(row + 2, coordinate) = y2;
                }
            }

            /** @brief Apply one backward substitution block in place.
             * @param[in,out] values Forward-substituted rows; following rows already hold the solution.
             * @param row First row of this interior knot.
             * @param next Borrowed following factor, or nullptr at the last interior knot;
             *        valid for this call only, never retained. Endpoint rows are untouched.
             */
            template <typename Matrix>
            void backward(Matrix &values, int row, const BlockLDLT3 *next) const
            {
                for (int coordinate = 0; coordinate < values.cols(); ++coordinate)
                {
                    double x0 = inverse_d0 * values(row + 0, coordinate);
                    double x1 = inverse_d1 * values(row + 1, coordinate);
                    double x2 = inverse_d2 * values(row + 2, coordinate);
                    if (next != nullptr)
                    {
                        x0 -= next->coupling(0, 0) * values(row + 3, coordinate) +
                              next->coupling(1, 0) * values(row + 4, coordinate) +
                              next->coupling(2, 0) * values(row + 5, coordinate);
                        x1 -= next->coupling(0, 1) * values(row + 3, coordinate) +
                              next->coupling(1, 1) * values(row + 4, coordinate) +
                              next->coupling(2, 1) * values(row + 5, coordinate);
                        x2 -= next->coupling(0, 2) * values(row + 3, coordinate) +
                              next->coupling(1, 2) * values(row + 4, coordinate) +
                              next->coupling(2, 2) * values(row + 5, coordinate);
                    }
                    x1 -= l21 * x2;
                    x0 -= l20 * x2;
                    x0 -= l10 * x1;
                    values(row + 0, coordinate) = x0;
                    values(row + 1, coordinate) = x1;
                    values(row + 2, coordinate) = x2;
                }
            }
        };

        static_assert(sizeof(BlockLDLT2) == 7 * sizeof(double),
                      "The quintic factor must not contain alignment padding");
        static_assert(sizeof(BlockLDLT3) == 15 * sizeof(double),
                      "The septic factor must not contain alignment padding");

        /** @brief Complete a block solve using cached factors, leaving clamped endpoints untouched.
         * @tparam DerivativesPerKnot Compile-time block size of the supplied factors.
         * @param factors The N-1 interior-knot factors from construction; borrowed for this call.
         * @param segments Positive segment count N associated with factors and values.
         * @param[in,out] values Forward-substituted physical derivative rows; receives the solution.
         * @note Requires matching factor and workspace topology and exclusive access to values.
         *       Descending knot order makes each following solution available without another buffer.
         */
        template <int DerivativesPerKnot, typename Factor, typename Matrix>
        inline void backSubstitute(const std::vector<Factor> &factors, int segments, Matrix &values)
        {
            for (int knot = segments - 1; knot > 0; --knot)
            {
                const Factor *next = knot + 1 < segments ? &factors[knot] : nullptr;
                factors[knot - 1].backward(values, knot * DerivativesPerKnot, next);
            }
        }

        /** @brief Equilibrate a fixed-size knot block and store its LDLT factor in physical coordinates.
         * @tparam Factor Two- or three-derivative block factor.
         * @param[in,out] diagonal Physical diagonal block. Only the lower triangle is used.
         * @param[in,out] previous Coupling to the preceding physical knot.
         * @param prior Already factored preceding knot, or nullptr for the first interior knot.
         * @param[out] factor Current physical factor, valid only on success.
         * @return False if the scaled Schur complement has an invalid pivot.
         * @note With S = diag(H_ii)^(-1/2), the local Schur complement becomes S H_schur S.
         *       Undo this congruence on the factors once so every RHS uses the ordinary substitutions.
         */
        template <typename Factor>
        bool factorizeEquilibrated(typename Factor::Block &diagonal, typename Factor::Block &previous,
                                   const Factor *prior, Factor &factor)
        {
            constexpr int kSize = Factor::Block::RowsAtCompileTime;
            std::array<double, kSize> roots;
            std::array<double, kSize> scale;
            for (int row = 0; row < kSize; ++row)
            {
                roots[row] = std::sqrt(diagonal(row, row));
                scale[row] = 1.0 / roots[row];
                for (int column = 0; column <= row; ++column)
                {
                    diagonal(row, column) *= scale[row] * scale[column];
                }
                // The preceding factor has already been returned to physical units.
                previous.row(row) *= scale[row];
            }
            if (!factor.factorize(diagonal, previous, prior))
            {
                return false;
            }

            // L = S^-1 L_scaled S and D^-1 = S D_scaled^-1 S.
            for (int row = 0; row < kSize; ++row)
            {
                factor.coupling.row(row) *= roots[row];
            }
            factor.l10 *= roots[1] * scale[0];
            factor.inverse_d0 *= scale[0] * scale[0];
            factor.inverse_d1 *= scale[1] * scale[1];
            if constexpr (kSize == 3)
            {
                factor.l20 *= roots[2] * scale[0];
                factor.l21 *= roots[2] * scale[1];
                factor.inverse_d2 *= scale[2] * scale[2];
            }
            return true;
        }

        /** @brief Solve an interior-knot system using the cached primal factors.
         * @tparam DerivativesPerKnot Compile-time block size of the supplied factors.
         * @param factors The N-1 interior-knot factors from construction; borrowed for this call.
         * @param segments Positive segment count N associated with factors and values.
         * @param[in,out] values Knot-major RHS with prepared endpoint rows; receives the interior solution.
         * @note Requires matching factor and workspace topology and exclusive access to values.
         *       Endpoint rows remain unchanged. Adjoint callers set them to zero before solving.
         *       Keep the same compiled sweep for the adjoint and its residual corrections.
         *       Inlining at each call site can change FMA contraction on very short segments.
         */
        template <int DerivativesPerKnot, typename Factor, typename Matrix>
        EIGEN_DONT_INLINE void solveWithFactors(const std::vector<Factor> &factors, int segments,
                                                Matrix &values)
        {
            // Forward substitution consumes the preceding knot without another RHS buffer.
            for (int knot = 1; knot < segments; ++knot)
            {
                factors[knot - 1].forward(values, knot * DerivativesPerKnot);
            }

            // Reuse the same descending sweep as the construction solve.
            backSubstitute<DerivativesPerKnot>(factors, segments, values);
        }

        /** @brief Find the first segment whose duration has changed.
         * @param durations Positive candidate durations in seconds, with an int-sized segment count.
         * @param powers Physical duration powers from the last successful solve.
         * @return Length of the exactly matching prefix, or zero when the topology changes.
         * @note The pivot at knot k depends on segments 0 through k. Changing segment j
         *       therefore preserves all factors at knots strictly before j.
         */
        template <class Powers>
        int matchingPrefix(const std::vector<double> &durations, const std::vector<Powers> &powers)
        {
            if (durations.size() != powers.size())
            {
                return 0;
            }

            int segment = 0;
            const int count = static_cast<int>(durations.size());
            while (segment < count && durations[segment] == powers[segment].h)
            {
                ++segment;
            }
            return segment;
        }

        enum class KnotSolve
        {
            Direct,
            Refined,
            Scaled
        };

        // Correct the leading error, then the residual of that correction.
        inline constexpr int kCorrectionPasses = 2;

        /** @brief Choose the knot equations from the duration spread.
         * @param durations Positive segment durations in knot order.
         * @param shortest_s Shortest segment duration in seconds, strictly positive.
         * @param longest_s Longest segment duration in seconds.
         * @return Common numerical strategy for the primal and adjoint solves.
         * @note The estimate is invariant to time units. It measures roundoff amplification,
         *       not the condition number of the complete knot system.
         */
        template <int Degree, int GradientScale>
        KnotSolve selectKnotSolve(const std::vector<double> &durations, double shortest_s, double longest_s)
        {
            constexpr double kEpsilon = std::numeric_limits<double>::epsilon();
            const double roundoff_limit = std::sqrt(kEpsilon);

            // Velocity blocks of the knot system scale as h^(2-degree).
            const auto blockRoundoff = [](double ratio)
            {
                double estimate = kEpsilon;
                for (int power = 0; power < Degree - 2; ++power)
                {
                    estimate *= ratio;
                }
                return estimate;
            };

            // The highest derivative jump contains one more inverse power of h.
            const double ratio = longest_s / shortest_s;
            const double block_roundoff = blockRoundoff(ratio);
            const double gradient_roundoff = std::abs(GradientScale) * block_roundoff * ratio;
            if (gradient_roundoff < roundoff_limit)
            {
                return KnotSolve::Direct;
            }

            if (block_roundoff < roundoff_limit)
            {
                return KnotSolve::Refined;
            }

            // With the full adjoint polynomial, isolated short pieces can use the
            // equilibrated factors while the estimate retains a quarter of the significand.
            const double isolated_limit = std::sqrt(roundoff_limit);
            if (block_roundoff >= isolated_limit)
            {
                return KnotSolve::Scaled;
            }

            // A knot between two short pieces is more sensitive to input rounding.
            // Only meshes in the extended LDLT range need this additional check.
            double shortest_pair_s = longest_s;
            for (std::size_t index = 1; index < durations.size(); ++index)
            {
                const double larger_s = std::max(durations[index - 1], durations[index]);
                shortest_pair_s = std::min(shortest_pair_s, larger_s);
            }
            return blockRoundoff(longest_s / shortest_pair_s) >= roundoff_limit ? KnotSolve::Scaled
                                                                                : KnotSolve::Refined;
        }

        /** @brief Physical input and polynomial storage owned once by the public spline.
         * @note Kernels borrow this state during calls; their factor and derivative caches live separately.
         */
        template <int DIM, int DEGREE>
        struct SplineData
        {
            using Polynomial = PPolyND<DIM, DEGREE + 1>;
            using CoefficientMatrix = typename Polynomial::CoefficientMatrix;
            std::vector<double> time_segments_;
            CoefficientMatrix spatial_points_;
            BoundaryConditions<DIM> boundary_;
            int num_segments_ = 0;
            double start_time_ = 0.0;
            Polynomial trajectory_;
        };

        /** @brief Pivoted interpolation equations for large duration spreads.
         * @tparam Degree Quintic or septic kernel degree.
         * @note The normal equations magnify inverse duration powers. Here the unknowns
         *       are the nonconstant coefficients in u = t / H, where H is the longest
         *       duration. Translation to a right endpoint only uses powers of h / H <= 1.
         *       Rows impose clamped derivatives, displacements and derivative continuity.
         *       The bandwidth is fixed, so both factorization and substitution are linear in N.
         */
        template <int Degree>
        class ScaledKnotSystem
        {
            static_assert(Degree == 5 || Degree == 7, "Only the quintic and septic kernels use this solve");
            using Scalar = long double;
            static constexpr int kLower = (Degree + 1) / 2;
            static constexpr int kClamped = kLower - 1;
            static constexpr int kUpper = Degree; // Original upper band plus fill from row pivoting.
            static constexpr int kWidth = kLower + 1 + kUpper;
            static constexpr int kVelocity = 1;
            static constexpr int kAcceleration = 2;
            static constexpr int kJerk = 3;

            struct Row
            {
                std::array<Scalar, kWidth> band{};
                Scalar rhs = 0;
                int pivot = 0;
            };

            std::vector<Row> rows_;
            std::array<Scalar, Degree + 1> powers_{};

            /** @brief Generate the binomial weights of a Taylor translation.
             * @return Pascal's triangle through the kernel degree, indexed by power and derivative.
             */
            static constexpr auto translationWeights()
            {
                std::array<std::array<int, Degree + 1>, Degree + 1> weights{};
                for (int power = 0; power <= Degree; ++power)
                {
                    weights[power][0] = 1;
                    for (int order = 1; order <= power; ++order)
                    {
                        weights[power][order] = weights[power - 1][order - 1] + weights[power - 1][order];
                    }
                }
                return weights;
            }

            static constexpr auto kBinomial = translationWeights();

            /** @brief Locate an entry inside the pivoted band.
             * @param row Equation index.
             * @param column Unknown index within the stored lower and upper bands.
             * @return Mutable scalar borrowed until the workspace changes.
             */
            Scalar &entry(int row, int column)
            {
                const int offset = kLower + (column - row);
                assert(offset >= 0 && offset < kWidth);
                return rows_[row].band[offset];
            }

            /** @brief Assemble the interpolation operator before eliminating any rows.
             * @param durations Positive segment durations in seconds, with pre-reserved row storage.
             */
            void assemble(const std::vector<double> &durations)
            {
                const int count = static_cast<int>(durations.size());
                rows_.assign(count * Degree, Row{});
                const Scalar longest_s = *std::max_element(durations.begin(), durations.end());
                powers_[0] = 1;
                for (int power = 1; power <= Degree; ++power)
                {
                    powers_[power] = powers_[power - 1] * longest_s;
                }

                // Each segment stores powers 1..Degree. Its constant is the given left waypoint.
                for (int row = 0; row < kClamped; ++row)
                {
                    entry(row, row) = 1;
                }
                for (int segment = 0; segment < count; ++segment)
                {
                    const int base = segment * Degree;
                    const Scalar span = durations[segment] / longest_s;
                    const bool interior = segment + 1 < count;
                    const int equations = interior ? Degree : kClamped + 1;
                    for (int order = 0; order < equations; ++order)
                    {
                        // Divide derivative constraints by order! to keep the next left coefficient unit-scaled.
                        const int row = base + kClamped + order;
                        Scalar power = order == 0 ? span : 1;
                        for (int k = std::max(order, 1); k <= Degree; ++k)
                        {
                            entry(row, base + k - 1) = kBinomial[k][order] * power;
                            power *= span;
                        }
                        if (interior && order > 0)
                        {
                            entry(row, base + Degree + order - 1) = -1;
                        }
                    }
                }
            }

            /** @brief Eliminate one band with partial pivoting and retain multipliers in place.
             * @return False if a pivot is zero or nonfinite. Only successful factors can be reused.
             */
            bool factorize()
            {
                const int size = static_cast<int>(rows_.size());
                for (int column = 0; column < size; ++column)
                {
                    const int bottom = std::min(size, column + kLower + 1);
                    const int end = std::min(size, column + kUpper + 1);

                    // Search the active lower band for the largest available pivot.
                    int pivot = column;
                    for (int row = column + 1; row < bottom; ++row)
                    {
                        if (std::abs(entry(row, column)) > std::abs(entry(pivot, column)))
                        {
                            pivot = row;
                        }
                    }
                    const Scalar diagonal = entry(pivot, column);
                    if (diagonal == 0 || !std::isfinite(diagonal))
                    {
                        return false;
                    }

                    // Earlier multipliers stay in elimination order. The solves replay these swaps.
                    rows_[column].pivot = pivot;
                    if (pivot != column)
                    {
                        for (int k = column; k < end; ++k)
                        {
                            std::swap(entry(column, k), entry(pivot, k));
                        }
                    }

                    // Store the elimination factors below the diagonal and update only the active band.
                    for (int row = column + 1; row < bottom; ++row)
                    {
                        Scalar &multiplier = entry(row, column);
                        multiplier /= diagonal;
                        for (int k = column + 1; k < end; ++k)
                        {
                            entry(row, k) -= multiplier * entry(column, k);
                        }
                    }
                }
                return true;
            }

            /** @brief Apply the cached permutations and triangular factors to one coordinate in place. */
            void solve()
            {
                const int size = static_cast<int>(rows_.size());
                for (int column = 0; column < size; ++column)
                {
                    auto &current = rows_[column];
                    std::swap(current.rhs, rows_[current.pivot].rhs);
                    const Scalar pivot_rhs = current.rhs;
                    for (int row = column + 1; row < std::min(size, column + kLower + 1); ++row)
                    {
                        rows_[row].rhs -= entry(row, column) * pivot_rhs;
                    }
                }

                // The upper factor includes fill introduced by pivoting.
                for (int row = size - 1; row >= 0; --row)
                {
                    Scalar rhs = rows_[row].rhs;
                    for (int column = row + 1; column < std::min(size, row + kUpper + 1); ++column)
                    {
                        rhs -= entry(row, column) * rows_[column].rhs;
                    }
                    rows_[row].rhs = rhs / entry(row, row);
                }
            }

            /** @brief Solve the transposed interpolation equations, undoing pivots in reverse order. */
            void solveTranspose()
            {
                const int size = static_cast<int>(rows_.size());
                for (int row = 0; row < size; ++row)
                {
                    const Scalar rhs = rows_[row].rhs / entry(row, row);
                    rows_[row].rhs = rhs;
                    for (int column = row + 1; column < std::min(size, row + kUpper + 1); ++column)
                    {
                        rows_[column].rhs -= entry(row, column) * rhs;
                    }
                }

                // Each transposed lower elimination precedes the inverse row swap.
                for (int column = size - 1; column >= 0; --column)
                {
                    auto &current = rows_[column];
                    Scalar rhs = current.rhs;
                    for (int row = column + 1; row < std::min(size, column + kLower + 1); ++row)
                    {
                        rhs -= entry(row, column) * rows_[row].rhs;
                    }
                    current.rhs = rhs;
                    std::swap(current.rhs, rows_[current.pivot].rhs);
                }
            }

            /** @brief Convert clamped derivatives between physical time and normalized Taylor rows.
             * @tparam Transpose Write physical gradients when true, otherwise load the primal RHS.
             * @param[in,out] endpoint Boundary inputs or boundary gradient destination.
             * @param first First equation for this clamped endpoint.
             * @param axis Spatial coordinate being solved.
             */
            template <bool Transpose, class Endpoint>
            void mapEndpoint(Endpoint &endpoint, int first, int axis)
            {
                const auto map = [&](auto &component, int order, Scalar factorial)
                {
                    Scalar &rhs = rows_[first + order - 1].rhs;
                    const Scalar scale = powers_[order] / factorial;
                    if constexpr (Transpose)
                    {
                        component[axis] = static_cast<double>(scale * rhs);
                    }
                    else
                    {
                        rhs = scale * component[axis];
                    }
                };
                map(endpoint.v, kVelocity, 1);
                map(endpoint.a, kAcceleration, 2);
                if constexpr (Degree == 7)
                {
                    map(endpoint.j, kJerk, 6);
                }
            }

            /** @brief Contract one adjoint with the moving right endpoint of a piece.
             * @param data Unchanged physical spline inputs and published coefficients.
             * @param segment Source piece index.
             * @param axis Spatial coordinate whose adjoint is in the workspace.
             * @return Contribution to the physical duration derivative per second.
             * @note H is a change of variables and can be held fixed during differentiation.
             */
            template <int Dim>
            Scalar durationPartial(const SplineData<Dim, Degree> &data, int segment, int axis) const
            {
                const int base = segment * (Degree + 1);
                const int first = segment * Degree + kClamped;
                const auto &coefficients = data.trajectory_.coefficients();
                if (segment + 1 < data.num_segments_)
                {
                    // The next piece stores all continuous derivatives at this knot.
                    // Only the constant highest derivative must come from the current piece.
                    const int next = base + Degree + 1;
                    Scalar partial = -rows_[first + Degree - 1].rhs * Degree * powers_[Degree - 1] *
                                     coefficients(base + Degree, axis);
                    for (int order = 1; order < Degree; ++order)
                    {
                        partial -= rows_[first + order - 1].rhs * order * powers_[order - 1] *
                                   coefficients(next + order, axis);
                    }
                    return partial;
                }

                // Evaluate the last right endpoint from its own coefficients.
                const Scalar duration_s = data.time_segments_[segment];
                Scalar partial = 0;
                for (int order = 0; order <= kClamped; ++order)
                {
                    Scalar derivative = 0;
                    for (int k = Degree; k > order; --k)
                    {
                        derivative = derivative * duration_s + static_cast<Scalar>(kBinomial[k][order + 1]) *
                                                                   coefficients(base + k, axis);
                    }
                    partial -= rows_[first + order].rhs * (order + 1) * powers_[order] * derivative;
                }
                return partial;
            }

        public:
            /** @brief Construct an empty band without allocating storage. */
            ScaledKnotSystem() = default;

            /** @brief Preserve the reserved band even when the source uses the ordinary solve.
             * @param other Independent source workspace.
             */
            ScaledKnotSystem(const ScaledKnotSystem &other)
            {
                *this = other;
            }

            /** @brief Copy the factors and keep room for a later change of numerical strategy.
             * @param other Source workspace, which may be this object.
             * @return This independent workspace.
             */
            ScaledKnotSystem &operator=(const ScaledKnotSystem &other)
            {
                if (this != &other)
                {
                    rows_.reserve(other.rows_.capacity());
                    rows_ = other.rows_;
                    powers_ = other.powers_;
                }
                return *this;
            }

            /** @brief Transfer the factor storage without copying its rows.
             * @param other Source workspace.
             */
            ScaledKnotSystem(ScaledKnotSystem &&other) noexcept = default;

            /** @brief Replace the current band with the source storage.
             * @param other Source workspace.
             * @return This workspace after transfer.
             */
            ScaledKnotSystem &operator=(ScaledKnotSystem &&other) noexcept = default;

            /** @brief Discard obsolete factors and reserve the band for a changed topology.
             * @param segments Positive segment count within the polynomial's index capacity.
             */
            void reserve(int segments)
            {
                rows_.clear();
                if (segments > 1)
                {
                    rows_.reserve(static_cast<std::size_t>(segments) * Degree);
                }
            }

            /** @brief Solve normalized coefficients using a single factorization for all coordinates.
             * @param data Borrowed physical spline inputs.
             * @param[out] coefficients Pre-sized ascending physical-time coefficients.
             * @param reuse True only for a previously successful solve with identical durations.
             * @return False on pivot breakdown or an unrepresentable coefficient.
             */
            template <int Dim, class Matrix>
            bool build(const SplineData<Dim, Degree> &data, Matrix &coefficients, bool reuse)
            {
                if (!reuse)
                {
                    assemble(data.time_segments_);
                    if (!factorize())
                    {
                        return false;
                    }
                }

                const int tail = static_cast<int>(rows_.size()) - kClamped;
                for (int axis = 0; axis < Dim; ++axis)
                {
                    for (auto &row : rows_)
                    {
                        row.rhs = 0;
                    }

                    // The two ends and the displacements are the only nonzero constraints.
                    mapEndpoint<false>(data.boundary_.start, 0, axis);
                    mapEndpoint<false>(data.boundary_.end, tail, axis);
                    for (int segment = 0; segment < data.num_segments_; ++segment)
                    {
                        rows_[segment * Degree + kClamped].rhs =
                            static_cast<Scalar>(data.spatial_points_(segment + 1, axis)) -
                            data.spatial_points_(segment, axis);
                    }
                    solve();

                    // Return to the public local-time representation without shifting the origin.
                    for (int segment = 0; segment < data.num_segments_; ++segment)
                    {
                        const int base = segment * (Degree + 1);
                        coefficients(base, axis) = data.spatial_points_(segment, axis);
                        for (int power = 1; power <= Degree; ++power)
                        {
                            const Scalar value = rows_[segment * Degree + power - 1].rhs / powers_[power];
                            if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<double>::max())
                            {
                                return false;
                            }
                            coefficients(base + power, axis) = static_cast<double>(value);
                        }
                    }
                }
                return true;
            }

            /** @brief Pull coefficient partials back through the same normalized constraints.
             * @param data Physical state corresponding to the retained factors.
             * @param partials Local physical coefficient partials in ascending powers.
             * @param[in,out] gradient Receives point and clamped partials and adds to direct duration terms.
             */
            template <int Dim, class Matrix>
            void backward(const SplineData<Dim, Degree> &data, const Matrix &partials,
                          SplineGradients<Dim> &gradient)
            {
                const int tail = static_cast<int>(rows_.size()) - kClamped;
                for (int axis = 0; axis < Dim; ++axis)
                {
                    for (int segment = 0; segment < data.num_segments_; ++segment)
                    {
                        const int base = segment * (Degree + 1);
                        for (int power = 1; power <= Degree; ++power)
                        {
                            rows_[segment * Degree + power - 1].rhs =
                                partials(base + power, axis) / powers_[power];
                        }
                    }
                    solveTranspose();
                    mapEndpoint<true>(gradient.boundary.start, 0, axis);
                    mapEndpoint<true>(gradient.boundary.end, tail, axis);

                    // Each displacement contributes equal and opposite gradients to its two waypoints.
                    Scalar previous = 0;
                    for (int segment = 0; segment < data.num_segments_; ++segment)
                    {
                        const Scalar current = rows_[segment * Degree + kClamped].rhs;
                        gradient.waypoints(segment, axis) =
                            static_cast<double>(previous - current + partials(segment * (Degree + 1), axis));
                        previous = current;
                        gradient.durations(segment) +=
                            static_cast<double>(durationPartial(data, segment, axis));
                    }
                    gradient.waypoints(data.num_segments_, axis) = static_cast<double>(previous);
                }
            }
        };

        /** @brief Specialized minimum-derivative numerical implementation for degree 3.
         * @note Owns only reusable solve caches. Physical inputs and the polynomial are borrowed per call;
         *       no pointer or reference to the enclosing spline survives a call.
         */
        template <int DIM>
        class SplineKernel<DIM, 3>
        {
        public:
            using Equations = SplineKernel;
            using RowVector = Eigen::Matrix<double, 1, DIM>;
            using CoefficientMatrix = typename PPolyND<DIM>::CoefficientMatrix;

            static constexpr int kCoefficientCount = 4;
            static constexpr int kMinDerivativeOrder = 2;

            using Gradients = SplineGradients<DIM>;

            using Data = SplineData<DIM, 3>;
            static constexpr int kWaypointGradientScale = 12;

        private:
            // Physical velocities at all knots; only the interior rows are solved.
            CoefficientMatrix derivatives_;
            CoefficientMatrix segment_slopes_;
            // Normalized upper entries and physical inverse pivots are reused by the adjoint.
            Eigen::VectorXd upper_multipliers_;
            Eigen::VectorXd inverse_pivots_;
            CoefficientMatrix adjoint_;

            struct TimePowers
            {
                double h;
                double h_inv;  // h^-1
                double h2_inv; // h^-2
                double h3_inv; // h^-3
            };
            std::vector<TimePowers> time_powers_;
            bool factors_ready_ = false;

        public:
            /** @brief Evaluate monomial bases in local physical time, through crackle.
             * @param t Local time in seconds.
             * @param[out] b_pos Position basis.
             * @param[out] b_vel Velocity basis.
             * @param[out] b_acc Acceleration basis.
             * @param[out] b_jerk Jerk basis.
             * @param[out] b_snap Snap basis.
             * @param[out] b_crackle Crackle basis.
             * @note Derivatives above this polynomial's degree are zero. No shared state is touched.
             */
            static inline void computeBasisFunctions(double t,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_pos,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_vel,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_acc,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_jerk,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_snap,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_crackle)
            {
                const double t2 = t * t;
                const double t3 = t2 * t;

                b_pos << 1, t, t2, t3;
                b_vel << 0, 1, 2 * t, 3 * t2;
                b_acc << 0, 0, 2, 6 * t;
                b_jerk << 0, 0, 0, 6;
                b_snap.setZero();
                b_crackle.setZero();
            }

            /** @brief Evaluate the squared acceleration at the right endpoint of this piece.
             * @param data Valid spline in physical units.
             * @param segment Source piece index.
             * @return Direct duration partial at fixed local coefficients.
             */
            static double endEnergyDensity(const Data &data, int segment)
            {
                const double duration_s = data.time_segments_[segment];
                const int base = segment * kCoefficientCount;
                const RowVector c2 = data.trajectory_.coefficients_.row(base + 2);
                const RowVector c3 = data.trajectory_.coefficients_.row(base + 3);

                const RowVector acc_end = 2.0 * c2 + (6.0 * duration_s) * c3;
                return acc_end.squaredNorm();
            }

            /** @brief Integrate squared acceleration on one segment.
             * @param data Valid physical spline with local coefficients in ascending powers.
             * @param segment Zero-based segment index.
             * @return Segment contribution to the minimum-acceleration energy.
             * @note The shifted Legendre modes on [0, 1] are orthogonal with squared norms
             *       1/(2k+1). Summing their squared amplitudes avoids cancellation between cross terms.
             */
            static EIGEN_ALWAYS_INLINE double segmentEnergy(const Data &data, int segment)
            {
                const int base = segment * kCoefficientCount;
                const auto &coefficients = data.trajectory_.coefficients_;
                const double duration_s = data.time_segments_[segment];

                const RowVector linear = (3.0 * duration_s) * coefficients.row(base + 3);
                const RowVector mean = 2.0 * coefficients.row(base + 2) + linear;
                return duration_s * (mean.squaredNorm() + linear.squaredNorm() * (1.0 / 3.0));
            }

            /** @brief Compute partial gradient of energy w.r.t. polynomial coefficients.
             *
             * @param data Physical spline data borrowed for this call.
             * @param[out] coefficient_partials Overwritten partial gradient ∂E/∂C, size (num_segments * 4) × DIM.
             *         Rows follow the same piece-major ascending-power order as coefficients(). Durations are held fixed.
             * @note Computes the direct partial derivative. Output resizes automatically and reuses matching storage.
             * @pre The spline is valid.
             */
            static void energyCoefficientPartials(const Data &data, CoefficientMatrix &coefficient_partials)
            {
                assert(data.trajectory_.isValid());
                coefficient_partials.setZero(data.num_segments_ * kCoefficientCount, DIM);

                for (int segment = 0; segment < data.num_segments_; ++segment)
                {
                    const double duration_s = data.time_segments_[segment];
                    const double duration2 = duration_s * duration_s;
                    const double duration3 = duration2 * duration_s;

                    const RowVector c2 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 2);
                    const RowVector c3 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 3);

                    coefficient_partials.row(segment * kCoefficientCount + 2) =
                        8.0 * c2 * duration_s + 12.0 * c3 * duration2;

                    coefficient_partials.row(segment * kCoefficientCount + 3) =
                        12.0 * c2 * duration2 + 24.0 * c3 * duration3;
                }
            }

            /** @brief Refresh cached factors and write prepared polynomial coefficients.
             * @param[in,out] data Owned physical state borrowed only for this call; polynomial storage is prepared.
             * @return False on factorization failure; the public spline owns invalidation and publication.
             */
            bool update(Data &data)
            {
                // Invalidate the cache before modifying any of its factors.
                const int unchanged = factors_ready_ ? matchingPrefix(data.time_segments_, time_powers_) : 0;
                factors_ready_ = false;
                prepareWorkspace(data);
                if (unchanged < data.num_segments_)
                {
                    precomputeTimePowers(data, unchanged);
                }
                precomputeSlopes(data);

                // Refresh the RHS even at knots with reusable pivots.
                const int first_changed_knot = std::max(1, unchanged);
                forwardSubstitute<true>(data, 1, first_changed_knot);
                forwardSubstitute<false>(data, first_changed_knot, data.num_segments_);

                // Only a complete solve can publish reusable factors.
                factors_ready_ = true;
                writeCoefficients(data);
                return true;
            }

            /** @brief Propagate gradients from coefficients/times to waypoints and boundaries (reference overload).
             *
             * @param data Physical spline data borrowed for this call.
             * @param coefficient_partials Input partial gradient ∂L/∂C, size (4N) × DIM.
             * @param[in,out] grads Prepared gradients initialized with independent duration partials.
             * @pre Input partials are finite and match the constructed spline; no input scan is performed.
             * @note Reuses the cached factorization with the same numerical strategy as construction.
             * @pre The spline is valid.
             */
            void backward(const Data &data, const CoefficientMatrix &coefficient_partials, Gradients &grads)
            {
                // Each right endpoint is written before becoming the next left endpoint.
                adjoint_.row(0).setZero();

                pullbackCoefficients(data, coefficient_partials, grads);
                solveAdjoint(data, grads);

                // A fully clamped segment has no free knot derivatives to correct.
                if (data.num_segments_ > 1)
                {
                    accumulateAdjoint(data, grads);
                }
            }

            /** @brief Evaluate the minimum-acceleration duration gradient at the left endpoint.
             * @param data Physical spline satisfying the interpolation constraints.
             * @param segment Valid segment index.
             * @return Total energy derivative with respect to this duration in seconds.
             */
            static EIGEN_ALWAYS_INLINE double segmentDurationGradient(const Data &data, int segment)
            {
                const RowVector c1 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 1);
                const RowVector c2 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 2);
                const RowVector c3 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 3);

                const double term_acc = 4.0 * c2.squaredNorm();
                const double term_jv = 12.0 * c1.dot(c3);

                return -term_acc + term_jv;
            }

            /** @brief Write integration-by-parts terms at the two clamped endpoints.
             * @tparam Add Select accumulation or overwrite at compile time.
             * @param data Physical spline data borrowed for this call.
             * @param[in,out] start Start endpoint partials in physical coordinates.
             * @param[in,out] end End endpoint partials in physical coordinates.
             * @param weight Energy multiplier.
             * @pre The spline is valid; outputs are exclusive.
             */
            template <bool Add>
            static void computeEnergyBoundaryGradient(const Data &data, EndpointDerivatives<DIM> &start,
                                               EndpointDerivatives<DIM> &end, double weight)
            {
                if constexpr (!Add)
                {
                    start.a.setZero();
                    end.a.setZero();
                    start.j.setZero();
                    end.j.setZero();
                }

                // Evaluate the start-boundary terms at local time zero.
                const RowVector c2_first = data.trajectory_.coefficients_.row(2);

                detail::storeGradient<Add>(start.v, weight * (-4.0 * c2_first.transpose()));

                // Evaluate the end-boundary terms at the final segment's physical duration.
                int last_idx = data.num_segments_ - 1;
                double duration_s = data.time_segments_[last_idx];

                const RowVector c2_last = data.trajectory_.coefficients_.row(last_idx * kCoefficientCount + 2);
                const RowVector c3_last = data.trajectory_.coefficients_.row(last_idx * kCoefficientCount + 3);

                RowVector acc_end = 2.0 * c2_last + 6.0 * c3_last * duration_s;

                detail::storeGradient<Add>(end.v, weight * (2.0 * acc_end.transpose()));
            }

        private:
            /** @brief Reuse topology-dependent storage and refresh the clamped endpoint derivatives.
             * @param data Physical spline data borrowed for this call.
             * @note Requires validated input. Same-topology updates skip all cache resizing;
             *       the first adjoint reuses storage prepared during construction.
             */
            void prepareWorkspace(const Data &data)
            {
                if (time_powers_.size() != data.time_segments_.size())
                {
                    resizeWorkspace(data);
                }

                // Boundary velocities change independently of the segment count.
                derivatives_.row(0) = data.boundary_.start.v.transpose();
                derivatives_.row(data.num_segments_) = data.boundary_.end.v.transpose();
            }

            /** @brief Resize primal, adjoint and factor caches after a segment-count change.
             * @param data Physical spline data borrowed for this call.
             * @note Duration-cache size records the prepared topology and is committed last.
             *       Allocation order is preserved; same-topology updates skip this function.
             */
            void resizeWorkspace(const Data &data)
            {
                adjoint_.resize(data.num_segments_ + 1, DIM);
                // Reserve in the original allocation order; publish the size after all caches are ready.
                time_powers_.reserve(data.num_segments_);
                segment_slopes_.resize(data.num_segments_, DIM);
                derivatives_.resize(data.num_segments_ + 1, DIM);
                upper_multipliers_.resize(data.num_segments_ - 1);
                inverse_pivots_.resize(data.num_segments_ - 1);
                time_powers_.resize(data.num_segments_);
            }

            /** @brief Cache physical duration reciprocals for interpolation and adjoints.
             * @param data Physical spline data borrowed for this call.
             * @param unchanged Length of the leading run whose cached powers are valid.
             */
            void precomputeTimePowers(const Data &data, int unchanged)
            {
                for (int segment = unchanged; segment < data.num_segments_; ++segment)
                {
                    auto &powers = time_powers_[segment];
                    powers.h = data.time_segments_[segment];
                    powers.h_inv = 1.0 / powers.h;
                    powers.h2_inv = powers.h_inv * powers.h_inv;
                    powers.h3_inv = powers.h2_inv * powers.h_inv;
                }
            }

            /** @brief Cache segment slopes in physical coordinate units per second.
             * @param data Physical spline data borrowed for this call.
             */
            void precomputeSlopes(const Data &data)
            {
                for (int segment = 0; segment < data.num_segments_; ++segment)
                {
                    segment_slopes_.row(segment) =
                        (data.spatial_points_.row(segment + 1) - data.spatial_points_.row(segment)) *
                        time_powers_[segment].h_inv;
                }
            }

            /** @brief Forward-substitute the free velocities of a contiguous knot range.
             * @param data Physical spline data borrowed for this call.
             * @tparam Reuse Use previously computed pivots for the unchanged prefix.
             * @param first First interior knot to process.
             * @param limit Exclusive end knot. An empty range leaves the workspace unchanged.
             * @note Endpoint velocities are clamped. A single segment needs no linear solve.
             *       Dividing each row by its upper coefficient removes a multiplication from
             *       the scalar elimination dependency chain; cached pivots retain physical units.
             */
            template <bool Reuse>
            void forwardSubstitute(const Data &data, int first, int limit)
            {
                // Half the energy has Hessian diagonal 4/T_left + 4/T_right and upper 2/T_right.
                for (int knot = first; knot < limit; ++knot)
                {
                    const double duration_ratio = time_powers_[knot].h * time_powers_[knot - 1].h_inv;
                    double inverse;
                    if constexpr (Reuse)
                    {
                        inverse = upper_multipliers_(knot - 1);
                    }
                    else
                    {
                        const double diagonal = 2.0 * (duration_ratio + 1.0);
                        const double previous_upper = knot > 1 ? upper_multipliers_(knot - 2) : 0.0;
                        inverse = 1.0 / (diagonal - duration_ratio * previous_upper);
                        upper_multipliers_(knot - 1) = inverse;
                        inverse_pivots_(knot - 1) = (0.5 * time_powers_[knot].h) * inverse;
                    }

                    RowVector rhs =
                        3.0 * (duration_ratio * segment_slopes_.row(knot - 1) + segment_slopes_.row(knot));
                    // The preceding row is either clamped or already forward-substituted.
                    rhs -= duration_ratio * derivatives_.row(knot - 1);
                    if (knot + 1 == data.num_segments_)
                    {
                        rhs -= derivatives_.row(data.num_segments_);
                    }
                    derivatives_.row(knot) = inverse * rhs;
                }
            }

            /** @brief Complete the cubic adjoint solve without changing the clamped endpoints.
             * @param data Physical spline data borrowed for this call.
             * @param[in,out] values Forward-substituted knot rows; receives the physical solution.
             */
            void backSubstitute(const Data &data, CoefficientMatrix &values) const
            {
                // The final boundary contribution was already moved to the RHS.
                for (int knot = data.num_segments_ - 2; knot > 0; --knot)
                {
                    values.row(knot) -= upper_multipliers_(knot - 1) * values.row(knot + 1);
                }
            }

            /** @brief Finish the velocity solve and write cubic coefficients in one descending sweep.
             * @param[in,out] data Exclusive input and destination for ascending-power rows.
             */
            void writeCoefficients(Data &data)
            {
                // Solve the left velocity as soon as the right one is available.
                for (int segment = data.num_segments_ - 1; segment >= 0; --segment)
                {
                    if (segment > 0 && segment + 1 < data.num_segments_)
                    {
                        derivatives_.row(segment) -=
                            upper_multipliers_(segment - 1) * derivatives_.row(segment + 1);
                    }
                    const auto &powers = time_powers_[segment];
                    data.trajectory_.coefficients_.row(segment * kCoefficientCount) =
                        data.spatial_points_.row(segment);
                    data.trajectory_.coefficients_.row(segment * kCoefficientCount + 1) =
                        derivatives_.row(segment);
                    data.trajectory_.coefficients_.row(segment * kCoefficientCount + 2) =
                        powers.h_inv * (3.0 * segment_slopes_.row(segment) - 2.0 * derivatives_.row(segment) -
                                        derivatives_.row(segment + 1));
                    data.trajectory_.coefficients_.row(segment * kCoefficientCount + 3) =
                        powers.h2_inv * (-2.0 * segment_slopes_.row(segment) + derivatives_.row(segment) +
                                         derivatives_.row(segment + 1));
                }
            }

            /** @brief Pull back the cubic Hermite map at fixed physical knot velocities.
             * @param data Physical spline data borrowed for this call.
             * @param coefficient_partials Piece-major physical coefficient partials, borrowed for this call.
             * @param[in,out] gradient Receives direct point/time partials; adjoint_ receives velocity seeds.
             */
            void pullbackCoefficients(const Data &data, const CoefficientMatrix &coefficient_partials,
                                      Gradients &gradient)
            {
                for (int segment = 0; segment < data.num_segments_; ++segment)
                {
                    const auto &powers = time_powers_[segment];
                    const RowVector grad_c2 = coefficient_partials.row(segment * kCoefficientCount + 2);
                    const RowVector grad_c3 = coefficient_partials.row(segment * kCoefficientCount + 3);

                    const RowVector point_partial =
                        (3.0 * powers.h2_inv) * grad_c2 - (2.0 * powers.h3_inv) * grad_c3;
                    gradient.addWaypoint(segment,
                                         coefficient_partials.row(segment * kCoefficientCount) - point_partial);
                    gradient.waypoints.row(segment + 1) = point_partial;

                    const RowVector left_partial = (-2.0 * powers.h_inv) * grad_c2 + powers.h2_inv * grad_c3;
                    const RowVector right_partial = -powers.h_inv * grad_c2 + powers.h2_inv * grad_c3;
                    adjoint_.row(segment) +=
                        coefficient_partials.row(segment * kCoefficientCount + 1) + left_partial;
                    adjoint_.row(segment + 1) = right_partial;

                    // At a fixed endpoint state, the coefficient response cancels the time drift.
                    const RowVector right_acceleration =
                        data.trajectory_.template rightKnotDerivative<kMinDerivativeOrder>(segment, powers.h);
                    const RowVector time_partials = point_partial.cwiseProduct(derivatives_.row(segment + 1)) +
                                                    right_partial.cwiseProduct(right_acceleration);
                    gradient.durations(segment) -= time_partials.sum();
                }
            }

            /** @brief Preserve clamped velocity seeds and reuse the symmetric primal factorization.
             * @param data Physical spline data borrowed for this call.
             * @param[in,out] gradient Receives direct endpoint velocity gradients.
             * @note Only interior velocities are free; zero endpoint adjoints enforce those constraints.
             */
            void solveAdjoint(const Data &data, Gradients &gradient)
            {
                gradient.boundary.start.v = adjoint_.row(0).transpose();
                gradient.boundary.end.v = adjoint_.row(data.num_segments_).transpose();
                adjoint_.row(0).setZero();
                adjoint_.row(data.num_segments_).setZero();

                for (int knot = 1; knot < data.num_segments_; ++knot)
                {
                    adjoint_.row(knot) -= (2.0 * time_powers_[knot - 1].h_inv) * adjoint_.row(knot - 1);
                    adjoint_.row(knot) *= inverse_pivots_(knot - 1);
                }
                backSubstitute(data, adjoint_);
            }

            /** @brief Add cubic adjoint endpoint forces and the polarized Hamiltonian time correction.
             * @param data Physical spline data borrowed for this call.
             * @param[in,out] gradient Total physical point, time and clamped velocity gradients.
             */
            void accumulateAdjoint(const Data &data, Gradients &gradient) const
            {
                for (int segment = 0; segment < data.num_segments_; ++segment)
                {
                    const auto &powers = time_powers_[segment];
                    // The adjoint has zero positions and the solved knot velocity adjoints.
                    const RowVector lambda_c2 =
                        -powers.h_inv * (2.0 * adjoint_.row(segment) + adjoint_.row(segment + 1));
                    const RowVector lambda_c3 =
                        powers.h2_inv * (adjoint_.row(segment) + adjoint_.row(segment + 1));
                    const RowVector point_partial = -6.0 * lambda_c3;
                    gradient.addWaypoint(segment, point_partial);
                    gradient.addWaypoint(segment + 1, -point_partial);

                    gradient.durations(segment) +=
                        4.0 *
                            data.trajectory_.coefficients_.row(segment * kCoefficientCount + 2).dot(lambda_c2) -
                        6.0 * adjoint_.row(segment).dot(
                                  data.trajectory_.coefficients_.row(segment * kCoefficientCount + 3)) -
                        6.0 * derivatives_.row(segment).dot(lambda_c3);

                    if (segment == 0)
                    {
                        gradient.boundary.start.v += 2.0 * lambda_c2.transpose();
                    }
                    if (segment + 1 == data.num_segments_)
                    {
                        gradient.boundary.end.v -= (2.0 * lambda_c2 + (6.0 * powers.h) * lambda_c3).transpose();
                    }
                }
            }
        };

        /** @brief Degree-5 minimum-jerk equations, Hermite map and physical derivatives.
         * @note Stores derivative rows and reciprocal powers. The block solver owns the factors.
         */
        template <int DIM>
        struct KnotEquations<DIM, 5>
        {
            using RowVector = Eigen::Matrix<double, 1, DIM>;
            using CoefficientMatrix = typename PPolyND<DIM>::CoefficientMatrix;

            static constexpr int kCoefficientCount = 6;
            static constexpr int kMinDerivativeOrder = 3;

            using Gradients = SplineGradients<DIM>;

            using Data = SplineData<DIM, 5>;
            static constexpr int kWaypointGradientScale = -240;

            // Knot-major rows: each knot's physical derivatives are adjacent in memory.
            static constexpr int kDerivativesPerKnot = 2;
            using Factor = detail::BlockLDLT2;
            using Block = typename Factor::Block;
            CoefficientMatrix derivatives_;
            CoefficientMatrix adjoint_;
            CoefficientMatrix adjoint_coefficients_;

            struct TimePowers
            {
                double h;
                double h_inv;
                double h2_inv;
                double h3_inv;
                double h4_inv;
                double h5_inv;
            };
            std::vector<TimePowers> time_powers_;

            /** @brief Evaluate monomial bases in local physical time, through crackle.
             * @param t Local time in seconds.
             * @param[out] b_pos Position basis.
             * @param[out] b_vel Velocity basis.
             * @param[out] b_acc Acceleration basis.
             * @param[out] b_jerk Jerk basis.
             * @param[out] b_snap Snap basis.
             * @param[out] b_crackle Crackle basis.
             * @note Derivatives above this polynomial's degree are zero. No shared state is touched.
             */
            static inline void computeBasisFunctions(double t,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_pos,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_vel,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_acc,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_jerk,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_snap,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_crackle)
            {
                const double t2 = t * t;
                const double t3 = t2 * t;
                const double t4 = t3 * t;
                const double t5 = t4 * t;

                b_pos << 1, t, t2, t3, t4, t5;
                b_vel << 0, 1, 2 * t, 3 * t2, 4 * t3, 5 * t4;
                b_acc << 0, 0, 2, 6 * t, 12 * t2, 20 * t3;
                b_jerk << 0, 0, 0, 6, 24 * t, 60 * t2;
                b_snap << 0, 0, 0, 0, 24, 120 * t;
                b_crackle << 0, 0, 0, 0, 0, 120;
            }

            /** @brief Evaluate the squared jerk at the right endpoint of this piece.
             * @param data Valid spline in physical units.
             * @param segment Source piece index.
             * @return Direct duration partial at fixed local coefficients.
             */
            static double endEnergyDensity(const Data &data, int segment)
            {
                const double duration_s = data.time_segments_[segment];
                const int base = segment * kCoefficientCount;
                const RowVector c3 = data.trajectory_.coefficients_.row(base + 3);
                const RowVector c4 = data.trajectory_.coefficients_.row(base + 4);
                const RowVector c5 = data.trajectory_.coefficients_.row(base + 5);

                const RowVector jerk_end = 6.0 * c3 + duration_s * (24.0 * c4 + (60.0 * duration_s) * c5);
                return jerk_end.squaredNorm();
            }

            /** @brief Integrate squared jerk on one segment.
             * @param data Valid physical spline with local coefficients in ascending powers.
             * @param segment Zero-based segment index.
             * @return Segment contribution to the minimum-jerk energy.
             * @note The shifted Legendre modes on [0, 1] are orthogonal with squared norms
             *       1/(2k+1). Summing their squared amplitudes avoids cancellation between cross terms.
             */
            static EIGEN_ALWAYS_INLINE double segmentEnergy(const Data &data, int segment)
            {
                const int base = segment * kCoefficientCount;
                const auto &coefficients = data.trajectory_.coefficients_;
                const double duration_s = data.time_segments_[segment];
                const double duration2 = duration_s * duration_s;

                const RowVector scaled_c4 = (12.0 * duration_s) * coefficients.row(base + 4);
                const RowVector quadratic = (10.0 * duration2) * coefficients.row(base + 5);
                const RowVector linear = scaled_c4 + 3.0 * quadratic;
                const RowVector mean = 6.0 * coefficients.row(base + 3) + scaled_c4 + 2.0 * quadratic;
                return duration_s * (mean.squaredNorm() + linear.squaredNorm() * (1.0 / 3.0) +
                                     quadratic.squaredNorm() * (1.0 / 5.0));
            }

            /** @brief Compute partial gradient of energy w.r.t. polynomial coefficients.
             *
             * @param data Physical spline data borrowed for this call.
             * @param[out] coefficient_partials Overwritten partial gradient ∂E/∂C, size (num_segments * 6) × DIM.
             *         Rows follow the same piece-major ascending-power order as coefficients(). Durations are held fixed.
             * @note Computes the direct partial derivative. Output resizes automatically and reuses matching storage.
             * @pre The spline is valid.
             */
            static void energyCoefficientPartials(const Data &data, CoefficientMatrix &coefficient_partials)
            {
                assert(data.trajectory_.isValid());
                coefficient_partials.setZero(data.num_segments_ * kCoefficientCount, DIM);

                for (int segment = 0; segment < data.num_segments_; ++segment)
                {
                    double duration_s = data.time_segments_[segment];
                    const double duration2 = duration_s * duration_s;
                    const double duration3 = duration2 * duration_s;
                    const double duration4 = duration3 * duration_s;
                    const double duration5 = duration4 * duration_s;

                    const RowVector c3 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 3);
                    const RowVector c4 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 4);
                    const RowVector c5 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 5);

                    coefficient_partials.row(segment * kCoefficientCount + 3) =
                        72.0 * c3 * duration_s + 144.0 * c4 * duration2 + 240.0 * c5 * duration3;

                    coefficient_partials.row(segment * kCoefficientCount + 4) =
                        144.0 * c3 * duration2 + 384.0 * c4 * duration3 + 720.0 * c5 * duration4;

                    coefficient_partials.row(segment * kCoefficientCount + 5) =
                        240.0 * c3 * duration3 + 720.0 * c4 * duration4 + 1440.0 * c5 * duration5;
                }
            }

            /** @brief Evaluate the minimum-jerk duration gradient at the left endpoint.
             * @param data Physical spline satisfying the interpolation constraints.
             * @param segment Valid segment index.
             * @return Total energy derivative with respect to this duration in seconds.
             */
            static EIGEN_ALWAYS_INLINE double segmentDurationGradient(const Data &data, int segment)
            {
                const RowVector c1 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 1);
                const RowVector c2 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 2);
                const RowVector c3 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 3);
                const RowVector c4 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 4);
                const RowVector c5 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 5);

                const double term_jerk = 36.0 * c3.squaredNorm();
                const double term_sa = 96.0 * c2.dot(c4);
                const double term_cv = 240.0 * c1.dot(c5);

                return -term_jerk + term_sa - term_cv;
            }

            /** @brief Write integration-by-parts terms at the two clamped endpoints.
             * @tparam Add Select accumulation or overwrite at compile time.
             * @param data Physical spline data borrowed for this call.
             * @param[in,out] start Start endpoint partials in physical coordinates.
             * @param[in,out] end End endpoint partials in physical coordinates.
             * @param weight Energy multiplier.
             * @pre The spline is valid; outputs are exclusive.
             */
            template <bool Add>
            static void computeEnergyBoundaryGradient(const Data &data, EndpointDerivatives<DIM> &start,
                                               EndpointDerivatives<DIM> &end, double weight)
            {
                if constexpr (!Add)
                {
                    start.j.setZero();
                    end.j.setZero();
                }

                // Evaluate the start-boundary terms at local time zero.
                const RowVector c3_first = data.trajectory_.coefficients_.row(3);
                const RowVector c4_first = data.trajectory_.coefficients_.row(4);

                detail::storeGradient<Add>(start.v, weight * (48.0 * c4_first.transpose()));
                detail::storeGradient<Add>(start.a, weight * (-12.0 * c3_first.transpose()));

                // Evaluate the end-boundary terms at the final segment's physical duration.
                int last_idx = data.num_segments_ - 1;
                double duration_s = data.time_segments_[last_idx];
                const double duration2 = duration_s * duration_s;

                const RowVector c3_last = data.trajectory_.coefficients_.row(last_idx * kCoefficientCount + 3);
                const RowVector c4_last = data.trajectory_.coefficients_.row(last_idx * kCoefficientCount + 4);
                const RowVector c5_last = data.trajectory_.coefficients_.row(last_idx * kCoefficientCount + 5);

                RowVector jerk_end = 6.0 * c3_last + 24.0 * c4_last * duration_s + 60.0 * c5_last * duration2;
                RowVector snap_end = 24.0 * c4_last + 120.0 * c5_last * duration_s;

                detail::storeGradient<Add>(end.v, weight * (-2.0 * snap_end.transpose()));
                detail::storeGradient<Add>(end.a, weight * (2.0 * jerk_end.transpose()));
            }

            /** @brief Assemble one knot's stationarity equation for half the integrated squared derivative.
             * @param data Physical spline data borrowed for this call.
             * @param knot Interior knot index in [1, data.num_segments_).
             * @param[out] diagonal Symmetric diagonal block of the physical energy Hessian.
             * @param[out] previous Coupling to the preceding knot.
             * @note Writes this knot's RHS to derivatives_; fixed endpoint terms move to that RHS.
             */
            EIGEN_ALWAYS_INLINE void assembleKnotSystem(const Data &data, int knot, Block &diagonal,
                                                        Block &previous)
            {
                const int end_row = data.num_segments_ * kDerivativesPerKnot;
                const auto &left = time_powers_[knot - 1];
                const auto &right = time_powers_[knot];

                // These constants are the exact unit-interval Hermite energy Gram matrix.
                diagonal(0, 0) = 192.0 * left.h3_inv + 192.0 * right.h3_inv;
                diagonal(1, 0) = -36.0 * left.h2_inv + 36.0 * right.h2_inv;
                diagonal(1, 1) = 9.0 * left.h_inv + 9.0 * right.h_inv;
                previous(0, 0) = 168.0 * left.h3_inv;
                previous(0, 1) = 24.0 * left.h2_inv;
                previous(1, 0) = -24.0 * left.h2_inv;
                previous(1, 1) = -3.0 * left.h_inv;

                const RowVector delta_left =
                    data.spatial_points_.row(knot) - data.spatial_points_.row(knot - 1);
                const RowVector delta_right =
                    data.spatial_points_.row(knot + 1) - data.spatial_points_.row(knot);
                RowVector rhs0 = 360.0 * left.h4_inv * delta_left + 360.0 * right.h4_inv * delta_right;
                RowVector rhs1 = -60.0 * left.h3_inv * delta_left + 60.0 * right.h3_inv * delta_right;
                if (knot == 1)
                {
                    rhs0 -= previous(0, 0) * derivatives_.row(0) + previous(0, 1) * derivatives_.row(1);
                    rhs1 -= previous(1, 0) * derivatives_.row(0) + previous(1, 1) * derivatives_.row(1);
                }
                if (knot + 1 == data.num_segments_)
                {
                    rhs0 -= 168.0 * right.h3_inv * derivatives_.row(end_row) -
                            24.0 * right.h2_inv * derivatives_.row(end_row + 1);
                    rhs1 -= 24.0 * right.h2_inv * derivatives_.row(end_row) -
                            3.0 * right.h_inv * derivatives_.row(end_row + 1);
                }
                derivatives_.row(knot * kDerivativesPerKnot) = rhs0;
                derivatives_.row(knot * kDerivativesPerKnot + 1) = rhs1;
            }

            /** @brief Interpolate physical coefficients from primal or adjoint knot derivatives.
             * @tparam Dual Use coefficient partials as derivative jumps for the adjoint polynomial.
             * @param segments Number of prepared pieces.
             * @param input Physical waypoints for the primal or ascending coefficient partials for the adjoint.
             * @param[out] coefficients Pre-sized piece-major coefficients in local seconds.
             */
            template <bool Dual>
            void writeCoefficients(int segments, const CoefficientMatrix &input,
                                   CoefficientMatrix &coefficients) const
            {
                const auto &knots = Dual ? adjoint_ : derivatives_;
                for (int segment = 0; segment < segments; ++segment)
                {
                    const auto &powers = time_powers_[segment];
                    const int coefficient_row = segment * kCoefficientCount;
                    const int left_row = segment * kDerivativesPerKnot;
                    const int right_row = left_row + kDerivativesPerKnot;
                    RowVector position;
                    RowVector velocity = knots.row(left_row);
                    RowVector acceleration = knots.row(left_row + 1);
                    const RowVector end_velocity = knots.row(right_row);
                    const RowVector end_acceleration = knots.row(right_row + 1);

                    RowVector displacement;
                    if constexpr (Dual)
                    {
                        // The adjoint ends at zero position. Its left derivatives jump by
                        // (-1)^(k+1) * g[k] / k! in derivative order Degree - k.
                        position = (1.0 / 120.0) * input.row(coefficient_row + 5);
                        velocity -= (1.0 / 24.0) * input.row(coefficient_row + 4);
                        acceleration += (1.0 / 6.0) * input.row(coefficient_row + 3);
                        displacement = -position;
                    }
                    else
                    {
                        position = input.row(segment);
                        displacement = input.row(segment + 1) - position;
                    }

                    const RowVector quadratic = 0.5 * acceleration;

                    // Match the right endpoint after subtracting the left-end Taylor polynomial.
                    const RowVector position_residual =
                        displacement - powers.h * velocity - (powers.h * powers.h) * quadratic;
                    const RowVector velocity_residual = end_velocity - velocity - powers.h * acceleration;
                    const RowVector acceleration_residual = end_acceleration - acceleration;
                    const RowVector cubic = (10.0 * powers.h3_inv) * position_residual -
                                            (4.0 * powers.h2_inv) * velocity_residual +
                                            (0.5 * powers.h_inv) * acceleration_residual;
                    const RowVector quartic = (-15.0 * powers.h4_inv) * position_residual +
                                              (7.0 * powers.h3_inv) * velocity_residual -
                                              powers.h2_inv * acceleration_residual;
                    const RowVector quintic = (6.0 * powers.h5_inv) * position_residual -
                                              (3.0 * powers.h4_inv) * velocity_residual +
                                              (0.5 * powers.h3_inv) * acceleration_residual;

                    // Publish together, after all source rows and duration powers have been read.
                    coefficients.row(coefficient_row) = position;
                    coefficients.row(coefficient_row + 1) = velocity;
                    coefficients.row(coefficient_row + 2) = quadratic;
                    coefficients.row(coefficient_row + 3) = cubic;
                    coefficients.row(coefficient_row + 4) = quartic;
                    coefficients.row(coefficient_row + 5) = quintic;
                }
            }

            /** @brief Map coefficient partials to knot seeds with the transpose Hermite map.
             * @tparam Dual Defer endpoint forces to the reconstructed adjoint polynomial.
             * @param data Physical spline corresponding to the cached factors.
             * @param coefficient_partials Ascending physical coefficient partials.
             * @param[in,out] gradient Receives the direct contributions to the physical gradients.
             */
            template <bool Dual>
            void pullbackCoefficients(const Data &data, const CoefficientMatrix &coefficient_partials,
                                      Gradients &gradient)
            {
                for (int segment = 0; segment < data.num_segments_; ++segment)
                {
                    const auto &powers = time_powers_[segment];
                    const int coefficient_row = segment * kCoefficientCount;
                    const int left_row = segment * kDerivativesPerKnot;
                    const int right_row = left_row + kDerivativesPerKnot;

                    // Normalize the three high-order seeds once in velocity units.
                    const RowVector g3 = powers.h2_inv * coefficient_partials.row(coefficient_row + 3);
                    const RowVector g4 = powers.h3_inv * coefficient_partials.row(coefficient_row + 4);
                    const RowVector g5 = powers.h4_inv * coefficient_partials.row(coefficient_row + 5);
                    const RowVector grad_v_left = -6.0 * g3 + 8.0 * g4 - 3.0 * g5;
                    const RowVector grad_a_left = powers.h * (-1.5 * g3 + 1.5 * g4 - 0.5 * g5);
                    const RowVector grad_v_right = -4.0 * g3 + 7.0 * g4 - 3.0 * g5;
                    const RowVector grad_a_right = powers.h * (0.5 * g3 - g4 + 0.5 * g5);

                    adjoint_.row(left_row) += grad_v_left + coefficient_partials.row(coefficient_row + 1);
                    adjoint_.row(right_row) = grad_v_right;
                    adjoint_.row(left_row + 1) +=
                        grad_a_left + 0.5 * coefficient_partials.row(coefficient_row + 2);
                    adjoint_.row(right_row + 1) = grad_a_right;

                    if constexpr (Dual)
                    {
                        gradient.waypoints.row(segment) = coefficient_partials.row(coefficient_row);
                        continue;
                    }

                    // Use the knot states already obtained by the forward solve.
                    const RowVector right_velocity = derivatives_.row(right_row);
                    const RowVector right_acceleration = derivatives_.row(right_row + 1);

                    const RowVector point_partial = powers.h_inv * (10.0 * g3 - 15.0 * g4 + 6.0 * g5);
                    gradient.addWaypoint(segment, coefficient_partials.row(coefficient_row) - point_partial);
                    gradient.waypoints.row(segment + 1) = point_partial;

                    // At a fixed endpoint state, the coefficient response cancels the time drift.
                    const RowVector right_jerk =
                        data.trajectory_.template rightKnotDerivative<kMinDerivativeOrder>(segment, powers.h);
                    const RowVector time_partials = point_partial.cwiseProduct(right_velocity) +
                                                    grad_v_right.cwiseProduct(right_acceleration) +
                                                    grad_a_right.cwiseProduct(right_jerk);
                    gradient.durations(segment) -= time_partials.sum();
                }

                if constexpr (Dual)
                {
                    // The high-order adjoint derivatives carry all other boundary forces.
                    gradient.waypoints.row(data.num_segments_).setZero();
                    gradient.boundary.start.v = coefficient_partials.row(1).transpose();
                    gradient.boundary.start.a = 0.5 * coefficient_partials.row(2).transpose();
                }
                else
                {
                    const int end_row = data.num_segments_ * kDerivativesPerKnot;
                    gradient.boundary.start.v = adjoint_.row(0).transpose();
                    gradient.boundary.end.v = adjoint_.row(end_row).transpose();
                    gradient.boundary.start.a = adjoint_.row(1).transpose();
                    gradient.boundary.end.a = adjoint_.row(end_row + 1).transpose();
                }
            }

            /** @brief Upper half of the local power series determined by both endpoint states. */
            struct HighCoefficients
            {
                RowVector c3;
                RowVector c4;
                RowVector c5;
            };

            /** @brief Map endpoint derivatives to high-order Hermite coefficients with both positions fixed at zero.
             * @param segment Piece index. The adjoint buffer holds the endpoint derivatives or their corrections.
             * @return High-order coefficients in local physical seconds for refinement or the adjoint.
             * @note Scale endpoint derivatives to velocity units before applying the unit-interval Hermite map.
             */
            EIGEN_ALWAYS_INLINE HighCoefficients zeroPositionHermite(int segment) const
            {
                const auto &powers = time_powers_[segment];
                const int left_row = segment * kDerivativesPerKnot;
                const int right_row = left_row + kDerivativesPerKnot;
                const RowVector adjoint_v_left = adjoint_.row(left_row);
                const RowVector adjoint_v_right = adjoint_.row(right_row);
                const RowVector scaled_a_left = powers.h * adjoint_.row(left_row + 1);
                const RowVector scaled_a_right = powers.h * adjoint_.row(right_row + 1);
                HighCoefficients high;
                high.c3 = powers.h2_inv * (-6.0 * adjoint_v_left - 4.0 * adjoint_v_right - 1.5 * scaled_a_left +
                                           0.5 * scaled_a_right);
                high.c4 = powers.h3_inv *
                          (8.0 * adjoint_v_left + 7.0 * adjoint_v_right + 1.5 * scaled_a_left - scaled_a_right);
                high.c5 = powers.h4_inv * (-3.0 * adjoint_v_left - 3.0 * adjoint_v_right - 0.5 * scaled_a_left +
                                           0.5 * scaled_a_right);

                return high;
            }

            /** @brief Subtract the knot equation using the high-order derivative jumps across the knot.
             * @param knot Interior knot index.
             * @param left Local physical-time coefficients of the preceding piece.
             * @param right Local physical-time coefficients of the following piece.
             * @param[in,out] residual Knot right-hand side. Integration by parts gives the alternating signs.
             */
            void addContinuityResidual(int knot, const HighCoefficients &left, const HighCoefficients &right,
                                       CoefficientMatrix &residual) const
            {
                const int row = knot * kDerivativesPerKnot;
                const double duration_s = time_powers_[knot - 1].h;
                const RowVector delta4 = 24.0 * (right.c4 - left.c4);
                const RowVector delta3 = 6.0 * (right.c3 - left.c3);
                const RowVector fifth = 120.0 * left.c5;

                residual.row(row) += duration_s * fifth - delta4;
                residual.row(row + 1) += delta3 - duration_s * (24.0 * left.c4 + (0.5 * duration_s) * fifth);
            }

            /** @brief Read the high coefficients used in the knot continuity equations.
             * @param coefficients Physical coefficients of the primal or adjoint polynomial.
             * @param segment Zero-based piece index.
             * @return Local powers from the energy derivative order through the degree.
             */
            static HighCoefficients highAt(const CoefficientMatrix &coefficients, int segment)
            {
                const int base = segment * kCoefficientCount;
                return {coefficients.row(base + 3), coefficients.row(base + 4), coefficients.row(base + 5)};
            }

            /** @brief Add the zero-position Hermite correction for one segment.
             * @param segment Source segment index.
             * @param[in,out] coefficients Physical polynomial rows being refined.
             */
            void addCorrection(int segment, CoefficientMatrix &coefficients) const
            {
                const auto high = zeroPositionHermite(segment);
                const int base = segment * kCoefficientCount;
                const int row = segment * kDerivativesPerKnot;
                coefficients.row(base + 1) += adjoint_.row(row);
                coefficients.row(base + 2) += 0.5 * adjoint_.row(row + 1);
                coefficients.row(base + 3) += high.c3;
                coefficients.row(base + 4) += high.c4;
                coefficients.row(base + 5) += high.c5;
            }

            /** @brief Contract the adjoint polynomial with the physical endpoint variations.
             * @tparam Dual Use the refined polynomial with prescribed jumps, including the local Hermite terms.
             * @param data Physical spline satisfying the interpolation conditions.
             * @param[in,out] gradient Receives point, duration and clamped derivative contributions.
             * @note The bilinear endpoint form is constant along a piece. Contracting at the left
             *       endpoint avoids translating the primal and adjoint polynomials to the right.
             */
            template <bool Dual>
            void accumulateAdjoint(const Data &data, Gradients &gradient) const
            {
                for (int segment = 0; segment < data.num_segments_; ++segment)
                {
                    const auto &powers = time_powers_[segment];
                    const int coefficient_row = segment * kCoefficientCount;
                    HighCoefficients high;
                    RowVector adjoint_v_left;
                    RowVector adjoint_a_left;
                    if constexpr (Dual)
                    {
                        high = highAt(adjoint_coefficients_, segment);
                        adjoint_v_left = adjoint_coefficients_.row(coefficient_row + 1);
                        adjoint_a_left = 2.0 * adjoint_coefficients_.row(coefficient_row + 2);
                    }
                    else
                    {
                        high = zeroPositionHermite(segment);
                        const int left_row = segment * kDerivativesPerKnot;
                        adjoint_v_left = adjoint_.row(left_row);
                        adjoint_a_left = adjoint_.row(left_row + 1);
                    }

                    // Endpoint forces use physical derivatives of the adjoint polynomial.
                    const RowVector adjoint_jerk = 6.0 * high.c3;
                    const RowVector adjoint_snap = 24.0 * high.c4;
                    const RowVector adjoint_crackle = 120.0 * high.c5;
                    gradient.addWaypoint(segment, adjoint_crackle);
                    gradient.addWaypoint(segment + 1, -adjoint_crackle);

                    // The polarized Hamiltonian contracts matching physical derivatives.
                    const RowVector velocity = data.trajectory_.coefficients_.row(coefficient_row + 1);
                    const RowVector acceleration =
                        2.0 * data.trajectory_.coefficients_.row(coefficient_row + 2);
                    const RowVector jerk = 6.0 * data.trajectory_.coefficients_.row(coefficient_row + 3);
                    const RowVector snap = 24.0 * data.trajectory_.coefficients_.row(coefficient_row + 4);
                    const RowVector crackle = 120.0 * data.trajectory_.coefficients_.row(coefficient_row + 5);
                    const RowVector time_partials =
                        jerk.cwiseProduct(adjoint_jerk) + adjoint_v_left.cwiseProduct(crackle) +
                        velocity.cwiseProduct(adjoint_crackle) - adjoint_a_left.cwiseProduct(snap) -
                        acceleration.cwiseProduct(adjoint_snap);
                    gradient.durations(segment) += time_partials.sum();

                    // Only clamped endpoints contribute boundary derivative corrections.
                    if (segment == 0)
                    {
                        gradient.boundary.start.v -= adjoint_snap.transpose();
                        gradient.boundary.start.a += adjoint_jerk.transpose();
                    }
                    if (segment + 1 == data.num_segments_)
                    {
                        const RowVector end_v = powers.h * adjoint_crackle + adjoint_snap;
                        const RowVector end_a =
                            ((60.0 * powers.h) * high.c5 + adjoint_snap) * powers.h + adjoint_jerk;
                        gradient.boundary.end.v += end_v.transpose();
                        gradient.boundary.end.a -= end_a.transpose();
                    }
                }
            }
        };

        /** @brief Degree-7 minimum-snap equations, Hermite map and physical derivatives.
         * @note Stores derivative rows and reciprocal powers. The block solver owns the factors.
         */
        template <int DIM>
        struct KnotEquations<DIM, 7>
        {
            using RowVector = Eigen::Matrix<double, 1, DIM>;
            using CoefficientMatrix = typename PPolyND<DIM>::CoefficientMatrix;

            static constexpr int kCoefficientCount = 8;
            static constexpr int kMinDerivativeOrder = 4;

            using Gradients = SplineGradients<DIM>;

            using Data = SplineData<DIM, 7>;
            static constexpr int kWaypointGradientScale = 10080;

            // Knot-major rows: each knot's physical derivatives are adjacent in memory.
            static constexpr int kDerivativesPerKnot = 3;
            using Factor = detail::BlockLDLT3;
            using Block = typename Factor::Block;
            CoefficientMatrix derivatives_;
            CoefficientMatrix adjoint_;
            CoefficientMatrix adjoint_coefficients_;

            struct TimePowers
            {
                double h;
                double h_inv;
                double h2_inv;
                double h3_inv;
                double h4_inv;
                double h5_inv;
                double h6_inv;
                double h7_inv;
            };
            std::vector<TimePowers> time_powers_;

            /** @brief Evaluate monomial bases in local physical time, through crackle.
             * @param t Local time in seconds.
             * @param[out] b_pos Position basis.
             * @param[out] b_vel Velocity basis.
             * @param[out] b_acc Acceleration basis.
             * @param[out] b_jerk Jerk basis.
             * @param[out] b_snap Snap basis.
             * @param[out] b_crackle Crackle basis.
             * @note Derivatives above this polynomial's degree are zero. No shared state is touched.
             */
            static inline void computeBasisFunctions(double t,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_pos,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_vel,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_acc,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_jerk,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_snap,
                                                     Eigen::Matrix<double, 1, kCoefficientCount> &b_crackle)
            {
                const double t2 = t * t;
                const double t3 = t2 * t;
                const double t4 = t3 * t;
                const double t5 = t4 * t;
                const double t6 = t5 * t;
                const double t7 = t6 * t;

                b_pos << 1, t, t2, t3, t4, t5, t6, t7;
                b_vel << 0, 1, 2 * t, 3 * t2, 4 * t3, 5 * t4, 6 * t5, 7 * t6;
                b_acc << 0, 0, 2, 6 * t, 12 * t2, 20 * t3, 30 * t4, 42 * t5;
                b_jerk << 0, 0, 0, 6, 24 * t, 60 * t2, 120 * t3, 210 * t4;
                b_snap << 0, 0, 0, 0, 24, 120 * t, 360 * t2, 840 * t3;
                b_crackle << 0, 0, 0, 0, 0, 120, 720 * t, 2520 * t2;
            }

            /** @brief Evaluate the squared snap at the right endpoint of this piece.
             * @param data Valid spline in physical units.
             * @param segment Source piece index.
             * @return Direct duration partial at fixed local coefficients.
             */
            static double endEnergyDensity(const Data &data, int segment)
            {
                const double duration_s = data.time_segments_[segment];
                const int base = segment * kCoefficientCount;
                const RowVector c4 = data.trajectory_.coefficients_.row(base + 4);
                const RowVector c5 = data.trajectory_.coefficients_.row(base + 5);
                const RowVector c6 = data.trajectory_.coefficients_.row(base + 6);
                const RowVector c7 = data.trajectory_.coefficients_.row(base + 7);

                const RowVector snap_end =
                    24.0 * c4 +
                    duration_s * (120.0 * c5 + duration_s * (360.0 * c6 + (840.0 * duration_s) * c7));
                return snap_end.squaredNorm();
            }

            /** @brief Integrate squared snap on one segment.
             * @param data Valid physical spline with local coefficients in ascending powers.
             * @param segment Zero-based segment index.
             * @return Segment contribution to the minimum-snap energy.
             * @note The shifted Legendre modes on [0, 1] are orthogonal with squared norms
             *       1/(2k+1). Summing their squared amplitudes avoids cancellation between cross terms.
             */
            static EIGEN_ALWAYS_INLINE double segmentEnergy(const Data &data, int segment)
            {
                const int base = segment * kCoefficientCount;
                const auto &coefficients = data.trajectory_.coefficients_;
                const double duration_s = data.time_segments_[segment];
                const double duration2 = duration_s * duration_s;
                const double duration3 = duration2 * duration_s;

                const RowVector scaled_c5 = (60.0 * duration_s) * coefficients.row(base + 5);
                const RowVector scaled_c6 = (60.0 * duration2) * coefficients.row(base + 6);
                const RowVector cubic = (42.0 * duration3) * coefficients.row(base + 7);
                const RowVector quadratic = scaled_c6 + 5.0 * cubic;
                const RowVector linear = scaled_c5 + 3.0 * scaled_c6 + 9.0 * cubic;
                const RowVector mean =
                    24.0 * coefficients.row(base + 4) + scaled_c5 + 2.0 * scaled_c6 + 5.0 * cubic;
                return duration_s * (mean.squaredNorm() + linear.squaredNorm() * (1.0 / 3.0) +
                                     quadratic.squaredNorm() * (1.0 / 5.0) + cubic.squaredNorm() * (1.0 / 7.0));
            }

            /** @brief Compute partial gradient of energy w.r.t. polynomial coefficients.
             *
             * @param data Physical spline data borrowed for this call.
             * @param[out] coefficient_partials Overwritten partial gradient ∂E/∂C, size (num_segments * 8) × DIM.
             *         Rows follow the same piece-major ascending-power order as coefficients(). Durations are held fixed.
             * @note Computes the direct partial derivative. Output resizes automatically and reuses matching storage.
             * @pre The spline is valid.
             */
            static void energyCoefficientPartials(const Data &data, CoefficientMatrix &coefficient_partials)
            {
                assert(data.trajectory_.isValid());
                coefficient_partials.setZero(data.num_segments_ * kCoefficientCount, DIM);

                for (int segment = 0; segment < data.num_segments_; ++segment)
                {
                    double duration_s = data.time_segments_[segment];
                    const double duration2 = duration_s * duration_s;
                    const double duration3 = duration2 * duration_s;
                    const double duration4 = duration3 * duration_s;
                    const double duration5 = duration4 * duration_s;
                    const double duration6 = duration5 * duration_s;
                    const double duration7 = duration6 * duration_s;

                    const RowVector c4 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 4);
                    const RowVector c5 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 5);
                    const RowVector c6 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 6);
                    const RowVector c7 = data.trajectory_.coefficients_.row(segment * kCoefficientCount + 7);

                    coefficient_partials.row(segment * kCoefficientCount + 4) =
                        1152.0 * c4 * duration_s + 2880.0 * c5 * duration2 + 5760.0 * c6 * duration3 +
                        10080.0 * c7 * duration4;

                    coefficient_partials.row(segment * kCoefficientCount + 5) =
                        2880.0 * c4 * duration2 + 9600.0 * c5 * duration3 + 21600.0 * c6 * duration4 +
                        40320.0 * c7 * duration5;

                    coefficient_partials.row(segment * kCoefficientCount + 6) =
                        5760.0 * c4 * duration3 + 21600.0 * c5 * duration4 + 51840.0 * c6 * duration5 +
                        100800.0 * c7 * duration6;

                    coefficient_partials.row(segment * kCoefficientCount + 7) =
                        10080.0 * c4 * duration4 + 40320.0 * c5 * duration5 + 100800.0 * c6 * duration6 +
                        201600.0 * c7 * duration7;
                }
            }

            /** @brief Evaluate the minimum-snap duration gradient at the left endpoint.
             * @param data Physical spline satisfying the interpolation constraints.
             * @param segment Valid segment index.
             * @return Total energy derivative with respect to this duration in seconds.
             */
            static EIGEN_ALWAYS_INLINE double segmentDurationGradient(const Data &data, int segment)
            {
                const int offset = segment * kCoefficientCount;
                const RowVector c1 = data.trajectory_.coefficients_.row(offset + 1);
                const RowVector c2 = data.trajectory_.coefficients_.row(offset + 2);
                const RowVector c3 = data.trajectory_.coefficients_.row(offset + 3);
                const RowVector c4 = data.trajectory_.coefficients_.row(offset + 4);
                const RowVector c5 = data.trajectory_.coefficients_.row(offset + 5);
                const RowVector c6 = data.trajectory_.coefficients_.row(offset + 6);
                const RowVector c7 = data.trajectory_.coefficients_.row(offset + 7);

                const double term_snap = 576.0 * c4.squaredNorm();
                const double term_cj = 1440.0 * c3.dot(c5);
                const double term_pa = 2880.0 * c2.dot(c6);
                const double term_dv = 10080.0 * c1.dot(c7);

                return -term_snap + term_cj - term_pa + term_dv;
            }

            /** @brief Write integration-by-parts terms at the two clamped endpoints.
             * @tparam Add Select accumulation or overwrite at compile time.
             * @param data Physical spline data borrowed for this call.
             * @param[in,out] start Start endpoint partials in physical coordinates.
             * @param[in,out] end End endpoint partials in physical coordinates.
             * @param weight Energy multiplier.
             * @pre The spline is valid; outputs are exclusive.
             */
            template <bool Add>
            static void computeEnergyBoundaryGradient(const Data &data, EndpointDerivatives<DIM> &start,
                                               EndpointDerivatives<DIM> &end, double weight)
            {
                // Evaluate the start-boundary terms at local time zero.
                const RowVector c4_first = data.trajectory_.coefficients_.row(4);
                const RowVector c5_first = data.trajectory_.coefficients_.row(5);
                const RowVector c6_first = data.trajectory_.coefficients_.row(6);

                detail::storeGradient<Add>(start.v, weight * (-1440.0 * c6_first.transpose()));
                detail::storeGradient<Add>(start.a, weight * (240.0 * c5_first.transpose()));
                detail::storeGradient<Add>(start.j, weight * (-48.0 * c4_first.transpose()));

                // Evaluate the end-boundary terms at the final segment's physical duration.
                int last_idx = data.num_segments_ - 1;
                double duration_s = data.time_segments_[last_idx];
                const double duration2 = duration_s * duration_s;
                const double duration3 = duration2 * duration_s;

                const RowVector c4_last = data.trajectory_.coefficients_.row(last_idx * kCoefficientCount + 4);
                const RowVector c5_last = data.trajectory_.coefficients_.row(last_idx * kCoefficientCount + 5);
                const RowVector c6_last = data.trajectory_.coefficients_.row(last_idx * kCoefficientCount + 6);
                const RowVector c7_last = data.trajectory_.coefficients_.row(last_idx * kCoefficientCount + 7);

                RowVector snap_end = 24.0 * c4_last + 120.0 * c5_last * duration_s +
                                     360.0 * c6_last * duration2 + 840.0 * c7_last * duration3;
                RowVector crackle_end =
                    120.0 * c5_last + 720.0 * c6_last * duration_s + 2520.0 * c7_last * duration2;
                RowVector pop_end = 720.0 * c6_last + 5040.0 * c7_last * duration_s;

                detail::storeGradient<Add>(end.v, weight * (2.0 * pop_end.transpose()));
                detail::storeGradient<Add>(end.a, weight * (-2.0 * crackle_end.transpose()));
                detail::storeGradient<Add>(end.j, weight * (2.0 * snap_end.transpose()));
            }

            /** @brief Assemble one knot's stationarity equation for half the integrated squared derivative.
             * @param data Physical spline data borrowed for this call.
             * @param knot Interior knot index in [1, data.num_segments_).
             * @param[out] diagonal Symmetric diagonal block of the physical energy Hessian.
             * @param[out] previous Coupling to the preceding knot.
             * @note Writes this knot's RHS to derivatives_; fixed endpoint terms move to that RHS.
             */
            EIGEN_ALWAYS_INLINE void assembleKnotSystem(const Data &data, int knot, Block &diagonal,
                                                        Block &previous)
            {
                const int end_row = data.num_segments_ * kDerivativesPerKnot;
                const auto &left = time_powers_[knot - 1];
                const auto &right = time_powers_[knot];

                // These constants are the exact unit-interval Hermite energy Gram matrix.
                diagonal(0, 0) = 25920.0 * left.h5_inv + 25920.0 * right.h5_inv;
                diagonal(1, 0) = -5400.0 * left.h4_inv + 5400.0 * right.h4_inv;
                diagonal(1, 1) = 1200.0 * left.h3_inv + 1200.0 * right.h3_inv;
                diagonal(2, 0) = 480.0 * left.h3_inv + 480.0 * right.h3_inv;
                diagonal(2, 1) = -120.0 * left.h2_inv + 120.0 * right.h2_inv;
                diagonal(2, 2) = 16.0 * left.h_inv + 16.0 * right.h_inv;
                previous(0, 0) = 24480.0 * left.h5_inv;
                previous(0, 1) = 4680.0 * left.h4_inv;
                previous(0, 2) = 360.0 * left.h3_inv;
                previous(1, 0) = -4680.0 * left.h4_inv;
                previous(1, 1) = -840.0 * left.h3_inv;
                previous(1, 2) = -60.0 * left.h2_inv;
                previous(2, 0) = 360.0 * left.h3_inv;
                previous(2, 1) = 60.0 * left.h2_inv;
                previous(2, 2) = 4.0 * left.h_inv;

                const RowVector delta_left =
                    data.spatial_points_.row(knot) - data.spatial_points_.row(knot - 1);
                const RowVector delta_right =
                    data.spatial_points_.row(knot + 1) - data.spatial_points_.row(knot);
                RowVector rhs0 = 50400.0 * left.h6_inv * delta_left + 50400.0 * right.h6_inv * delta_right;
                RowVector rhs1 = -10080.0 * left.h5_inv * delta_left + 10080.0 * right.h5_inv * delta_right;
                RowVector rhs2 = 840.0 * left.h4_inv * delta_left + 840.0 * right.h4_inv * delta_right;
                if (knot == 1)
                {
                    rhs0 -= previous(0, 0) * derivatives_.row(0) + previous(0, 1) * derivatives_.row(1) +
                            previous(0, 2) * derivatives_.row(2);
                    rhs1 -= previous(1, 0) * derivatives_.row(0) + previous(1, 1) * derivatives_.row(1) +
                            previous(1, 2) * derivatives_.row(2);
                    rhs2 -= previous(2, 0) * derivatives_.row(0) + previous(2, 1) * derivatives_.row(1) +
                            previous(2, 2) * derivatives_.row(2);
                }
                if (knot + 1 == data.num_segments_)
                {
                    rhs0 -= 24480.0 * right.h5_inv * derivatives_.row(end_row) -
                            4680.0 * right.h4_inv * derivatives_.row(end_row + 1) +
                            360.0 * right.h3_inv * derivatives_.row(end_row + 2);
                    rhs1 -= 4680.0 * right.h4_inv * derivatives_.row(end_row) -
                            840.0 * right.h3_inv * derivatives_.row(end_row + 1) +
                            60.0 * right.h2_inv * derivatives_.row(end_row + 2);
                    rhs2 -= 360.0 * right.h3_inv * derivatives_.row(end_row) -
                            60.0 * right.h2_inv * derivatives_.row(end_row + 1) +
                            4.0 * right.h_inv * derivatives_.row(end_row + 2);
                }
                derivatives_.row(knot * kDerivativesPerKnot) = rhs0;
                derivatives_.row(knot * kDerivativesPerKnot + 1) = rhs1;
                derivatives_.row(knot * kDerivativesPerKnot + 2) = rhs2;
            }

            /** @brief Interpolate physical coefficients from primal or adjoint knot derivatives.
             * @tparam Dual Use coefficient partials as derivative jumps for the adjoint polynomial.
             * @param segments Number of prepared pieces.
             * @param input Physical waypoints for the primal or ascending coefficient partials for the adjoint.
             * @param[out] coefficients Pre-sized piece-major coefficients in local seconds.
             */
            template <bool Dual>
            void writeCoefficients(int segments, const CoefficientMatrix &input,
                                   CoefficientMatrix &coefficients) const
            {
                const auto &knots = Dual ? adjoint_ : derivatives_;
                for (int segment = 0; segment < segments; ++segment)
                {
                    const auto &powers = time_powers_[segment];
                    const int coefficient_row = segment * kCoefficientCount;
                    const int left_row = segment * kDerivativesPerKnot;
                    const int right_row = left_row + kDerivativesPerKnot;
                    RowVector position;

                    RowVector velocity = knots.row(left_row);
                    RowVector acceleration = knots.row(left_row + 1);
                    RowVector jerk = knots.row(left_row + 2);
                    const RowVector end_velocity = knots.row(right_row);
                    const RowVector end_acceleration = knots.row(right_row + 1);
                    const RowVector end_jerk = knots.row(right_row + 2);

                    RowVector displacement;
                    if constexpr (Dual)
                    {
                        // The adjoint ends at zero position. Its left derivatives jump by
                        // (-1)^k * g[k] / k! in derivative order Degree - k.
                        position = (-1.0 / 5040.0) * input.row(coefficient_row + 7);
                        velocity += (1.0 / 720.0) * input.row(coefficient_row + 6);
                        acceleration -= (1.0 / 120.0) * input.row(coefficient_row + 5);
                        jerk += (1.0 / 24.0) * input.row(coefficient_row + 4);
                        displacement = -position;
                    }
                    else
                    {
                        position = input.row(segment);
                        displacement = input.row(segment + 1) - position;
                    }

                    const RowVector quadratic = 0.5 * acceleration;
                    const RowVector cubic = (1.0 / 6.0) * jerk;
                    const double duration2 = powers.h * powers.h;
                    const double duration3 = duration2 * powers.h;

                    // Scale endpoint residuals to the unit interval; shared powers stay outside the map.
                    const RowVector scaled_acceleration = duration2 * acceleration;
                    const RowVector scaled_jerk = duration3 * jerk;
                    const RowVector position_residual = displacement - powers.h * velocity -
                                                        0.5 * scaled_acceleration - (1.0 / 6.0) * scaled_jerk;
                    const RowVector velocity_residual =
                        powers.h * (end_velocity - velocity) - scaled_acceleration - 0.5 * scaled_jerk;
                    const RowVector acceleration_residual =
                        duration2 * (end_acceleration - acceleration) - scaled_jerk;
                    const RowVector jerk_residual = duration3 * (end_jerk - jerk);

                    // Four explicit Hermite rows determine the high coefficients in physical time.
                    const RowVector quartic = (35.0 * position_residual - 15.0 * velocity_residual +
                                               2.5 * acceleration_residual - (1.0 / 6.0) * jerk_residual) *
                                              powers.h4_inv;
                    const RowVector quintic = (-84.0 * position_residual + 39.0 * velocity_residual -
                                               7.0 * acceleration_residual + 0.5 * jerk_residual) *
                                              powers.h5_inv;
                    const RowVector sextic = (70.0 * position_residual - 34.0 * velocity_residual +
                                              6.5 * acceleration_residual - 0.5 * jerk_residual) *
                                             powers.h6_inv;
                    const RowVector septic = (-20.0 * position_residual + 10.0 * velocity_residual -
                                              2.0 * acceleration_residual + (1.0 / 6.0) * jerk_residual) *
                                             powers.h7_inv;

                    // Publish together, after all source rows and duration powers have been read.
                    coefficients.row(coefficient_row) = position;
                    coefficients.row(coefficient_row + 1) = velocity;
                    coefficients.row(coefficient_row + 2) = quadratic;
                    coefficients.row(coefficient_row + 3) = cubic;
                    coefficients.row(coefficient_row + 4) = quartic;
                    coefficients.row(coefficient_row + 5) = quintic;
                    coefficients.row(coefficient_row + 6) = sextic;
                    coefficients.row(coefficient_row + 7) = septic;
                }
            }

            /** @brief Map coefficient partials to knot seeds with the transpose Hermite map.
             * @tparam Dual Defer endpoint forces to the reconstructed adjoint polynomial.
             * @param data Physical spline corresponding to the cached factors.
             * @param coefficient_partials Ascending physical coefficient partials.
             * @param[in,out] gradient Receives the direct contributions to the physical gradients.
             */
            template <bool Dual>
            void pullbackCoefficients(const Data &data, const CoefficientMatrix &coefficient_partials,
                                      Gradients &gradient)
            {
                for (int segment = 0; segment < data.num_segments_; ++segment)
                {
                    const auto &powers = time_powers_[segment];
                    const int coefficient_row = segment * kCoefficientCount;
                    const int left_row = segment * kDerivativesPerKnot;
                    const int right_row = left_row + kDerivativesPerKnot;

                    // Normalize the four high-order seeds once in velocity units.
                    const double duration2 = powers.h * powers.h;
                    const RowVector g4 = powers.h3_inv * coefficient_partials.row(coefficient_row + 4);
                    const RowVector g5 = powers.h4_inv * coefficient_partials.row(coefficient_row + 5);
                    const RowVector g6 = powers.h5_inv * coefficient_partials.row(coefficient_row + 6);
                    const RowVector g7 = powers.h6_inv * coefficient_partials.row(coefficient_row + 7);
                    const RowVector grad_v_left = -20.0 * g4 + 45.0 * g5 - 36.0 * g6 + 10.0 * g7;
                    const RowVector grad_a_left = powers.h * (-5.0 * g4 + 10.0 * g5 - 7.5 * g6 + 2.0 * g7);
                    const RowVector grad_j_left =
                        duration2 * (-(2.0 / 3.0) * g4 + g5 - (2.0 / 3.0) * g6 + (1.0 / 6.0) * g7);
                    const RowVector grad_v_right = -15.0 * g4 + 39.0 * g5 - 34.0 * g6 + 10.0 * g7;
                    const RowVector grad_a_right = powers.h * (2.5 * g4 - 7.0 * g5 + 6.5 * g6 - 2.0 * g7);
                    const RowVector grad_j_right =
                        duration2 * (-(1.0 / 6.0) * g4 + 0.5 * g5 - 0.5 * g6 + (1.0 / 6.0) * g7);

                    adjoint_.row(left_row) += grad_v_left + coefficient_partials.row(coefficient_row + 1);
                    adjoint_.row(right_row) = grad_v_right;
                    adjoint_.row(left_row + 1) +=
                        grad_a_left + 0.5 * coefficient_partials.row(coefficient_row + 2);
                    adjoint_.row(right_row + 1) = grad_a_right;
                    adjoint_.row(left_row + 2) +=
                        grad_j_left + (1.0 / 6.0) * coefficient_partials.row(coefficient_row + 3);
                    adjoint_.row(right_row + 2) = grad_j_right;

                    if constexpr (Dual)
                    {
                        gradient.waypoints.row(segment) = coefficient_partials.row(coefficient_row);
                        continue;
                    }

                    // Use the knot states already obtained by the forward solve.
                    const auto right_velocity = derivatives_.row(right_row);
                    const auto right_acceleration = derivatives_.row(right_row + 1);
                    const auto right_jerk = derivatives_.row(right_row + 2);

                    const RowVector point_partial =
                        powers.h_inv * (35.0 * g4 - 84.0 * g5 + 70.0 * g6 - 20.0 * g7);
                    gradient.addWaypoint(segment, coefficient_partials.row(coefficient_row) - point_partial);
                    gradient.waypoints.row(segment + 1) = point_partial;

                    // At a fixed endpoint state, the coefficient response cancels the time drift.
                    const RowVector right_snap =
                        data.trajectory_.template rightKnotDerivative<kMinDerivativeOrder>(segment, powers.h);
                    const RowVector time_partials = point_partial.cwiseProduct(right_velocity) +
                                                    grad_v_right.cwiseProduct(right_acceleration) +
                                                    grad_a_right.cwiseProduct(right_jerk) +
                                                    grad_j_right.cwiseProduct(right_snap);
                    gradient.durations(segment) -= time_partials.sum();
                }

                if constexpr (Dual)
                {
                    // The high-order adjoint derivatives carry all other boundary forces.
                    gradient.waypoints.row(data.num_segments_).setZero();
                    gradient.boundary.start.v = coefficient_partials.row(1).transpose();
                    gradient.boundary.start.a = 0.5 * coefficient_partials.row(2).transpose();
                    gradient.boundary.start.j = (1.0 / 6.0) * coefficient_partials.row(3).transpose();
                }
                else
                {
                    const int end_row = data.num_segments_ * kDerivativesPerKnot;
                    gradient.boundary.start.v = adjoint_.row(0).transpose();
                    gradient.boundary.end.v = adjoint_.row(end_row).transpose();
                    gradient.boundary.start.a = adjoint_.row(1).transpose();
                    gradient.boundary.end.a = adjoint_.row(end_row + 1).transpose();
                    gradient.boundary.start.j = adjoint_.row(2).transpose();
                    gradient.boundary.end.j = adjoint_.row(end_row + 2).transpose();
                }
            }

            /** @brief Upper half of the local power series determined by both endpoint states. */
            struct HighCoefficients
            {
                RowVector c4;
                RowVector c5;
                RowVector c6;
                RowVector c7;
            };

            /** @brief Map endpoint derivatives to high-order Hermite coefficients with both positions fixed at zero.
             * @param segment Piece index. The adjoint buffer holds the endpoint derivatives or their corrections.
             * @return High-order coefficients in local physical seconds for refinement or the adjoint.
             * @note Scale endpoint derivatives to velocity units before applying the unit-interval Hermite map.
             */
            EIGEN_ALWAYS_INLINE HighCoefficients zeroPositionHermite(int segment) const
            {
                const auto &powers = time_powers_[segment];
                const int left_row = segment * kDerivativesPerKnot;
                const int right_row = left_row + kDerivativesPerKnot;
                const double duration2 = powers.h * powers.h;
                const RowVector adjoint_v_left = adjoint_.row(left_row);
                const RowVector adjoint_v_right = adjoint_.row(right_row);
                const RowVector scaled_a_left = powers.h * adjoint_.row(left_row + 1);
                const RowVector scaled_a_right = powers.h * adjoint_.row(right_row + 1);
                const RowVector scaled_j_left = duration2 * adjoint_.row(left_row + 2);
                const RowVector scaled_j_right = duration2 * adjoint_.row(right_row + 2);
                HighCoefficients high;
                high.c4 = powers.h3_inv *
                          (-20.0 * adjoint_v_left - 15.0 * adjoint_v_right - 5.0 * scaled_a_left +
                           2.5 * scaled_a_right - (2.0 / 3.0) * scaled_j_left - (1.0 / 6.0) * scaled_j_right);
                high.c5 =
                    powers.h4_inv * (45.0 * adjoint_v_left + 39.0 * adjoint_v_right + 10.0 * scaled_a_left -
                                     7.0 * scaled_a_right + scaled_j_left + 0.5 * scaled_j_right);
                high.c6 =
                    powers.h5_inv * (-36.0 * adjoint_v_left - 34.0 * adjoint_v_right - 7.5 * scaled_a_left +
                                     6.5 * scaled_a_right - (2.0 / 3.0) * scaled_j_left - 0.5 * scaled_j_right);
                high.c7 = powers.h6_inv *
                          (10.0 * adjoint_v_left + 10.0 * adjoint_v_right + 2.0 * scaled_a_left -
                           2.0 * scaled_a_right + (1.0 / 6.0) * scaled_j_left + (1.0 / 6.0) * scaled_j_right);

                return high;
            }

            /** @brief Subtract the knot equation using the high-order derivative jumps across the knot.
             * @param knot Interior knot index.
             * @param left Local physical-time coefficients of the preceding piece.
             * @param right Local physical-time coefficients of the following piece.
             * @param[in,out] residual Knot right-hand side. Integration by parts gives the alternating signs.
             */
            void addContinuityResidual(int knot, const HighCoefficients &left, const HighCoefficients &right,
                                       CoefficientMatrix &residual) const
            {
                const int row = knot * kDerivativesPerKnot;
                const double duration_s = time_powers_[knot - 1].h;
                const RowVector delta6 = 720.0 * (right.c6 - left.c6);
                const RowVector delta5 = 120.0 * (right.c5 - left.c5);
                const RowVector delta4 = 24.0 * (right.c4 - left.c4);
                const RowVector sixth = 720.0 * left.c6;
                const RowVector seventh = 5040.0 * left.c7;

                residual.row(row) += delta6 - duration_s * seventh;
                residual.row(row + 1) += duration_s * (sixth + (0.5 * duration_s) * seventh) - delta5;
                residual.row(row + 2) +=
                    delta4 -
                    duration_s * (120.0 * left.c5 + duration_s * (0.5 * sixth + (duration_s / 6.0) * seventh));
            }

            /** @brief Read the high coefficients used in the knot continuity equations.
             * @param coefficients Physical coefficients of the primal or adjoint polynomial.
             * @param segment Zero-based piece index.
             * @return Local powers from the energy derivative order through the degree.
             */
            static HighCoefficients highAt(const CoefficientMatrix &coefficients, int segment)
            {
                const int base = segment * kCoefficientCount;
                return {coefficients.row(base + 4), coefficients.row(base + 5), coefficients.row(base + 6),
                        coefficients.row(base + 7)};
            }

            /** @brief Add the zero-position Hermite correction for one segment.
             * @param segment Source segment index.
             * @param[in,out] coefficients Physical polynomial rows being refined.
             */
            void addCorrection(int segment, CoefficientMatrix &coefficients) const
            {
                const auto high = zeroPositionHermite(segment);
                const int base = segment * kCoefficientCount;
                const int row = segment * kDerivativesPerKnot;
                coefficients.row(base + 1) += adjoint_.row(row);
                coefficients.row(base + 2) += 0.5 * adjoint_.row(row + 1);
                coefficients.row(base + 3) += (1.0 / 6.0) * adjoint_.row(row + 2);
                coefficients.row(base + 4) += high.c4;
                coefficients.row(base + 5) += high.c5;
                coefficients.row(base + 6) += high.c6;
                coefficients.row(base + 7) += high.c7;
            }

            /** @brief Contract the adjoint polynomial with the physical endpoint variations.
             * @tparam Dual Use the refined polynomial with prescribed jumps, including the local Hermite terms.
             * @param data Physical spline satisfying the interpolation conditions.
             * @param[in,out] gradient Receives point, duration and clamped derivative contributions.
             * @note The bilinear endpoint form is constant along a piece. Contracting at the left
             *       endpoint avoids translating the primal and adjoint polynomials to the right.
             */
            template <bool Dual>
            void accumulateAdjoint(const Data &data, Gradients &gradient) const
            {
                for (int segment = 0; segment < data.num_segments_; ++segment)
                {
                    const auto &powers = time_powers_[segment];
                    const int coefficient_row = segment * kCoefficientCount;
                    HighCoefficients high;
                    RowVector adjoint_v_left;
                    RowVector adjoint_a_left;
                    RowVector adjoint_j_left;
                    if constexpr (Dual)
                    {
                        high = highAt(adjoint_coefficients_, segment);
                        adjoint_v_left = adjoint_coefficients_.row(coefficient_row + 1);
                        adjoint_a_left = 2.0 * adjoint_coefficients_.row(coefficient_row + 2);
                        adjoint_j_left = 6.0 * adjoint_coefficients_.row(coefficient_row + 3);
                    }
                    else
                    {
                        high = zeroPositionHermite(segment);
                        const int left_row = segment * kDerivativesPerKnot;
                        adjoint_v_left = adjoint_.row(left_row);
                        adjoint_a_left = adjoint_.row(left_row + 1);
                        adjoint_j_left = adjoint_.row(left_row + 2);
                    }

                    // Endpoint forces use physical derivatives of the adjoint polynomial.
                    const RowVector adjoint_snap = 24.0 * high.c4;
                    const RowVector adjoint_crackle = 120.0 * high.c5;
                    const RowVector adjoint_pop = 720.0 * high.c6;
                    const RowVector adjoint_seventh = 5040.0 * high.c7;
                    gradient.addWaypoint(segment, -adjoint_seventh);
                    gradient.addWaypoint(segment + 1, adjoint_seventh);

                    // The polarized Hamiltonian contracts matching physical derivatives.
                    const RowVector velocity = data.trajectory_.coefficients_.row(coefficient_row + 1);
                    const RowVector acceleration =
                        2.0 * data.trajectory_.coefficients_.row(coefficient_row + 2);
                    const RowVector jerk = 6.0 * data.trajectory_.coefficients_.row(coefficient_row + 3);
                    const RowVector snap = 24.0 * data.trajectory_.coefficients_.row(coefficient_row + 4);
                    const RowVector crackle = 120.0 * data.trajectory_.coefficients_.row(coefficient_row + 5);
                    const RowVector pop = 720.0 * data.trajectory_.coefficients_.row(coefficient_row + 6);
                    const RowVector seventh = 5040.0 * data.trajectory_.coefficients_.row(coefficient_row + 7);
                    const RowVector time_partials =
                        snap.cwiseProduct(adjoint_snap) - adjoint_v_left.cwiseProduct(seventh) -
                        velocity.cwiseProduct(adjoint_seventh) + adjoint_a_left.cwiseProduct(pop) +
                        acceleration.cwiseProduct(adjoint_pop) - adjoint_j_left.cwiseProduct(crackle) -
                        jerk.cwiseProduct(adjoint_crackle);
                    gradient.durations(segment) += time_partials.sum();

                    // Only clamped endpoints contribute boundary derivative corrections.
                    if (segment == 0)
                    {
                        gradient.boundary.start.v += adjoint_pop.transpose();
                        gradient.boundary.start.a -= adjoint_crackle.transpose();
                        gradient.boundary.start.j += adjoint_snap.transpose();
                    }
                    if (segment + 1 == data.num_segments_)
                    {
                        const RowVector end_v = powers.h * adjoint_seventh + adjoint_pop;
                        const RowVector end_a =
                            ((2520.0 * powers.h) * high.c7 + adjoint_pop) * powers.h + adjoint_crackle;
                        const RowVector end_j =
                            (((840.0 * powers.h) * high.c7 + 360.0 * high.c6) * powers.h + adjoint_crackle) *
                                powers.h +
                            adjoint_snap;
                        gradient.boundary.end.v -= end_v.transpose();
                        gradient.boundary.end.a += end_a.transpose();
                        gradient.boundary.end.j -= end_j.transpose();
                    }
                }
            }
        };

        /** @brief Block solve shared by minimum-jerk and minimum-snap interpolation.
         * @tparam DIM Spatial dimension. Each coordinate uses the same factors.
         * @tparam Degree Five or seven. The cubic specialization uses scalar elimination.
         * @note Only the solve schedule and cache lifetime are shared. KnotEquations supplies
         *       the degree-specific matrix, Hermite coefficients, energy and endpoint forces.
         */
        template <int DIM, int Degree>
        class SplineKernel
        {
        public:
            using Equations = KnotEquations<DIM, Degree>;
            using Data = SplineData<DIM, Degree>;
            using Gradients = SplineGradients<DIM>;
            using CoefficientMatrix = typename Data::CoefficientMatrix;
            static constexpr int kWaypointGradientScale = Equations::kWaypointGradientScale;

            /** @brief Refresh cached factors and write prepared polynomial coefficients.
             * @param[in,out] data Owned physical state borrowed only for this call; polynomial storage is prepared.
             * @return False on factorization failure; the public spline owns invalidation and publication.
             */
            bool update(Data &data)
            {
                // Invalidate the cache before modifying any of its factors.
                const KnotSolve previous_strategy = strategy_;
                const int unchanged =
                    factors_ready_ ? matchingPrefix(data.time_segments_, equations_.time_powers_) : 0;
                factors_ready_ = false;
                prepareWorkspace(data);
                if (unchanged < data.num_segments_)
                {
                    precomputeTimePowers(data, unchanged);
                }

                auto &coefficients = data.trajectory_.coefficients_;
                if (strategy_ == KnotSolve::Scaled)
                {
                    const bool reuse = unchanged == data.num_segments_;
                    factors_ready_ = scaled_system_.build(data, coefficients, reuse);
                    return factors_ready_;
                }

                // A strategy change invalidates the prefix, including its equilibration.
                const int first_changed_knot = strategy_ == previous_strategy ? std::max(1, unchanged) : 1;
                forwardSubstitute<true>(data, 1, first_changed_knot);
                if (!forwardSubstitute<false>(data, first_changed_knot, data.num_segments_))
                {
                    return false;
                }
                detail::backSubstitute<kDerivativesPerKnot>(factors_, data.num_segments_,
                                                            equations_.derivatives_);

                // Only a complete solve can publish reusable factors.
                factors_ready_ = true;
                equations_.template writeCoefficients<false>(data.num_segments_, data.spatial_points_,
                                                             coefficients);
                if (strategy_ == KnotSolve::Refined)
                {
                    refineCoefficients(data.num_segments_, coefficients);
                }
                return true;
            }

            /** @brief Propagate local coefficient partials back to physical knot variables.
             *
             * @param data Physical spline data borrowed for this call.
             * @param coefficient_partials Input partial gradient ∂L/∂C, size (N * kCoefficientCount) × DIM.
             * @param[in,out] grads Prepared gradients initialized with independent duration partials.
             * @pre Input partials are finite and match the constructed spline; no input scan is performed.
             * @note Reuses the cached factorization with the same numerical strategy as construction.
             * @pre The spline is valid.
             */
            void backward(const Data &data, const CoefficientMatrix &coefficient_partials, Gradients &grads)
            {
                if (strategy_ == KnotSolve::Scaled)
                {
                    scaled_system_.backward(data, coefficient_partials, grads);
                    return;
                }

                // Each segment initializes the next knot's derivative seeds.
                equations_.adjoint_.template topRows<kDerivativesPerKnot>().setZero();
                if (strategy_ == KnotSolve::Refined)
                {
                    equations_.template pullbackCoefficients<true>(data, coefficient_partials, grads);
                    solveAdjoint(data.num_segments_);

                    // Reconstruct the full adjoint before taking endpoint differences.
                    auto &dual = equations_.adjoint_coefficients_;
                    equations_.template writeCoefficients<true>(data.num_segments_, coefficient_partials, dual);
                    refineCoefficients(data.num_segments_, dual, &coefficient_partials);
                    equations_.template accumulateAdjoint<true>(data, grads);
                    return;
                }

                equations_.template pullbackCoefficients<false>(data, coefficient_partials, grads);
                if (data.num_segments_ > 1)
                {
                    solveAdjoint(data.num_segments_);
                    equations_.template accumulateAdjoint<false>(data, grads);
                }
            }

        private:
            using Factor = typename Equations::Factor;
            using Block = typename Factor::Block;
            static constexpr int kCoefficientCount = Degree + 1;
            static constexpr int kDerivativesPerKnot = Equations::kDerivativesPerKnot;

            Equations equations_;
            std::vector<Factor> factors_;
            ScaledKnotSystem<Degree> scaled_system_;
            KnotSolve strategy_ = KnotSolve::Direct;
            bool factors_ready_ = false;

            /** @brief Reuse topology-dependent storage and refresh the clamped endpoint derivatives.
             * @param data Physical spline data borrowed for this call.
             * @note Requires validated input. Same-topology updates skip all cache resizing;
             *       the first adjoint reuses storage prepared during construction.
             */
            void prepareWorkspace(const Data &data)
            {
                const int end_row = data.num_segments_ * kDerivativesPerKnot;
                if (equations_.time_powers_.size() != data.time_segments_.size())
                {
                    resizeWorkspace(data);
                }

                // Boundary values change independently of the segment count.
                auto &derivatives = equations_.derivatives_;
                derivatives.row(0) = data.boundary_.start.v.transpose();
                derivatives.row(end_row) = data.boundary_.end.v.transpose();
                derivatives.row(1) = data.boundary_.start.a.transpose();
                derivatives.row(end_row + 1) = data.boundary_.end.a.transpose();
                if constexpr (Degree == 7)
                {
                    derivatives.row(2) = data.boundary_.start.j.transpose();
                    derivatives.row(end_row + 2) = data.boundary_.end.j.transpose();
                }
            }

            /** @brief Resize primal, adjoint and factor caches after a segment-count change.
             * @param data Physical spline data borrowed for this call.
             * @note Duration-cache size records the prepared topology and is committed last.
             *       Allocation order is preserved; same-topology updates skip this function.
             */
            void resizeWorkspace(const Data &data)
            {
                equations_.adjoint_.resize((data.num_segments_ + 1) * kDerivativesPerKnot, DIM);
                equations_.adjoint_coefficients_.resize(data.num_segments_ * kCoefficientCount, DIM);
                scaled_system_.reserve(data.num_segments_);
                equations_.derivatives_.resize((data.num_segments_ + 1) * kDerivativesPerKnot, DIM);
                factors_.resize(data.num_segments_ - 1);
                equations_.time_powers_.resize(data.num_segments_);
            }

            /** @brief Cache reciprocal duration powers used by assembly, Hermite maps and adjoints.
             * @param data Physical spline data borrowed for this call.
             * @param unchanged Length of the leading run whose cached powers are valid.
             */
            void precomputeTimePowers(const Data &data, int unchanged)
            {
                double shortest_s = data.time_segments_.front();
                double longest_s = shortest_s;
                for (int segment = 1; segment < unchanged; ++segment)
                {
                    shortest_s = std::min(shortest_s, data.time_segments_[segment]);
                    longest_s = std::max(longest_s, data.time_segments_[segment]);
                }
                for (int segment = unchanged; segment < data.num_segments_; ++segment)
                {
                    auto &powers = equations_.time_powers_[segment];
                    powers.h = data.time_segments_[segment];
                    shortest_s = std::min(shortest_s, powers.h);
                    longest_s = std::max(longest_s, powers.h);
                    powers.h_inv = 1.0 / powers.h;
                    powers.h2_inv = powers.h_inv * powers.h_inv;
                    powers.h3_inv = powers.h2_inv * powers.h_inv;
                    powers.h4_inv = powers.h3_inv * powers.h_inv;
                    powers.h5_inv = powers.h4_inv * powers.h_inv;
                    if constexpr (Degree == 7)
                    {
                        powers.h6_inv = powers.h5_inv * powers.h_inv;
                        powers.h7_inv = powers.h6_inv * powers.h_inv;
                    }
                }
                strategy_ = detail::selectKnotSolve<Degree, kWaypointGradientScale>(data.time_segments_,
                                                                                    shortest_s, longest_s);
            }

            /** @brief Assemble and forward-substitute a contiguous range of interior knots.
             * @tparam Reuse Skip elimination on the unchanged prefix only.
             * @param data Physical spline data borrowed for this call.
             * @param first First interior knot to process.
             * @param limit Exclusive end knot. An empty range leaves the workspace unchanged.
             * @return False on a nonpositive or nonfinite pivot. Cached factors always succeed.
             * @note Forward substitution is fused with assembly to avoid a separate RHS sweep.
             */
            template <bool Reuse>
            bool forwardSubstitute(const Data &data, int first, int limit)
            {
                for (int knot = first; knot < limit; ++knot)
                {
                    Block diagonal;
                    Block previous;
                    equations_.assembleKnotSystem(data, knot, diagonal, previous);
                    auto &factor = factors_[knot - 1];

                    if constexpr (!Reuse)
                    {
                        const Factor *prior = knot > 1 ? &factors_[knot - 2] : nullptr;
                        const bool success = strategy_ == KnotSolve::Refined
                                                 ? factorizeEquilibrated(diagonal, previous, prior, factor)
                                                 : factor.factorize(diagonal, previous, prior);
                        if (!success)
                        {
                            return false;
                        }
                    }
                    factor.forward(equations_.derivatives_, knot * kDerivativesPerKnot);
                }
                return true;
            }

            /** @brief Solve for free knot adjoints with zero clamped corrections.
             * @param segments Number of pieces in the cached factorization.
             */
            void solveAdjoint(int segments)
            {
                equations_.adjoint_.template topRows<kDerivativesPerKnot>().setZero();
                equations_.adjoint_.template bottomRows<kDerivativesPerKnot>().setZero();
                detail::solveWithFactors<kDerivativesPerKnot>(factors_, segments, equations_.adjoint_);
            }

            /** @brief Correct the derivative jumps while preserving both endpoint states of the full spline.
             * @param segments Number of prepared pieces.
             * @param[in,out] coefficients Primal or adjoint polynomial to refine in place.
             * @param seeds Optional coefficient partials prescribing adjoint jumps. Primal jumps are zero.
             * @note The adjoint workspace holds one correction at a time. Only the polynomial accumulates them.
             *       Keep the two correction sweeps out of the direct solve and its callers.
             */
            EIGEN_DONT_INLINE void refineCoefficients(int segments, CoefficientMatrix &coefficients,
                                                      const CoefficientMatrix *seeds = nullptr)
            {
                auto &residual = equations_.adjoint_;
                for (int pass = 0; pass < kCorrectionPasses; ++pass)
                {
                    residual.setZero();
                    for (int knot = 1; knot < segments; ++knot)
                    {
                        if (seeds != nullptr)
                        {
                            const int row = knot * kDerivativesPerKnot;
                            const int base = knot * kCoefficientCount;
                            residual.row(row) = seeds->row(base + 1);
                            residual.row(row + 1) = 0.5 * seeds->row(base + 2);
                            if constexpr (Degree == 7)
                            {
                                residual.row(row + 2) = (1.0 / 6.0) * seeds->row(base + 3);
                            }
                        }
                        const auto left = Equations::highAt(coefficients, knot - 1);
                        const auto right = Equations::highAt(coefficients, knot);
                        equations_.addContinuityResidual(knot, left, right, residual);
                    }
                    detail::solveWithFactors<kDerivativesPerKnot>(factors_, segments, residual);

                    for (int segment = 0; segment < segments; ++segment)
                    {
                        equations_.addCorrection(segment, coefficients);
                    }
                }
            }
        };

    } // namespace detail

    /** @brief Minimum-derivative interpolation with a shared interface and specialized O(N) kernels.
     * @tparam DIM Positive spatial dimension.
     * @tparam DEGREE Polynomial degree: 3 (acceleration), 5 (jerk), or 7 (snap).
     * @note Minimize the squared order-(DEGREE+1)/2 physical derivative integral with fixed waypoint
     *       positions and endpoint derivatives of orders 1 through (DEGREE-1)/2. Coordinates
     *       are caller-defined; durations use seconds. Polynomial coefficients and knots
     *       have one owner. Updates and backward() require exclusive access; const energy
     *       and polynomial queries may run concurrently on an unchanged valid object.
     *       Copies own independent data. Moving invalidates borrowed views and the source polynomial.
     *       Initialize and reuse default-constructed objects with update(); numerical failure invalidates the polynomial.
     *       Supply finite waypoints, boundary data and start time, positive finite durations or strictly
     *       increasing finite knots, N >= 1, N+1 waypoint rows, and N*kCoefficientCount within int range.
     *       Energy and adjoint queries require successful construction and return plain values or void.
     *       Overwritten gradient outputs resize automatically and reuse matching storage.
     *       Adjoint inputs must be finite with N*kCoefficientCount coefficient rows and N time partials.
     *       Construction checks shape and knot progression. Callers validate physical inputs and
     *       guarantee a representable working range. Coefficients, energy and gradients are not
     *       rescanned for overflow. The usual block solves reuse factors up to the first changed duration.
     *       Quintic and septic kernels refine both solves for disparate durations. Larger spreads
     *       use pivoted normalized interpolation and reuse factors for identical durations.
     *       The band is reserved with the other workspaces and populated only for the pivoted solve.
     *       Refinement reduces cancellation but cannot recover information lost to input rounding.
     */
    template <int DIM, int DEGREE>
    class SplineND
    {
    public:
        static_assert(DEGREE == 3 || DEGREE == 5 || DEGREE == 7, "Spline degree must be 3, 5, or 7");
        using Vector = Eigen::Matrix<double, DIM, 1>;
        using RowVector = Eigen::Matrix<double, 1, DIM>;
        static constexpr int kMatrixOptions = (DIM == 1) ? Eigen::ColMajor : Eigen::RowMajor;
        using CoefficientMatrix = Eigen::Matrix<double, Eigen::Dynamic, DIM, kMatrixOptions>;
        using WaypointMatrix = CoefficientMatrix;

        static constexpr int kDimension = DIM;
        static constexpr int kDegree = DEGREE;
        static constexpr int kCoefficientCount = DEGREE + 1;
        static constexpr int kMinDerivativeOrder = (DEGREE + 1) / 2;

        static constexpr int kBoundaryDerivativeOrder = kMinDerivativeOrder - 1;
        using Boundary = BoundaryConditions<DIM>;

        /** @brief 清除不参与当前次数插值的导数。
         * @param boundary 物理端点导数。
         * @return 独立的规范化边界。
         */
        static Boundary canonicalBoundary(Boundary boundary) noexcept
        {
            if constexpr (kBoundaryDerivativeOrder < 3)
            {
                boundary.start.j.setZero();
                boundary.end.j.setZero();
            }
            if constexpr (kBoundaryDerivativeOrder < 2)
            {
                boundary.start.a.setZero();
                boundary.end.a.setZero();
            }
            return boundary;
        }

        /** @brief 只校验当前次数实际约束的端点导数。
         * @param boundary 物理端点导数。
         * @return 有效分量有限时成功，否则报告输入错误。
         */
        static Status validateBoundary(const Boundary &boundary) noexcept
        {
            const auto finite = [](const EndpointDerivatives<DIM> &end)
            {
                return detail::allFinite(end.v) &&
                       (kBoundaryDerivativeOrder < 2 || detail::allFinite(end.a)) &&
                       (kBoundaryDerivativeOrder < 3 || detail::allFinite(end.j));
            };
            if (!finite(boundary.start) || !finite(boundary.end))
            {
                return {ErrorCode::InvalidInput, "Nonfinite clamped derivative"};
            }
            return {};
        }

        /** @brief 精确检查有效端点导数是否全零。
         * @param boundary 物理端点导数。
         * @return 两端均静止时为真。
         */
        static bool hasStationaryBoundary(const Boundary &boundary) noexcept
        {
            const Boundary active = canonicalBoundary(boundary);
            const auto stationary = [](const EndpointDerivatives<DIM> &end)
            {
                return (end.v.array() == 0).all() && (end.a.array() == 0).all() && (end.j.array() == 0).all();
            };
            return stationary(active.start) && stationary(active.end);
        }

        /** @brief 预检当前次数使用的时长逆幂，不保证其他运算的数值范围。
         * @param duration_s 正段时长（秒）。
         * @return 所需逆幂均有限非零时成功，非法时长或幂溢出时失败。
         */
        static Status validateDuration(double duration_s) noexcept
        {
            if (!(duration_s > 0) || !std::isfinite(duration_s))
            {
                return {ErrorCode::InvalidInput, "Expected finite positive duration"};
            }
            const double inverse = 1.0 / duration_s;
            double power = inverse;
            for (int order = 2; order <= kDegree; ++order)
            {
                power *= inverse;
            }
            if (!std::isfinite(power) || power == 0)
            {
                return {ErrorCode::NumericalFailure, "Unrepresentable reciprocal time powers"};
            }
            return {};
        }

        using Polynomial = PPolyND<DIM, kCoefficientCount>;

        using Gradients = SplineGradients<DIM>;

    private:
        template <class, class>
        friend class SplineOptimizer;
        using Data = detail::SplineData<DIM, DEGREE>;
        using Kernel = detail::SplineKernel<DIM, DEGREE>;
        using Equations = typename Kernel::Equations;
        Data data_;
        Kernel kernel_;

    public:
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        /** @brief Construct an empty, invalid spline with independent storage. */
        SplineND() = default;

        /** @brief Replace interpolation data using caller-validated trajectory breakpoints.
         * @param breakpoints Seconds on the trajectory time axis.
         * @param waypoints Physical waypoint rows.
         * @param boundary Clamped physical endpoint derivatives in the caller's frame.
         * @pre The caller guarantees finite input values. The spline checks topology and time progression.
         * @note Copies inputs, reuses fixed-topology storage and invalidates all borrowed views.
         * @return Success, or a state/resource/numerical failure; input validity is a precondition.
         */
        Status updateFromBreakpoints(const std::vector<double> &breakpoints, const WaypointMatrix &waypoints,
                                     const BoundaryConditions<DIM> &boundary = BoundaryConditions<DIM>())
        {
            if (breakpoints.size() < 2)
            {
                invalidate();
                return {ErrorCode::InvalidInput, "Expected at least two breakpoints"};
            }
            detail::durationsFromKnots(breakpoints, data_.time_segments_, data_.start_time_);
            return update(data_.time_segments_, waypoints, data_.start_time_, boundary);
        }

        /** @brief Replace interpolation data using positive durations and a common time origin.
         * @param time_segments Durations in seconds.
         * @param spatial_points Physical waypoint rows.
         * @param start_time Origin on the caller's trajectory time axis, in seconds.
         * @param boundary Clamped physical endpoint derivatives in the caller's frame.
         * @pre The caller guarantees finite input values. The spline checks topology and time progression.
         * @note Copies inputs, reuses fixed-topology storage and invalidates all borrowed views.
         *       Numeric construction failures invalidate the polynomial but retain storage for retry.
         * @return Success, or a state/resource/numerical failure; input validity is a precondition.
         */
        Status update(const std::vector<double> &time_segments, const WaypointMatrix &spatial_points,
                      double start_time, const BoundaryConditions<DIM> &boundary = BoundaryConditions<DIM>())
        {
            if (time_segments.empty() ||
                time_segments.size() >
                    static_cast<std::size_t>(std::numeric_limits<int>::max() / kCoefficientCount))
            {
                invalidate();
                return {ErrorCode::InvalidInput, "Invalid segment count"};
            }
            if (spatial_points.rows() != static_cast<Eigen::Index>(time_segments.size()) + 1)
            {
                invalidate();
                return {ErrorCode::DimensionMismatch, "Expected one waypoint per knot"};
            }

            if (const auto status = validateBoundary(boundary); !status)
            {
                invalidate();
                return status;
            }

            // Own the trial data so later adjoints do not depend on the input lifetime.
            data_.time_segments_ = time_segments;
            data_.spatial_points_ = spatial_points;
            data_.start_time_ = start_time;
            data_.boundary_ = canonicalBoundary(boundary);
            return updateSplineInternal();
        }

        /** @brief Construct from shared physical input; same topology reuses owned storage.
         * @param input Physical waypoints, clamped derivatives and positive durations in seconds.
         * @return Success or an input, knot or factorization error. Failure withdraws the polynomial.
         */
        Status update(const SplineInput<DIM> &input)
        {
            return update(input.durations, input.waypoints, input.start_time, input.boundary);
        }

        /** @brief Inspect the published polynomial.
         * @return True after successful construction; numerical range is a caller precondition.
         */
        bool isValid() const
        {
            return data_.trajectory_.isValid();
        }

        /** @brief Inspect spatial dimension.
         * @return Compile-time DIM.
         */
        int dimension() const
        {
            return DIM;
        }

        /** @brief Inspect the trajectory start time.
         * @return Seconds, or zero for an invalid spline.
         */
        double startTime() const
        {
            return data_.trajectory_.startTime();
        }

        /** @brief Inspect the trajectory end time.
         * @return Seconds, or zero for an invalid spline.
         */
        double endTime() const
        {
            return data_.trajectory_.endTime();
        }

        /** @brief Inspect total duration.
         * @return Seconds, or zero for an invalid spline.
         */
        double duration() const
        {
            return data_.trajectory_.duration();
        }

        /** @brief Inspect input topology.
         * @return Number of stored waypoints.
         */
        int numWaypoints() const
        {
            return static_cast<int>(data_.spatial_points_.rows());
        }

        /** @brief Inspect the polynomial topology.
         * @return Segment count, or zero when invalid.
         */
        int numSegments() const
        {
            return data_.trajectory_.numSegments();
        }

        /** @brief Borrow physical waypoints.
         * @return Storage valid until update, assignment or move.
         */
        const WaypointMatrix &waypoints() const &
        {
            return data_.spatial_points_;
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        const WaypointMatrix &waypoints() const && = delete;

        /** @brief Borrow segment durations in seconds.
         * @return Storage valid until the next mutation.
         */
        const std::vector<double> &durations() const &
        {
            return data_.time_segments_;
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        const std::vector<double> &durations() const && = delete;

        /** @brief Borrow trajectory breakpoints in seconds.
         * @return Storage valid until the next mutation.
         */
        const std::vector<double> &breakpoints() const &
        {
            return data_.trajectory_.breakpoints_;
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        const std::vector<double> &breakpoints() const && = delete;

        /** @brief Borrow physical boundary data.
         * @return Storage valid until the next mutation.
         */
        const BoundaryConditions<DIM> &boundary() const &
        {
            return data_.boundary_;
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        const BoundaryConditions<DIM> &boundary() const && = delete;

        /** @brief Borrow the polynomial.
         * @return View valid until the next update, assignment or move.
         */
        const Polynomial &polynomial() const &
        {
            return data_.trajectory_;
        }

        /** @brief Prevent polynomial borrowing from a temporary spline.
         * @return No callable rvalue overload.
         */
        const Polynomial &polynomial() const && = delete;

        /** @brief 复制插值输入，不复制求解缓存。
         * @pre 样条已成功构造，读取期间不发生写入。
         * @return 独立持有秒制时间轴、航点及有效边界的输入。
         */
        SplineInput<DIM> copyInput() const
        {
            assert(isValid());
            return {durations(), waypoints(), boundary(), startTime()};
        }

        /** @brief Make an independent owning snapshot.
         * @return Polynomial with its own storage and lifetime.
         */
        Polynomial copyPolynomial() const
        {
            return data_.trajectory_;
        }

        /** @brief Evaluate monomial bases in local physical time, through crackle.
         * @param t Local time in seconds.
         * @param[out] b_pos Position basis.
         * @param[out] b_vel Velocity basis.
         * @param[out] b_acc Acceleration basis.
         * @param[out] b_jerk Jerk basis.
         * @param[out] b_snap Snap basis.
         * @param[out] b_crackle Crackle basis.
         * @note Derivatives above this polynomial's degree are zero. No shared state is touched.
         */
        static inline void computeBasisFunctions(double t, Eigen::Matrix<double, 1, kCoefficientCount> &b_pos,
                                                 Eigen::Matrix<double, 1, kCoefficientCount> &b_vel,
                                                 Eigen::Matrix<double, 1, kCoefficientCount> &b_acc,
                                                 Eigen::Matrix<double, 1, kCoefficientCount> &b_jerk,
                                                 Eigen::Matrix<double, 1, kCoefficientCount> &b_snap,
                                                 Eigen::Matrix<double, 1, kCoefficientCount> &b_crackle)
        {
            Equations::computeBasisFunctions(t, b_pos, b_vel, b_acc, b_jerk, b_snap, b_crackle);
        }

        /** @brief Integrate the squared minimum physical derivative.
         * @return Energy in physical units; requires a successfully constructed spline.
         */
        double energy() const
        {
            assert(isValid());
            double total = 0.0;
            for (int segment = 0; segment < data_.num_segments_; ++segment)
            {
                total += Equations::segmentEnergy(data_, segment);
            }
            return total;
        }

        /** @brief Compute partial gradient of energy w.r.t. polynomial coefficients.
         *
         * @param[out] coefficient_partials Overwritten partial gradient ∂E/∂C, size (num_segments * kCoefficientCount) × DIM.
         *         Rows follow the same piece-major ascending-power order as coefficients(). Durations are held fixed.
         * @note Computes the direct partial derivative. Output resizes automatically and reuses matching storage.
         * @pre The spline is valid.
         */
        void energyCoefficientPartials(CoefficientMatrix &coefficient_partials) const
        {
            Equations::energyCoefficientPartials(data_, coefficient_partials);
        }

        /** @brief Allocate direct energy coefficient partials.
         * @return Piece-major physical coefficient gradients.
         */
        CoefficientMatrix energyCoefficientPartials() const
        {
            CoefficientMatrix coefficient_partials;
            energyCoefficientPartials(coefficient_partials);
            return coefficient_partials;
        }

        /** @brief Compute partial gradient of energy w.r.t. segment durations.
         *
         * @param[out] duration_partials Overwritten partial gradient ∂E/∂T, size num_segments.
         *         Element i is the direct partial derivative w.r.t. T[i].
         * @note Local coefficients are held fixed. Output resizes automatically and reuses matching storage.
         * @pre The spline is valid.
         */
        void energyDurationPartials(Eigen::VectorXd &duration_partials) const
        {
            assert(isValid());
            duration_partials.resize(data_.num_segments_);
            for (int segment = 0; segment < data_.num_segments_; ++segment)
            {
                // Use this piece's endpoint and the degree-specific multiplication order.
                duration_partials(segment) = Equations::endEnergyDensity(data_, segment);
            }
        }

        /** @brief Allocate direct energy duration partials.
         * @return Physical duration gradients at fixed coefficients.
         */
        Eigen::VectorXd energyDurationPartials() const
        {
            Eigen::VectorXd duration_partials;
            energyDurationPartials(duration_partials);
            return duration_partials;
        }

        /** @brief Compute full gradient of energy w.r.t. segment durations.
         *
         * @param[out] grad Full gradient dE/dT, size num_segments.
         *         Includes both direct and indirect dependencies via chain rule. Matching storage is reused;
         *         otherwise the output is resized.
         * @pre The spline is valid.
         */
        void energyDurationGradient(Eigen::VectorXd &grad) const
        {
            assert(data_.trajectory_.isValid());
            grad.resize(data_.num_segments_);
            for (int segment = 0; segment < data_.num_segments_; ++segment)
            {
                grad(segment) = Equations::segmentDurationGradient(data_, segment);
            }
        }

        /** @brief Allocate total energy duration gradients.
         * @return Gradients including interpolation dependence.
         */
        Eigen::VectorXd energyDurationGradient() const
        {
            Eigen::VectorXd grad;
            energyDurationGradient(grad);
            return grad;
        }

        /** @brief Compute full gradient of energy w.r.t. all waypoints, including both endpoints.
         * @param[out] grad Full gradient dE/dP with the same row indices as input waypoints.
         *         Resized to (N+1) × DIM; matching storage is reused.
         * @pre The spline is valid.
         */
        void energyWaypointGradient(WaypointMatrix &grad) const
        {
            assert(data_.trajectory_.isValid());
            const int segments = data_.num_segments_;
            const auto &coefficients = data_.trajectory_.coefficients();
            grad.resize(segments + 1, DIM);

            // Integration by parts gives a jump in the highest derivative, with zero exterior traces.
            RowVector previous = RowVector::Zero();
            for (int segment = 0; segment < segments; ++segment)
            {
                const RowVector current = coefficients.row((segment + 1) * kCoefficientCount - 1);
                grad.row(segment) = Kernel::kWaypointGradientScale * (current - previous);
                previous = current;
            }
            grad.row(segments) = -Kernel::kWaypointGradientScale * previous;
        }

        /** @brief Allocate total energy waypoint gradients.
         * @return All physical waypoint gradients, including endpoints.
         */
        WaypointMatrix energyWaypointGradient() const
        {
            WaypointMatrix grad;
            energyWaypointGradient(grad);
            return grad;
        }

        /** @brief Compute energy gradients w.r.t. boundary velocity, acceleration and jerk only.
         * @param[out] grad Overwritten start/end gradients in the caller's coordinates and
         *        physical-time derivative convention (seconds); unsupported higher derivatives are zero.
         * @pre The spline is valid.
         * @note Valid calls do not allocate. Concurrent calls require separate outputs and no spline updates.
         */
        void energyBoundaryGradient(BoundaryConditions<DIM> &grad) const
        {
            assert(data_.trajectory_.isValid());
            Equations::template computeEnergyBoundaryGradient<false>(data_, grad.start, grad.end, 1.0);
        }

        /** @brief Return energy gradients w.r.t. boundary velocity, acceleration and jerk only.
         * @return Owned start/end gradients using physical seconds and the caller's coordinates;
         *         unsupported higher derivatives are zero.
         * @pre The spline is valid.
         * @note Valid calls do not allocate. Concurrent calls require no spline updates.
         */
        BoundaryConditions<DIM> energyBoundaryGradient() const
        {
            BoundaryConditions<DIM> res;
            energyBoundaryGradient(res);
            return res;
        }

        /** @brief Compute full energy gradient combining duration, waypoint, and boundary derivative gradients.
         *
         * @return Gradients Structure containing:
         *       - waypoints: gradient w.r.t. all waypoints, size (N+1) × DIM
         *       - durations: gradient w.r.t. physical segment durations, size N
         *       - boundary: gradients w.r.t. supported endpoint derivatives
         */
        Gradients energyGradient() const
        {
            Gradients res;
            energyGradient(res);
            return res;
        }

        /** @brief Compute full energy gradient combining duration, waypoint, and boundary derivative gradients (reference overload).
         *
         * @param[out] grads Overwritten physical gradients; sizes adapt to the spline and matching storage is reused.
         * @note Computes waypoint jumps, endpoint terms and duration contributions using the current spline.
         * @pre The spline is valid.
         */
        void energyGradient(Gradients &grads) const
        {
            assert(data_.trajectory_.isValid());
            evaluateEnergyGradient<false, false>(grads, 1.0);
        }

        /** @brief Compute the spline energy and its complete physical gradient in one segment sweep.
         * @param[out] grads Overwritten waypoint, duration and boundary gradients. Matching storage is reused.
         * @return Integrated squared acceleration for cubic, jerk for quintic or snap for septic splines.
         * @pre A successful update has published the polynomial. Outputs must not alias spline data.
         * @note Times are physical seconds. No adjoint solve or allocation is needed for pre-sized outputs.
         */
        double energyAndGradient(Gradients &grads) const
        {
            assert(data_.trajectory_.isValid());
            return evaluateEnergyGradient<false, true>(grads, 1.0);
        }

        /** @brief Add weighted physical gradients while computing the associated energy.
         * @param[in,out] grads Exclusive, initialized gradient storage matching this spline.
         * @param weight Multiplier applied to both the energy and its gradient.
         * @return Weighted squared acceleration, jerk or snap integral in physical time.
         * @pre The spline is valid and all arithmetic is representable. No allocation occurs.
         */
        double energyAndGradientAdd(Gradients &grads, double weight = 1.0) const
        {
            assert(data_.trajectory_.isValid());
            return evaluateEnergyGradient<true, true>(grads, weight);
        }

        /** @brief Add weighted minimum-derivative energy gradients to existing physical partials.
         * @param[in,out] grads Prepared, initialized gradients matching this spline's topology.
         * @param weight Energy multiplier; uses the same physical units as energy().
         * @pre The latest construction succeeded and arithmetic is representable.
         * @note Requires pre-sized exclusive outputs and an unchanged spline. No allocation occurs.
         */
        void energyGradientAdd(Gradients &grads, double weight = 1.0) const
        {
            assert(data_.trajectory_.isValid());
            evaluateEnergyGradient<true, false>(grads, weight);
        }

        /** @brief Propagate gradients from coefficients/times to waypoints and boundaries.
         *
         * @param coefficient_partials Input partial gradient ∂L/∂C, size (N*kCoefficientCount) × DIM.
         * @param duration_partials  Input partial gradient ∂L/∂T, size N.
         * @return Gradients Structure containing:
         *       - waypoints: gradient w.r.t. all waypoints, size (N+1) × DIM
         *       - durations: gradient w.r.t. physical segment durations, size N
         *       - boundary: gradients w.r.t. supported endpoint derivatives
         */
        Gradients backward(const CoefficientMatrix &coefficient_partials,
                           const Eigen::VectorXd &duration_partials)
        {
            Gradients res;

            backward(coefficient_partials, duration_partials, res);

            return res;
        }

        /** @brief Propagate gradients from coefficients/times to waypoints and boundaries (reference overload).
         *
         * @param coefficient_partials Input partial gradient ∂L/∂C, size (N*kCoefficientCount) × DIM.
         * @param duration_partials  Input partial gradient ∂L/∂T, size N.
         * @param[out] grads Overwritten physical gradients; sizes adapt to the spline and matching storage is reused.
         * @pre Input partials are finite and match the constructed spline; no input scan is performed.
         * @note Reuses the cached factorization with the same numerical strategy as construction.
         * @pre The spline is valid.
         */
        void backward(const CoefficientMatrix &coefficient_partials, const Eigen::VectorXd &duration_partials,
                      Gradients &grads)
        {
            assert(data_.trajectory_.isValid());
            // The pullback writes each subsequent waypoint before accumulating its next contribution.
            grads.waypoints.resize(data_.num_segments_ + 1, DIM);
            grads.waypoints.row(0).setZero();
            grads.durations = duration_partials;
            grads.boundary = {};
            kernel_.backward(data_, coefficient_partials, grads);
        }

    private:
        /** @brief Evaluate the degree-specific energy and gradient in one coefficient sweep.
         * @tparam Add Accumulate into existing outputs when true, overwrite otherwise.
         * @tparam IncludeEnergy Compute the energy alongside the gradient when requested.
         * @param[in,out] grads Resized on overwrite. Accumulation requires initialized matching storage.
         * @param weight Common multiplier for the cost and gradient.
         * @return Weighted energy if requested, otherwise zero.
         */
        template <bool Add, bool IncludeEnergy>
        double evaluateEnergyGradient(Gradients &grads, double weight) const
        {
            const int segments = data_.num_segments_;
            const auto &coefficients = data_.trajectory_.coefficients();
            if constexpr (!Add)
            {
                grads.waypoints.resize(segments + 1, DIM);
                grads.durations.resize(segments);
            }
            assert(grads.waypoints.rows() == segments + 1 && grads.durations.size() == segments);

            // Each waypoint receives the jump of the highest derivative, including the exterior zero traces.
            const double scale = weight * Kernel::kWaypointGradientScale;
            RowVector previous = RowVector::Zero();
            double total = 0.0;
            for (int segment = 0; segment < segments; ++segment)
            {
                const RowVector current = coefficients.row((segment + 1) * kCoefficientCount - 1);
                detail::storeGradient<Add>(grads.waypoints.row(segment), scale * (current - previous));
                previous = current;
                detail::storeGradient<Add>(grads.durations(segment),
                                           weight * Equations::segmentDurationGradient(data_, segment));
                if constexpr (IncludeEnergy)
                {
                    total += Equations::segmentEnergy(data_, segment);
                }
            }
            detail::storeGradient<Add>(grads.waypoints.row(segments), -scale * previous);
            Equations::template computeEnergyBoundaryGradient<Add>(data_, grads.boundary.start,
                                                                   grads.boundary.end, weight);
            return weight * total;
        }

        /** @brief Withdraw the polynomial but retain workspace capacity for a later retry. */
        void invalidate()
        {
            data_.num_segments_ = 0;
            data_.trajectory_.invalidate();
        }

        /** @brief Rebuild from physical data; failed construction invalidates the published polynomial.
         * @note Requires exclusive access. Storage is reused when the topology is unchanged.
         * @return Success, or a state/resource/numerical failure; input validity is a precondition.
         */
        Status updateSplineInternal()
        {
            const auto times = data_.trajectory_.prepareCoefficients(data_.time_segments_, data_.start_time_,
                                                                     kCoefficientCount);
            if (!times)
            {
                data_.num_segments_ = 0;
                return times;
            }
            data_.num_segments_ = static_cast<int>(data_.time_segments_.size());

            if (!kernel_.update(data_))
            {
                invalidate();
                return {ErrorCode::NumericalFailure, "Spline factorization failed"};
            }
            data_.trajectory_.publishCoefficients();
            return Status::success();
        }
    };

    /** @brief 标量罚函数及其一、二阶导数。 */
    struct ScalarPenalty
    {
        double value = 0;
        double first = 0;
        double second = 0;
    };

    /** @brief 用四次多项式将零段与单位斜率线性段 C² 拼接。
     * @param excess 有限超量。
     * @param width 与超量同单位的有限正过渡宽度。
     * @return 罚值和对超量的两阶导数。
     */
    inline ScalarPenalty smoothHinge(double excess, double width) noexcept
    {
        assert(std::isfinite(excess) && std::isfinite(width) && width > 0);
        if (excess <= 0)
        {
            return {};
        }
        if (excess >= width)
        {
            return {excess - width / 2, 1, 0};
        }
        const double ratio = excess / width;
        return {excess * ratio * ratio * (1 - 0.5 * ratio), ratio * ratio * (3 - 2 * ratio),
                6 * ratio * (1 - ratio) / width};
    }

    /** @brief 模方代价的 Hessian 分解为单位阵与法向外积之和。 */
    template <int DIM>
    struct NormPenaltyResult
    {
        using Vector = Eigen::Matrix<double, DIM, 1>;
        double cost = 0;
        Vector gradient = Vector::Zero();
        double isotropic_curvature = 0;
        double radial_curvature = 0;
        Vector normal = Vector::Zero();
    };

    /** @brief 对归一化模方超过一的部分计算平滑罚项及解析曲率。
     * @param value 有限物理向量，要求中间运算可表示。
     * @param inverse_limit_squared 正阈值平方的倒数。
     * @param weight 非负权重。
     * @param smoothing_width 无量纲正过渡宽度。
     * @return 代价、向量梯度及两项半正定曲率。
     */
    template <int DIM>
    NormPenaltyResult<DIM> squaredNormPenalty(const Eigen::Matrix<double, DIM, 1> &value,
                                              double inverse_limit_squared, double weight,
                                              double smoothing_width) noexcept
    {
        assert(inverse_limit_squared > 0 && weight >= 0 && std::isfinite(weight));
        const auto penalty = smoothHinge(value.squaredNorm() * inverse_limit_squared - 1, smoothing_width);
        NormPenaltyResult<DIM> result;
        result.cost = weight * penalty.value;
        result.normal = (2 * inverse_limit_squared) * value;
        result.gradient = (weight * penalty.first) * result.normal;
        result.isotropic_curvature = 2 * weight * penalty.first * inverse_limit_squared;
        result.radial_curvature = weight * penalty.second;
        return result;
    }

    /** @brief 将物理时长梯度正交投影到总时长不变的切空间。
     * @param[in,out] gradient 非空段时长梯度，成功时各项之和在舍入误差内为零。
     * @return 空输入或不可表示时拒绝写回。无分配，不处理时长不等式。
     */
    inline Status projectFixedDurationGradient(Eigen::Ref<Eigen::VectorXd> gradient) noexcept
    {
        if (!gradient.size() || !detail::allFinite(gradient))
        {
            return {ErrorCode::InvalidInput, "Expected a nonempty finite gradient"};
        }
        const double mean = static_cast<double>(gradient.cast<long double>().mean());
        if (!(gradient.array() - mean).isFinite().all())
        {
            return {ErrorCode::NumericalFailure, "Unrepresentable projection"};
        }
        gradient.array() -= mean;
        return {};
    }

    /** @brief 计算保形变时后的物理导数倍率。
     * @param derivative 非负导数阶。
     * @param duration_factor 有限正时间倍率。
     * @return 原导数应乘的无量纲系数。
     */
    inline double derivativeScale(DerivativeOrder derivative, double duration_factor) noexcept
    {
        assert(derivative.value() >= 0 && duration_factor > 0 && std::isfinite(duration_factor));
        return std::pow(duration_factor, -derivative.value());
    }

    /** @brief 按积分测度和导数阶换算最小控制量能量。
     * @param energy 原始未加权能量。
     * @param duration_factor 有限正时间倍率。
     * @return 保形缩放后的能量。
     */
    template <class Spline>
    double scaledEnergy(double energy, double duration_factor) noexcept
    {
        return energy * derivativeScale(Spline::kDegree, duration_factor);
    }

    /** @brief 保持起点时刻和轨迹形状，同时缩放物理端点导数。
     * @param source 有效样条。
     * @param factor 有限正时长倍率。
     * @param[out] output 独立结果，可与源别名。
     * @return 参数、数值范围或重建状态。
     */
    template <int DIM, int Degree>
    Status rescaleTime(const SplineND<DIM, Degree> &source, double factor, SplineND<DIM, Degree> &output)
    {
        using Curve = SplineND<DIM, Degree>;
        if (!source.isValid() || !(factor > 0) || !std::isfinite(factor))
        {
            return {ErrorCode::InvalidInput, "Expected a valid spline and positive factor"};
        }
        auto input = source.copyInput();
        for (auto &seconds : input.durations)
        {
            seconds *= factor;
            if (auto status = Curve::validateDuration(seconds); !status)
            {
                return status;
            }
        }

        // 物理端点随时间的变化率也必须变换，才能保持几何形状。
        for (auto *endpoint : {&input.boundary.start, &input.boundary.end})
        {
            endpoint->v *= derivativeScale(Deriv::Vel, factor);
            endpoint->a *= derivativeScale(Deriv::Acc, factor);
            endpoint->j *= derivativeScale(Deriv::Jerk, factor);
        }
        return output.update(input);
    }

    /** @brief 按位置、速度、加速度、跃度分别记录最大欧氏残差与所在原段。 */
    struct SplineResidualReport
    {
        static constexpr int kOrders = static_cast<int>(Deriv::Jerk) + 1;
        std::array<double, kOrders> max_error{};
        std::array<int, kOrders> worst_segment{};
        int boundary_order = 0;
    };

    /** @brief 检查每段两端的位置和全局端点的有效导数，不合并不同量纲。
     * @param spline 有效样条，读取期间保持不变。
     * @return 各阶原物理单位的误差或无效样条、非有限残差错误。
     */
    template <int DIM, int Degree>
    StatusOr<SplineResidualReport> interpolationResiduals(const SplineND<DIM, Degree> &spline)
    {
        if (!spline.isValid())
        {
            return Status{ErrorCode::InvalidState, "No valid spline"};
        }
        SplineResidualReport report;
        report.boundary_order = spline.kBoundaryDerivativeOrder;
        for (int segment = 0; segment < spline.numSegments(); ++segment)
        {
            // 分别取左右极限，避免按绝对时刻查找时漏掉左段末端。
            const auto piece = spline.polynomial()[segment];
            for (int side : {0, 1})
            {
                const int knot = segment + side;
                const double local = side ? piece.duration() : 0;
                const auto &end = side ? spline.boundary().end : spline.boundary().start;
                const typename SplineND<DIM, Degree>::Vector point = spline.waypoints().row(knot).transpose();
                const std::array<const typename SplineND<DIM, Degree>::Vector *,
                                 SplineResidualReport::kOrders>
                    target{&point, &end.v, &end.a, &end.j};
                const int last = (knot == 0 || knot == spline.numSegments()) ? report.boundary_order : 0;
                for (int order = 0; order <= last; ++order)
                {
                    const double error = (piece.evaluateLocal(local, order) - *target[order]).stableNorm();
                    if (!std::isfinite(error))
                    {
                        return Status{ErrorCode::NumericalFailure, "Nonfinite interpolation residual",
                                      segment};
                    }
                    if (error > report.max_error[order])
                    {
                        report.max_error[order] = error;
                        report.worst_segment[order] = segment;
                    }
                }
            }
        }
        return report;
    }

    /** @brief 原段内的开区间插点。 */
    struct KnotInsertion
    {
        int segment_index = 0;
        double fraction = 0.5;
    };

    /** @brief 加密输入及原结点、新结点到新行号和新段到原段的映射。 */
    template <int DIM>
    struct RefinedSplineInput
    {
        SplineInput<DIM> input;
        std::vector<int> original_knot_indices;
        std::vector<int> inserted_knot_indices;
        std::vector<int> source_segments;

        /** @brief 复核拓扑映射的覆盖关系和段时长。
         * @return 各段归属连续、两类结点互补且时长有效时为真。
         */
        bool isValid() const noexcept
        {
            const auto count = source_segments.size();
            if (count == 0 || count != input.durations.size() ||
                count + 1 != static_cast<std::size_t>(input.waypoints.rows()) ||
                original_knot_indices.size() + inserted_knot_indices.size() != count + 1 ||
                original_knot_indices.size() < 2 || original_knot_indices.front() != 0 ||
                original_knot_indices.back() != static_cast<int>(count))
            {
                return false;
            }
            std::size_t original = 0;
            std::size_t inserted = 0;
            for (std::size_t i = 0; i < count; ++i)
            {
                if (!(input.durations[i] > 0) || !std::isfinite(input.durations[i]) ||
                    source_segments[i] != static_cast<int>(original))
                {
                    return false;
                }
                const int next = static_cast<int>(i + 1);
                if (original + 1 < original_knot_indices.size() &&
                    original_knot_indices[original + 1] == next)
                {
                    ++original;
                }
                else if (inserted >= inserted_knot_indices.size() ||
                         inserted_knot_indices[inserted++] != next)
                {
                    return false;
                }
            }
            return original + 1 == original_knot_indices.size() && inserted == inserted_knot_indices.size();
        }
    };

    /** @brief 在原曲线上添加插值约束，保留原时轴和有效边界。
     * @param spline 有效样条。
     * @param insertions 按原段号及段内比例严格递增，比例属于 (0,1)。
     * @param min_segment_duration_s 每个结果段允许的最小时长（秒），零仍要求正时长。
     * @return 独立输入和拓扑映射，或顺序、尺寸、时间可表示性错误。
     */
    template <int DIM, int Degree>
    StatusOr<RefinedSplineInput<DIM>> insertKnots(const SplineND<DIM, Degree> &spline,
                                                  const std::vector<KnotInsertion> &insertions,
                                                  double min_segment_duration_s = 0)
    {
        const int count = spline.numSegments();
        if (!spline.isValid() || min_segment_duration_s < 0 || !std::isfinite(min_segment_duration_s))
        {
            return Status{ErrorCode::InvalidInput, "Invalid spline or minimum duration"};
        }
        if (insertions.size() >
            static_cast<std::size_t>(std::numeric_limits<int>::max() / (Degree + 1) - count))
        {
            return Status{ErrorCode::ResourceLimit, "Too many refined segments"};
        }
        KnotInsertion previous{0, 0};
        for (const auto &knot : insertions)
        {
            if (knot.segment_index < previous.segment_index || knot.segment_index >= count ||
                !(knot.fraction > 0 && knot.fraction < 1) ||
                (knot.segment_index == previous.segment_index && knot.fraction <= previous.fraction))
            {
                return Status{ErrorCode::InvalidInput, "Expected strictly ordered interior knots",
                              knot.segment_index};
            }
            previous = knot;
        }

        // 一次分配结果，所有段号和结点行号都以零为起点。
        RefinedSplineInput<DIM> result;
        auto &input = result.input;
        const int total = count + static_cast<int>(insertions.size());
        input.boundary = spline.boundary();
        input.start_time = spline.startTime();
        input.waypoints.resize(total + 1, DIM);
        input.durations.reserve(total);
        result.source_segments.reserve(total);
        result.original_knot_indices.reserve(count + 1);
        result.inserted_knot_indices.reserve(insertions.size());
        input.waypoints.row(0) = spline.waypoints().row(0);
        result.original_knot_indices.push_back(0);

        double time = input.start_time;
        std::size_t cursor = 0;
        int row = 0;
        for (int segment = 0; segment < count; ++segment)
        {
            const double duration = spline.durations()[segment];
            double consumed = 0;
            for (;;)
            {
                // 末段直接减去已消耗的秒数，避免分数差连乘的累计误差。
                const bool split = cursor < insertions.size() && insertions[cursor].segment_index == segment;
                const double offset = split ? duration * insertions[cursor].fraction : duration;
                const double delta = offset - consumed;
                const double next = time + delta;
                if (!(delta > 0) || delta < min_segment_duration_s || !(next > time) || !std::isfinite(next))
                {
                    return Status{ErrorCode::InvalidInput, "Invalid refined duration", segment};
                }
                input.durations.push_back(delta);
                result.source_segments.push_back(segment);
                time = next;
                ++row;
                if (!split)
                {
                    input.waypoints.row(row) = spline.waypoints().row(segment + 1);
                    result.original_knot_indices.push_back(row);
                    break;
                }
                input.waypoints.row(row) = spline.polynomial()[segment].evaluateLocal(offset).transpose();
                result.inserted_knot_indices.push_back(row);
                consumed = offset;
                ++cursor;
            }
        }
        if (!detail::allFinite(input.waypoints))
        {
            return Status{ErrorCode::NumericalFailure, "Nonfinite refined point"};
        }
        return result;
    }

    /** @brief 按每段等时间采样的弦长表。构造后查询可并发，不借用源多项式。 */
    template <int DIM>
    class ArcLengthTable
    {
    public:
        using Vector = Eigen::Matrix<double, DIM, 1>;

        /** @brief 构造折线及其秒制绝对时刻，失败撤销旧表。
         * @param polynomial 有效连续多项式。
         * @param intervals_per_segment 每段正采样区间数。
         * @return 成功或尺寸、时间、累计弧长不可表示错误。
         */
        template <int MaxCoefficients>
        Status prepare(const PPolyND<DIM, MaxCoefficients> &polynomial, int intervals_per_segment)
        {
            samples_.clear();
            if (!polynomial.isValid() || intervals_per_segment <= 0)
            {
                return {ErrorCode::InvalidInput, "Invalid polynomial or sampling count"};
            }
            if (polynomial.numSegments() > (std::numeric_limits<int>::max() - 1) / intervals_per_segment)
            {
                return {ErrorCode::ResourceLimit, "Too many arc samples"};
            }
            samples_.reserve(polynomial.numSegments() * intervals_per_segment + 1);
            for (int segment = 0; segment < polynomial.numSegments(); ++segment)
            {
                const auto piece = polynomial[segment];
                for (int step = segment ? 1 : 0; step <= intervals_per_segment; ++step)
                {
                    const double local =
                        piece.duration() * (static_cast<double>(step) / intervals_per_segment);
                    const double time =
                        step == intervals_per_segment ? piece.endTime() : piece.startTime() + local;
                    const Vector point = piece.evaluateLocal(local);
                    const double chord = samples_.empty() ? 0 : (point - samples_.back().point).stableNorm();
                    const double cumulative = length() + chord;
                    if (!std::isfinite(time) || !detail::allFinite(point) || !std::isfinite(cumulative) ||
                        (!samples_.empty() && !(time > samples_.back().time_s)) ||
                        (chord > 0 && !(cumulative > length())))
                    {
                        samples_.clear();
                        return {ErrorCode::NumericalFailure, "Unrepresentable arc sample", segment};
                    }
                    samples_.push_back({point, time, cumulative});
                }
            }
            return {};
        }

        /** @brief 读取累计弦长。
         * @return 空表或静止曲线返回零。
         */
        double length() const noexcept
        {
            return samples_.empty() ? 0 : samples_.back().length;
        }

        /** @brief 插值折线上的位置。
         * @param arc_length 闭区间 [0,length()] 内的距离。
         * @return 折线点，或未准备、越界错误。
         */
        StatusOr<Vector> pointAtLength(double arc_length) const
        {
            const auto sample = interpolate(arc_length);
            if (!sample)
            {
                return sample.status();
            }
            return sample.value().point;
        }

        /** @brief 插值绝对时间，内部平台取最早时刻，非零总长终点取末时刻。
         * @param arc_length 闭区间内的距离。
         * @return 秒制时刻，零长轨迹取起点。未准备或越界时失败。
         */
        StatusOr<double> timeAtLength(double arc_length) const
        {
            const auto sample = interpolate(arc_length);
            if (!sample)
            {
                return sample.status();
            }
            return sample.value().time_s;
        }

    private:
        struct Sample
        {
            Vector point;
            double time_s;
            double length;
        };
        SplineVector<Sample> samples_;

        /** @brief 二分查找正长度弦，避免在平台上除零。
         * @param distance 有限累计距离。
         * @return 插值样本或查询错误。
         */
        StatusOr<Sample> interpolate(double distance) const
        {
            if (samples_.empty())
            {
                return Status{ErrorCode::NotPrepared, "Empty arc table"};
            }
            if (!(distance >= 0 && distance <= length()))
            {
                return Status{ErrorCode::OutOfRange, "Arc length outside table"};
            }
            if (distance == 0)
            {
                return samples_.front();
            }
            if (distance == length())
            {
                return samples_.back();
            }
            const auto upper =
                std::lower_bound(samples_.begin(), samples_.end(), distance,
                                 [](const Sample &sample, double value) { return sample.length < value; });
            if (upper->length == distance)
            {
                return *upper;
            }
            const auto &lower = *(upper - 1);
            const double fraction = (distance - lower.length) / (upper->length - lower.length);
            return Sample{lower.point + fraction * (upper->point - lower.point),
                          lower.time_s + fraction * (upper->time_s - lower.time_s), distance};
        }
    };

    /** @brief Minimum-acceleration spline using the specialized cubic kernel. */
    template <int DIM>
    using CubicSplineND = SplineND<DIM, 3>;
    /** @brief Minimum-jerk spline using the specialized quintic kernel. */
    template <int DIM>
    using QuinticSplineND = SplineND<DIM, 5>;
    /** @brief Minimum-snap spline using the specialized septic kernel. */
    template <int DIM>
    using SepticSplineND = SplineND<DIM, 7>;

    // Public dimension aliases.

    using SplinePoint1d = Eigen::Matrix<double, 1, 1>;
    using SplinePoint2d = Eigen::Matrix<double, 2, 1>;
    using SplinePoint3d = Eigen::Matrix<double, 3, 1>;
    using SplinePoint4d = Eigen::Matrix<double, 4, 1>;
    using SplinePoint5d = Eigen::Matrix<double, 5, 1>;
    using SplinePoint6d = Eigen::Matrix<double, 6, 1>;
    using SplinePoint7d = Eigen::Matrix<double, 7, 1>;
    using SplinePoint8d = Eigen::Matrix<double, 8, 1>;
    using SplinePoint9d = Eigen::Matrix<double, 9, 1>;
    using SplinePoint10d = Eigen::Matrix<double, 10, 1>;

    using SplineVector1D = SplineVector<SplinePoint1d>;
    using SplineVector2D = SplineVector<SplinePoint2d>;
    using SplineVector3D = SplineVector<SplinePoint3d>;
    using SplineVector4D = SplineVector<SplinePoint4d>;
    using SplineVector5D = SplineVector<SplinePoint5d>;
    using SplineVector6D = SplineVector<SplinePoint6d>;
    using SplineVector7D = SplineVector<SplinePoint7d>;
    using SplineVector8D = SplineVector<SplinePoint8d>;
    using SplineVector9D = SplineVector<SplinePoint9d>;
    using SplineVector10D = SplineVector<SplinePoint10d>;

    using PPoly1D = PPolyND<1>;
    using PPoly2D = PPolyND<2>;
    using PPoly3D = PPolyND<3>;
    using PPoly4D = PPolyND<4>;
    using PPoly5D = PPolyND<5>;
    using PPoly6D = PPolyND<6>;
    using PPoly7D = PPolyND<7>;
    using PPoly8D = PPolyND<8>;
    using PPoly9D = PPolyND<9>;
    using PPoly10D = PPolyND<10>;
    using PPoly = PPoly3D;

    using CubicSpline1D = CubicSplineND<1>;
    using CubicSpline2D = CubicSplineND<2>;
    using CubicSpline3D = CubicSplineND<3>;
    using CubicSpline4D = CubicSplineND<4>;
    using CubicSpline5D = CubicSplineND<5>;
    using CubicSpline6D = CubicSplineND<6>;
    using CubicSpline7D = CubicSplineND<7>;
    using CubicSpline8D = CubicSplineND<8>;
    using CubicSpline9D = CubicSplineND<9>;
    using CubicSpline10D = CubicSplineND<10>;
    using CubicSpline = CubicSpline3D;

    using QuinticSpline1D = QuinticSplineND<1>;
    using QuinticSpline2D = QuinticSplineND<2>;
    using QuinticSpline3D = QuinticSplineND<3>;
    using QuinticSpline4D = QuinticSplineND<4>;
    using QuinticSpline5D = QuinticSplineND<5>;
    using QuinticSpline6D = QuinticSplineND<6>;
    using QuinticSpline7D = QuinticSplineND<7>;
    using QuinticSpline8D = QuinticSplineND<8>;
    using QuinticSpline9D = QuinticSplineND<9>;
    using QuinticSpline10D = QuinticSplineND<10>;
    using QuinticSpline = QuinticSpline3D;

    using SepticSpline1D = SepticSplineND<1>;
    using SepticSpline2D = SepticSplineND<2>;
    using SepticSpline3D = SepticSplineND<3>;
    using SepticSpline4D = SepticSplineND<4>;
    using SepticSpline5D = SepticSplineND<5>;
    using SepticSpline6D = SepticSplineND<6>;
    using SepticSpline7D = SepticSplineND<7>;
    using SepticSpline8D = SepticSplineND<8>;
    using SepticSpline9D = SepticSplineND<9>;
    using SepticSpline10D = SepticSplineND<10>;
    using SepticSpline = SepticSpline3D;

} // namespace SplineTrajectory

#endif // SPLINE_TRAJECTORY_HPP
