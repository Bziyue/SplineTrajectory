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

/** @file SplineOptimizer.hpp
 * @brief Statically bound objectives with owned preparation and evaluation workspaces.
 */

#ifndef SPLINE_OPTIMIZER_HPP
#define SPLINE_OPTIMIZER_HPP

#include "SplineTrajectory.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

namespace SplineTrajectory
{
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

    /** @brief Integration location on the source time axis, measured in seconds. */
    struct IntegralPointInfo
    {
        int segment_index = 0;
        int segment_count = 0;
        int step_index = 0;
        int step_count = 0;
        double alpha = 0.0;
        double segment_duration = 0.0;
        double step_size = 0.0;
        double segment_time = 0.0;
        double trajectory_time = 0.0;

        /** @brief Identify the first node of this segment.
         * @return True at local time zero.
         */
        bool isSegmentStart() const noexcept
        {
            return step_index == 0;
        }

        /** @brief Identify the last node of this segment.
         * @return True at the full segment duration.
         */
        bool isSegmentEnd() const noexcept
        {
            return step_index == step_count;
        }

        /** @brief Identify the first record across all segments.
         * @return True only at the start of the first segment.
         */
        bool isTrajectoryStart() const noexcept
        {
            return segment_index == 0 && isSegmentStart();
        }

        /** @brief Identify the final record across all segments.
         * @return True only at the end of the last segment.
         */
        bool isTrajectoryEnd() const noexcept
        {
            return segment_index + 1 == segment_count && isSegmentEnd();
        }

        /** @brief Map both quadrature records at a shared knot to the same input waypoint.
         * @return Input row at a segment endpoint, or -1 between waypoints.
         */
        int waypointIndex() const noexcept
        {
            if (isSegmentStart())
            {
                return segment_index;
            }
            return isSegmentEnd() ? segment_index + 1 : -1;
        }
    };

    /** @brief State at one integration point; derivatives use physical seconds in the caller's frame. */
    template <int DIM>
    struct IntegralState
    {
        using Vector = Eigen::Matrix<double, DIM, 1>;
        Vector p = Vector::Zero();
        Vector v = Vector::Zero();
        Vector a = Vector::Zero();
        Vector j = Vector::Zero();
        Vector s = Vector::Zero();
    };

    /** @brief Unweighted integrand partials, cleared for each integration point.
     * @note integral() returns the unweighted integrand. The optimizer applies quadrature weights
     *       to both cost and partials. trajectory_time is the explicit time partial; state drift
     *       and the derivative of the integration measure are handled by the optimizer.
     */
    template <int DIM>
    struct IntegralGradient
    {
        using Vector = Eigen::Matrix<double, DIM, 1>;
        Vector p = Vector::Zero();
        Vector v = Vector::Zero();
        Vector a = Vector::Zero();
        Vector j = Vector::Zero();
        Vector s = Vector::Zero();
        double trajectory_time = 0.0;
    };

    /** @brief Direct physical duration coordinates; the optimizer checks decoded candidates for positivity. */
    struct IdentityTimeMap
    {
        /** @brief Copy a physical-time coordinate without transforming it.
         * @param value Finite coordinate in seconds; the optimizer validates decoded positivity.
         * @return The unchanged coordinate.
         */
        double forward(double value) const noexcept
        {
            return value;
        }

        /** @brief Copy physical seconds.
         * @param value Caller-validated positive finite duration.
         * @return Coordinate.
         */
        double inverse(double value) const noexcept
        {
            return forward(value);
        }

        /** @brief Pull back a finite time partial.
         * @param tau Decision coordinate.
         * @param time Physical seconds.
         * @param gradient Finite physical partial.
         * @return The unchanged decision partial.
         */
        double backward(double tau, double time, double gradient) const noexcept
        {
            (void)tau;
            (void)time;
            return gradient;
        }
    };

    /** @brief Smooth positive duration map with an analytic inverse and pullback. */
    struct QuadInvTimeMap
    {
        /** @brief Map a decision coordinate to physical duration using the quadratic inverse map.
         * @param tau Finite dimensionless decision coordinate.
         * @return Computed duration in seconds; Optimizer checks its range once during decoding.
         * @note Stateless and reentrant; standalone callers own numerical-range validation.
         */
        double forward(double tau) const noexcept
        {
            const double time =
                tau > 0.0 ? (0.5 * tau + 1.0) * tau + 1.0 : 1.0 / ((0.5 * tau - 1.0) * tau + 1.0);
            return time;
        }

        /** @brief Invert the duration map for initial decision coordinates.
         * @param duration Positive physical duration in seconds.
         * @return Computed coordinate; Optimizer validates the assembled initial vector once.
         * @note Stateless and reentrant; standalone callers own numerical-range validation.
         */
        double inverse(double duration) const noexcept
        {
            const double tau =
                duration > 1.0 ? std::sqrt(2.0 * duration - 1.0) - 1.0 : 1.0 - std::sqrt(2.0 / duration - 1.0);
            return tau;
        }

        /** @brief Apply the duration-map chain rule without rescanning intermediate results.
         * @param tau Dimensionless decision coordinate used for the forward map.
         * @param time Physical duration in seconds; unused by this analytic derivative.
         * @param gradient Partial with respect to physical duration.
         * @return Decision partial; Optimizer checks the final accumulated gradient once.
         * @note Stateless and reentrant; standalone callers guarantee representable arithmetic.
         */
        double backward(double tau, double time, double gradient) const noexcept
        {
            (void)time;
            const double denominator = (0.5 * tau - 1.0) * tau + 1.0;
            const double result =
                tau > 0.0 ? gradient * (tau + 1.0) : gradient * (1.0 - tau) / (denominator * denominator);
            return result;
        }
    };

    /** @brief Cartesian coordinates with an allocation-free pullback; callers supply finite, DIM-sized inputs/outputs. */
    template <int DIM>
    struct IdentitySpatialMap
    {
        using Vector = Eigen::Matrix<double, DIM, 1>;

        /** @brief Report Cartesian decision dimension.
         * @param index Global waypoint index; this map uses the same dimension everywhere.
         * @return DIM independent coordinates.
         */
        int dimension(int index) const noexcept
        {
            (void)index;
            return DIM;
        }

        /** @brief Copy decision coordinates into physical Cartesian coordinates.
         * @param value Finite DIM-sized coordinates.
         * @param index Global waypoint index; unused.
         * @return Owned vector in the caller's coordinate frame; stateless and reentrant.
         */
        Vector forward(const Eigen::Ref<const Eigen::VectorXd> &value, int index) const
        {
            (void)index;
            assert(value.size() == DIM);
            return value.template head<DIM>();
        }

        /** @brief Copy physical Cartesian coordinates into decision coordinates.
         * @param point Finite physical position.
         * @param index Global waypoint index; unused.
         * @return Independent DIM-sized vector; stateless and reentrant.
         */
        Vector inverse(const Vector &point, int index) const
        {
            (void)index;
            return point;
        }

        /** @brief Overwrite a Cartesian decision partial with the physical partial.
         * @param coordinates Forward decision coordinates; unused by the identity Jacobian.
         * @param gradient Physical position partial.
         * @param index Global waypoint index; unused.
         * @param[out] destination Exclusive DIM-sized decision slice; no allocation or resizing.
         */
        void backward(const Eigen::Ref<const Eigen::VectorXd> &coordinates, const Vector &gradient, int index,
                      Eigen::Ref<Eigen::VectorXd> destination) const
        {
            (void)coordinates;
            (void)index;
            assert(destination.size() == DIM);
            destination.template head<DIM>() = gradient;
        }
    };

    /** @brief Explicit absence of auxiliary decision variables. */
    struct NoAuxiliaryMap
    {
    };

    /** @brief Explicit objective with no user cost; minimum-derivative energy may still be enabled. */
    struct NoObjective
    {
    };

    /** @brief Owned default parameterization: positive times and Cartesian waypoints. */
    template <class Spline>
    struct DefaultParameterization
    {
        QuadInvTimeMap time;
        IdentitySpatialMap<Spline::kDimension> space;
        NoAuxiliaryMap auxiliary;
    };

    struct BoundaryDerivativeMask
    {
        bool v = false;
        bool a = false;
        bool j = false;
    };

    /** @brief Select direct optimization coordinates; empty arrays select all durations and interior waypoints.
     * @note Boundary derivatives default to unselected. Auxiliary coordinates are independent of this mask
     *       and may still change unselected physical parameters through their apply() mapping.
     */
    struct OptimizationMask
    {
        std::vector<std::uint8_t> durations;
        std::vector<std::uint8_t> waypoints;
        BoundaryDerivativeMask start;
        BoundaryDerivativeMask end;

        /** @brief Select no direct coordinates for a nonnegative segment count; auxiliary coordinates remain active.
         * @param segments Nonnegative number of trajectory segments.
         * @return A mask with all direct coordinates fixed.
         */
        static OptimizationMask none(int segments)
        {
            OptimizationMask mask;
            mask.durations.assign(segments, 0);
            mask.waypoints.assign(segments + 1, 0);
            return mask;
        }

        /** @brief Select only interior waypoints as direct coordinates; auxiliary coordinates remain active.
         * @param segments Nonnegative number of trajectory segments.
         * @return A mask selecting only the interior waypoint rows.
         */
        static OptimizationMask interiorWaypoints(int segments)
        {
            auto mask = none(segments);
            for (int i = 1; i < segments; ++i)
            {
                mask.waypoints[i] = 1;
            }
            return mask;
        }
    };

    /** @brief Fixed solve options; changing topology or recording requires preparation. */
    struct OptimizerOptions
    {
        double energy_weight = 0.0;
        int integration_steps = 64;
        bool record_samples = false;
        double duration_weight = 0.0; ///< Linear cost on the sum of physical segment durations.
        OptimizationMask mask{};
    };

    struct DurationVariable
    {
        int segment_index = 0;
        int offset = 0;
    };

    struct PointVariable
    {
        int point_index = 0;
        int offset = 0;
        int dof = 0;
    };

    /** @brief Read-only decision layout, valid until preparation, movement or destruction. */
    struct DecisionLayout
    {
        std::vector<DurationVariable> durations;
        std::vector<PointVariable> waypoints;
        int boundary_offset = 0;
        int auxiliary_offset = 0;
        int dimension = 0;
    };

    /** @brief Exclusive mutable physical parameters passed to an auxiliary map.
     * @note Existing topology must be preserved; references expire on return from apply().
     */
    template <class Spline>
    struct MutableParameters
    {
        std::vector<double> &durations;
        typename Spline::WaypointMatrix &waypoints;
        BoundaryConditions<Spline::kDimension> &boundary;
        double &start_time;
    };

    /** @brief Borrowed physical state for coefficient/parameter costs and auxiliary pullbacks. */
    template <class Spline>
    struct ParameterView
    {
        const typename Spline::Polynomial &polynomial;
        const std::vector<double> &durations;
        const typename Spline::WaypointMatrix &waypoints;
        const BoundaryConditions<Spline::kDimension> &boundary;
        double start_time;
    };

    /** @brief Additive coefficient and independent-time partials before the spline adjoint.
     * @note durations differentiates time with local power coefficients held fixed.
     */
    template <class Spline>
    struct CoefficientGradientView
    {
        Eigen::Ref<typename Spline::CoefficientMatrix> coefficients;
        Eigen::Ref<Eigen::VectorXd> durations;
        double &start_time;
    };

    /** @brief Additive physical parameter gradients after the spline adjoint. */
    template <class Spline>
    struct ParameterGradientView
    {
        typename Spline::WaypointMatrix &waypoints;
        Eigen::VectorXd &durations;
        BoundaryConditions<Spline::kDimension> &boundary;
        double &start_time;

        /** @brief Add a row or column waypoint partial to the borrowed owning storage.
         * @param index Index of the physical waypoint, including endpoints.
         * @param partial Position partial in physical coordinates, as a row or column.
         */
        template <class Derived>
        void addWaypoint(int index, const Eigen::MatrixBase<Derived> &partial)
        {
            detail::addWaypointGradient(waypoints, index, partial);
        }
    };

    /** @brief Additive batch partials with one row per recorded quadrature point.
     * @note sample() returns the whole batch cost; no quadrature weights are applied automatically.
     *       Rows match SampleBuffer, including duplicated interior knots. Only position and explicit
     *       trajectory-time partials are supported; recorded velocities are used for the time chain rule.
     */
    template <class Spline>
    struct SampleGradientView
    {
        Eigen::Ref<typename Spline::WaypointMatrix> positions;
        Eigen::Ref<Eigen::VectorXd> trajectory_times;
    };

    /** @brief Borrowed decision coordinates and immutable layout for additive domain penalties. */
    struct DecisionView
    {
        const Eigen::VectorXd &variables;
        const DecisionLayout &layout;
    };

    /** @brief Serial segment execution; the concrete callable remains visible to the compiler. */
    struct SerialExecutor
    {
        /** @brief Execute one synchronous visit per segment in the half-open range.
         * @param begin First segment index, inclusive.
         * @param end Segment index limit, exclusive.
         * @param[in,out] function Synchronous callable, borrowed only for this visit.
         */
        template <class Function>
        void operator()(int begin, int end, Function &&function) const
        {
            for (int i = begin; i < end; ++i)
            {
                function(i);
            }
        }
    };

    /** @brief Parallel segment execution when OpenMP is enabled, otherwise serial.
     * @note The integral cost must permit concurrent calls; mutable diagnostic state must be independent.
     *       With OpenMP, exceptions must not escape a worker callback.
     */
    struct OpenMPExecutor
    {
        /** @brief Execute one synchronous visit per segment in the half-open range.
         * @param begin First segment index, inclusive.
         * @param end Segment index limit, exclusive.
         * @param[in,out] function Synchronous callable, borrowed only for this visit.
         */
        template <class Function>
        void operator()(int begin, int end, Function &&function) const
        {
#if defined(_OPENMP)
#pragma omp parallel for schedule(static)
#endif
            for (int i = begin; i < end; ++i)
            {
                function(i);
            }
        }
    };

    namespace detail
    {
        /** @brief Access an object or the target of a reference wrapper.
         * @param value Object or explicit reference wrapper.
         * @return Borrow valid for the lifetime of the target.
         */
        template <class T>
        T &unwrap(T &value) noexcept
        {
            return value;
        }

        /** @brief Access an object or the target of a reference wrapper.
         * @param value Object or explicit reference wrapper.
         * @return Borrow valid for the lifetime of the target.
         */
        template <class T>
        T &unwrap(const std::reference_wrapper<T> &value) noexcept
        {
            return value.get();
        }

        /** @brief Access an object or the target of a reference wrapper.
         * @param value Object or explicit reference wrapper.
         * @return Borrow valid for the lifetime of the target.
         */
        template <class T>
        T &unwrap(std::reference_wrapper<T> &value) noexcept
        {
            return value.get();
        }
        template <class T>
        using Plain = std::remove_cv_t<std::remove_reference_t<T>>;

        // Diagnose the removed stage instead of silently ignoring an old objective's time cost.
        template <class T, class = void>
        struct HasDurationMember : std::false_type
        {
        };

        template <class T>
        struct HasDurationMember<T, std::void_t<decltype(std::declval<T &>().duration)>> : std::true_type
        {
        };

        struct MissingStage
        {
        };

        template <class Result>
        inline constexpr bool isCostResult =
            std::is_same_v<Result, double> || std::is_same_v<Result, EvaluationResult>;

        /** @brief Normalize scalar and status-bearing cost results.
         * @param cost Scalar objective contribution.
         * @return Original result, or a successful scalar cost.
         */
        inline EvaluationResult toEvaluationResult(double cost)
        {
            return {cost, Status::success()};
        }

        /** @brief Normalize scalar and status-bearing cost results.
         * @param result User-provided status and cost.
         * @return Original result, or a successful scalar cost.
         */
        inline EvaluationResult toEvaluationResult(EvaluationResult result)
        {
            return result;
        }

        // Check both the member and the call so an accidental method still produces a diagnostic.
        template <template <class> class Expression, class T, class = void>
        struct Detect
        {
            using Type = MissingStage;
            static constexpr bool present = false;
        };

        template <template <class> class Expression, class T>
        struct Detect<Expression, T, std::void_t<Expression<T>>>
        {
            using Type = Expression<T>;
            static constexpr bool present = true;
        };

        template <class Access, class Objective>
        struct CostStage
        {
            using Member = Detect<Access::template Member, Objective>;
            using Call = Detect<Access::template Call, Objective>;
            static constexpr bool present =
                Member::present || Call::present || Detect<Access::template Address, Objective>::present;
            static constexpr bool valid = Member::present && std::is_object_v<Plain<typename Member::Type>> &&
                                          isCostResult<typename Call::Type>;
        };

        template <class... Args>
        struct IntegralAccess
        {
            template <class T>
            using Member = decltype(std::declval<T &>().integral);
            template <class T>
            using Address = decltype(&T::integral);
            template <class T>
            using Call = decltype(std::declval<T &>().integral(std::declval<Args>()...));
        };

        template <class... Args>
        struct SampleAccess
        {
            template <class T>
            using Member = decltype(std::declval<T &>().sample);
            template <class T>
            using Address = decltype(&T::sample);
            template <class T>
            using Call = decltype(std::declval<T &>().sample(std::declval<Args>()...));
        };

        template <class... Args>
        struct CoefficientAccess
        {
            template <class T>
            using Member = decltype(std::declval<T &>().coefficient);
            template <class T>
            using Address = decltype(&T::coefficient);
            template <class T>
            using Call = decltype(std::declval<T &>().coefficient(std::declval<Args>()...));
        };

        template <class... Args>
        struct ParameterAccess
        {
            template <class T>
            using Member = decltype(std::declval<T &>().parameter);
            template <class T>
            using Address = decltype(&T::parameter);
            template <class T>
            using Call = decltype(std::declval<T &>().parameter(std::declval<Args>()...));
        };

        template <class... Args>
        struct DecisionAccess
        {
            template <class T>
            using Member = decltype(std::declval<T &>().decision);
            template <class T>
            using Address = decltype(&T::decision);
            template <class T>
            using Call = decltype(std::declval<T &>().decision(std::declval<Args>()...));
        };

        template <class T, class = void>
        struct IntegralDerivativeOrder : std::integral_constant<int, 4>
        {
        };

        template <class T>
        struct IntegralDerivativeOrder<T, std::void_t<decltype(T::kDerivativeOrder)>>
            : std::integral_constant<int, T::kDerivativeOrder>
        {
        };

        /** @brief Read a total map's result without wrapping or copying it.
         * @param value Borrowed mapping result.
         * @return The same value for immediate consumption.
         */
        template <class T>
        const T &mappingValue(const T &value)
        {
            return value;
        }

        /** @brief Read a fallible map after its status has been checked.
         * @param value Successful borrowed mapping result.
         * @return Borrow valid while value lives.
         */
        template <class T>
        const T &mappingValue(const StatusOr<T> &value)
        {
            return value.value();
        }

        /** @brief Total maps cannot reject their input domain.
         * @param value Mapping result.
         * @return Compile-time unconditional success.
         */
        template <class T>
        Status mappingStatus(const T &value)
        {
            (void)value;
            return Status::success();
        }

        /** @brief Preserve a user map's explicit domain rejection.
         * @param value Fallible mapping result.
         * @return Its original success or failure status.
         */
        template <class T>
        Status mappingStatus(const StatusOr<T> &value)
        {
            return value.status();
        }

        /** @brief Invoke a spatial pullback with either a total or a fallible contract.
         * @param function Synchronous, exclusively borrowed pullback, returning void or Status.
         * @return Success for a total map, otherwise the map's original status.
         */
        template <class Function>
        Status invokeMapping(Function &&function)
        {
            if constexpr (std::is_void_v<std::invoke_result_t<Function>>)
            {
                function();
                return Status::success();
            }
            else
            {
                return function();
            }
        }

    } // namespace detail

    /** @brief Reusable, exclusively owned spline optimization workspace.
     * @tparam Spline Concrete minimum-derivative spline; dimension and degree are inferred.
     * @tparam Parameterization Owned maps, or an explicit reference_wrapper to longer-lived maps.
     * @note One instance per concurrent solve. No objective is retained between synchronous calls.
     *       prepare(), assignment and movement invalidate all borrowed state views.
     *       Objective groups callable data members named integral, sample, coefficient, parameter or decision.
     *       Each cost implements operator(); std::ref/std::cref explicitly borrow an existing cost object.
     *       The integral cost declares kDerivativeOrder (default 4).
     *       Objective itself has no stage methods or integration settings.
     */
    template <class Spline, class Parameterization = DefaultParameterization<Spline>>
    class SplineOptimizer
    {
        static constexpr int DIM = Spline::kDimension;
        using Maps = detail::Plain<decltype(detail::unwrap(std::declval<const Parameterization &>()))>;
        using AuxiliaryMap = detail::Plain<decltype(detail::unwrap(std::declval<const Maps &>().auxiliary))>;
        static constexpr bool has_auxiliary = !std::is_same_v<AuxiliaryMap, NoAuxiliaryMap>;

    public:
        using Vector = typename Spline::Vector;
        using CoefficientMatrix = typename Spline::CoefficientMatrix;
        using Problem = SplineInput<DIM>;
        using Polynomial = typename Spline::Polynomial;
        using Status = SplineTrajectory::Status;
        using ErrorCode = SplineTrajectory::ErrorCode;
        using Gradients = typename Spline::Gradients;
        using SampleGradMatrix = typename Spline::WaypointMatrix;

        /** @brief One recorded quadrature point, borrowed until the next evaluation or preparation. */
        struct IntegralSample
        {
            IntegralPointInfo point;
            double trap_weight = 0.0;
            Eigen::Matrix<double, 1, Spline::kCoefficientCount> b_p;
            Vector p = Vector::Zero();
            Vector v = Vector::Zero();
        };

        /** @brief Segment-major quadrature records: segment_count * (integration_steps + 1) points.
         * @note Each segment includes both endpoints. For a cost that visits each knot once, skip
         *       point.isSegmentStart() && !point.isTrajectoryStart(), keeping the original gradient rows.
         *       Skipped rows remain zero; integral() still uses both records for quadrature.
         */
        using SampleBuffer = SplineVector<IntegralSample>;

    private:
        template <class O>
        using IntegralStage =
            detail::CostStage<detail::IntegralAccess<const IntegralPointInfo &, const IntegralState<DIM> &,
                                                     IntegralGradient<DIM> &>,
                              O>;
        template <class O>
        using SampleStage =
            detail::CostStage<detail::SampleAccess<const SampleBuffer &, SampleGradientView<Spline> &>, O>;
        template <class O>
        using CoefficientStage = detail::CostStage<
            detail::CoefficientAccess<const ParameterView<Spline> &, CoefficientGradientView<Spline> &>, O>;
        template <class O>
        using ParameterStage = detail::CostStage<
            detail::ParameterAccess<const ParameterView<Spline> &, ParameterGradientView<Spline> &>, O>;
        template <class O>
        using DecisionStage =
            detail::CostStage<detail::DecisionAccess<const DecisionView &, Eigen::Ref<Eigen::VectorXd>>, O>;

        /** @brief Check supported cost names, call signatures and result types at compile time. */
        template <class O>
        static constexpr void validateObjective()
        {
            static_assert(!detail::HasDurationMember<O>::value,
                          "Objective.duration was removed; move its cost to Objective.parameter");
            static_assert(IntegralStage<O>::present || SampleStage<O>::present ||
                              CoefficientStage<O>::present || ParameterStage<O>::present ||
                              DecisionStage<O>::present || std::is_same_v<O, NoObjective>,
                          "Objective must declare a supported cost member, or explicitly use NoObjective");
            static_assert(
                !IntegralStage<O>::present || IntegralStage<O>::valid,
                "Objective.integral must be a callable data member returning double or EvaluationResult");
            static_assert(
                !SampleStage<O>::present || SampleStage<O>::valid,
                "Objective.sample must be a callable data member returning double or EvaluationResult");
            static_assert(
                !CoefficientStage<O>::present || CoefficientStage<O>::valid,
                "Objective.coefficient must be a callable data member returning double or EvaluationResult");
            static_assert(
                !ParameterStage<O>::present || ParameterStage<O>::valid,
                "Objective.parameter must be a callable data member returning double or EvaluationResult");
            static_assert(
                !DecisionStage<O>::present || DecisionStage<O>::valid,
                "Objective.decision must be a callable data member returning double or EvaluationResult");
        }

        // Basis rows cover position through snap.
        static constexpr int kPosition = static_cast<int>(Deriv::Pos);
        static constexpr int kVelocity = static_cast<int>(Deriv::Vel);
        static constexpr int kAcceleration = static_cast<int>(Deriv::Acc);
        static constexpr int kJerk = static_cast<int>(Deriv::Jerk);
        static constexpr int kSnap = static_cast<int>(Deriv::Snap);
        static constexpr int kBasisRows = kSnap + 1;
        using IntegralBasis = Eigen::Matrix<double, kBasisRows, Spline::kCoefficientCount, Eigen::RowMajor>;
        using SegmentCoefficients = Eigen::Matrix<double, Spline::kCoefficientCount, DIM>;
        using SegmentPowers = Eigen::Matrix<double, Spline::kCoefficientCount, 1>;

        /** @brief One shared unit-interval basis and its dimensionless trapezoidal weights. */
        struct QuadratureNode
        {
            // The pullback reads contiguous powers. Forward evaluation reads contiguous derivatives.
            IntegralBasis basis;
            Eigen::Matrix<double, kJerk + 1, Spline::kCoefficientCount> state_basis;
            double alpha = 0.0;
            double weight = 0.0;
            double measure_partial = 0.0;
        };

        enum class BasisPacking
        {
            None,
            Positions,
            StatePairs
        };

        // One 512-bit vector of doubles, also usable as two or four smaller Eigen packets.
        static constexpr int kBlockRows = 8;
        static constexpr int kStateRows = kJerk + 1;
        static constexpr int kPairSize = 2;
        static_assert(kBlockRows == kPairSize * kStateRows);
        // Pairing amortizes coefficient loads when one P/V/A/J column fits in a SIMD packet.
        template <int Order>
        static constexpr bool kPackStatePairs =
            Eigen::internal::packet_traits<double>::size >= kStateRows &&
            (Order == kAcceleration || Order == kJerk);

        using BasisBlock = Eigen::Matrix<double, kBlockRows, Spline::kCoefficientCount>;

        /** @brief Fixed topology and encoding, unchanged during a solve. */
        struct PreparedData
        {
            Problem problem;
            OptimizerOptions options;
            DecisionLayout layout;
            Eigen::VectorXd initial_variables;
            SplineVector<QuadratureNode> nodes;
            SplineVector<BasisBlock> basis_blocks;
            BasisPacking packing = BasisPacking::None;
            int num_segments = 0;
            bool sample_capability = false;
            Status status{ErrorCode::NotPrepared, "Optimizer is not prepared"};
        };

        /** @brief Decoded physical candidate. Auxiliary maps can also change fixed coordinates. */
        struct WorkingState
        {
            Spline spline;
            std::vector<double> durations;
            CoefficientMatrix waypoints;
            BoundaryConditions<DIM> bc;
            double start_time = 0.0;
            Eigen::VectorXd auxiliary_vars;
            Eigen::VectorXd mapped_durations;
        };

        /** @brief Exclusive scratch storage sized for one prepared topology. */
        struct EvaluationBuffers
        {
            CoefficientMatrix grad_coeffs;
            Eigen::VectorXd grad_times;
            Eigen::VectorXd trajectory_time_grad_buffer;
            Eigen::VectorXd auxiliary_grad_buffer;
            double grad_start_time = 0.0;
            Gradients grads;
            SampleGradMatrix sample_position_grad_buffer;
            Eigen::VectorXd sample_time_grad_buffer;
            std::vector<EvaluationResult> segment_results;
            SampleBuffer integral_samples;
            bool samples_valid = false;

            /** @brief Size exclusive gradient and recording buffers and withdraw prior sample views.
             * @param pieces Number of source segments.
             * @param auxiliary Number of auxiliary variables.
             * @param samples Number of stored quadrature records, zero when recording is off.
             */
            void prepare(int pieces, int auxiliary, Eigen::Index samples)
            {
                samples_valid = false;
                grad_coeffs.resize(pieces * Spline::kCoefficientCount, DIM);
                grad_times.resize(pieces);
                trajectory_time_grad_buffer.resize(pieces);
                auxiliary_grad_buffer.resize(auxiliary);
                grads.setZero(pieces);
                segment_results.resize(pieces);
                integral_samples.resize(static_cast<std::size_t>(samples));
                sample_position_grad_buffer.resize(samples, DIM);
                sample_time_grad_buffer.resize(samples);
            }
        };

        Parameterization parameterization_;
        PreparedData prepared_;
        WorkingState state_;
        EvaluationBuffers buffers_;

        /** @brief Access the parameterization bound to this solve.
         * @return Borrowed maps valid while their owner lives.
         */
        decltype(auto) maps() const
        {
            return detail::unwrap(parameterization_);
        }

        /** @brief Access the duration map.
         * @return Borrowed map valid while its owner lives.
         */
        decltype(auto) timeMap() const
        {
            return detail::unwrap(maps().time);
        }

        /** @brief Access the waypoint map.
         * @return Borrowed map valid while its owner lives.
         */
        decltype(auto) spaceMap() const
        {
            return detail::unwrap(maps().space);
        }

        /** @brief Access the shared-variable map.
         * @return Borrowed map valid while its owner lives.
         */
        decltype(auto) auxiliaryMap() const
        {
            return detail::unwrap(maps().auxiliary);
        }

        /** @brief Count independent auxiliary coordinates.
         * @return Map dimension, or zero when absent.
         */
        int auxiliaryDimension() const
        {
            if constexpr (has_auxiliary)
            {
                return auxiliaryMap().dimension();
            }
            else
            {
                return 0;
            }
        }

        /** @brief Package a diagnostic without allocation.
         * @param code Error category.
         * @param message Non-null diagnostic with static lifetime, borrowed without copying.
         * @param index Related input index, or -1 when no index applies.
         * @return Status carrying the original code, message and index.
         */
        static Status error(ErrorCode code, const char *message, int index = -1) noexcept
        {
            return {code, message, index};
        }

        /** @brief Withdraw the candidate and its prepared layout.
         * @param status Failure status to propagate.
         * @return The supplied failure status.
         */
        Status failPreparation(Status status)
        {
            prepared_.status = status;
            state_.spline.invalidate();
            return status;
        }

        /** @brief Clear the gradient and sample records while allowing a retry.
         * @param status Failure status to propagate.
         * @param[out] gradient Decision gradient, cleared on failure.
         * @return Positive infinity and the original failure status.
         */
        EvaluationResult failEvaluation(Status status, Eigen::VectorXd &gradient)
        {
            buffers_.samples_valid = false;
            gradient.setZero();
            return {std::numeric_limits<double>::infinity(), status};
        }

        /** @brief Check the endpoint derivatives used by the selected spline degree.
         * @param boundary Physical endpoint derivatives in seconds.
         * @return True when every required component is finite.
         */
        static bool finiteBoundary(const BoundaryConditions<DIM> &boundary)
        {
            bool valid = detail::allFinite(boundary.start.v) && detail::allFinite(boundary.end.v);
            if constexpr (Spline::kDegree >= 5)
            {
                valid = valid && detail::allFinite(boundary.start.a) && detail::allFinite(boundary.end.a);
            }
            if constexpr (Spline::kDegree >= 7)
            {
                valid = valid && detail::allFinite(boundary.start.j) && detail::allFinite(boundary.end.j);
            }
            return valid;
        }

        /** @brief Visit active derivatives in the same order for encoding, decoding and pullback.
         * @param[in,out] boundary Endpoint states or partials. A const input is only read.
         * @param[in,out] function Synchronous callable, borrowed only for this visit.
         */
        template <class Boundary, class Function>
        void forEachBoundary(Boundary &boundary, Function &&function) const
        {
            const auto visit = [&](auto &endpoint, const BoundaryDerivativeMask &mask)
            {
                if (mask.v)
                {
                    function(endpoint.v);
                }
                if constexpr (Spline::kDegree >= 5)
                {
                    if (mask.a)
                    {
                        function(endpoint.a);
                    }
                }
                if constexpr (Spline::kDegree >= 7)
                {
                    if (mask.j)
                    {
                        function(endpoint.j);
                    }
                }
            };
            visit(boundary.start, prepared_.options.mask.start);
            visit(boundary.end, prepared_.options.mask.end);
        }

        /** @brief Expose the current physical candidate to a synchronous callback.
         * @return Read-only view invalidated by workspace mutation or destruction.
         */
        ParameterView<Spline> parameterView() const
        {
            return {state_.spline.polynomial(), state_.durations, state_.waypoints, state_.bc,
                    state_.start_time};
        }

        /** @brief Expose accumulated physical gradients to a callback.
         * @return Exclusive view valid for this call only.
         */
        ParameterGradientView<Spline> parameterGradient()
        {
            auto &gradient = buffers_.grads;
            return {gradient.waypoints, gradient.durations, gradient.boundary, buffers_.grad_start_time};
        }

        /** @brief Encode the prepared reference state independently of later trials.
         * @return Owned coordinates or a map, dimension or numerical error.
         */
        StatusOr<Eigen::VectorXd> encodeInitialGuess() const
        {
            const auto &reference = prepared_.problem;
            Eigen::VectorXd x(prepared_.layout.dimension);
            for (const auto &variable : prepared_.layout.durations)
            {
                auto value = timeMap().inverse(reference.durations[variable.segment_index]);
                if (const auto status = detail::mappingStatus(value); !status)
                {
                    return status;
                }
                x(variable.offset) = detail::mappingValue(value);
            }

            for (const auto &variable : prepared_.layout.waypoints)
            {
                auto value = spaceMap().inverse(reference.waypoints.row(variable.point_index).transpose(),
                                                variable.point_index);
                if (const auto status = detail::mappingStatus(value); !status)
                {
                    return status;
                }
                if (detail::mappingValue(value).size() != variable.dof)
                {
                    return Status{ErrorCode::DimensionMismatch, "Spatial map initial dimension mismatch",
                                  variable.point_index};
                }
                const auto &coordinates = detail::mappingValue(value);
                if constexpr (std::is_same_v<detail::Plain<decltype(coordinates)>, Vector>)
                {
                    x.template segment<DIM>(variable.offset) = coordinates;
                }
                else
                {
                    x.segment(variable.offset, variable.dof) = coordinates;
                }
            }

            // Boundary coordinates follow the active waypoints in the prepared layout.
            int offset = prepared_.layout.boundary_offset;
            forEachBoundary(reference.boundary,
                            [&](const auto &value)
                            {
                                x.template segment<DIM>(offset) = value;
                                offset += DIM;
                            });
            if constexpr (has_auxiliary)
            {
                auto value = auxiliaryMap().initial(reference);
                if (!value)
                {
                    return value.status();
                }
                if (value.value().size() != state_.auxiliary_vars.size())
                {
                    return Status{ErrorCode::DimensionMismatch, "Auxiliary map initial dimension mismatch"};
                }
                x.segment(prepared_.layout.auxiliary_offset, value.value().size()) = value.value();
            }
            if (!detail::allFinite(x))
            {
                return Status{ErrorCode::NumericalFailure, "Initial decision coordinates are nonfinite"};
            }
            return x;
        }

        /** @brief Validate reference topology and numerical options without changing workspace state.
         * @param problem Physical input with durations in seconds and waypoints in caller coordinates.
         * @param options Fixed integration and built-in cost settings.
         * @return Success or the first invalid-input/dimension status; maps are checked during layout setup.
         */
        static Status validateProblem(const Problem &problem, const OptimizerOptions &options)
        {
            if (problem.durations.empty() ||
                problem.durations.size() >
                    static_cast<std::size_t>(std::numeric_limits<int>::max() / Spline::kCoefficientCount))
            {
                return error(ErrorCode::InvalidInput, "Invalid segment count");
            }
            const int segment_count = static_cast<int>(problem.durations.size());
            if (problem.waypoints.rows() != segment_count + 1 || problem.waypoints.cols() != DIM)
            {
                return error(ErrorCode::DimensionMismatch,
                             "Waypoint shape must be (segments + 1) by dimension");
            }
            if (!detail::allFinite(problem.waypoints) || !finiteBoundary(problem.boundary) ||
                !std::isfinite(problem.start_time))
            {
                return error(ErrorCode::InvalidInput, "Nonfinite reference state");
            }
            for (double duration : problem.durations)
            {
                if (!std::isfinite(duration) || duration <= 0.0)
                {
                    return error(ErrorCode::InvalidInput, "Durations must be finite and positive");
                }
            }
            if (options.integration_steps <= 0 ||
                options.integration_steps == std::numeric_limits<int>::max() ||
                !std::isfinite(options.energy_weight) || options.energy_weight < 0.0 ||
                !std::isfinite(options.duration_weight) || options.duration_weight < 0.0)
            {
                return error(ErrorCode::InvalidInput, "Invalid integration steps or cost weight");
            }

            return Status::success();
        }

        /** @brief Expand the active mask and assign each decision coordinate a fixed offset.
         * @return Success or invalid mask/map dimensions; requires a validated prepared problem.
         * @note May allocate layout storage and call user maps; no numerical candidate is built.
         */
        Status prepareDecisionLayout()
        {
            const int segment_count = prepared_.num_segments;
            auto &mask = prepared_.options.mask;
            if (mask.durations.empty())
            {
                mask.durations.assign(segment_count, 1);
            }
            if (mask.waypoints.empty())
            {
                mask.waypoints.assign(segment_count + 1, 1);
                mask.waypoints.front() = 0;
                mask.waypoints.back() = 0;
            }
            if (mask.durations.size() != static_cast<std::size_t>(segment_count) ||
                mask.waypoints.size() != static_cast<std::size_t>(segment_count + 1))
            {
                return error(ErrorCode::DimensionMismatch, "Optimization mask does not match topology");
            }
            if constexpr (Spline::kDegree < 5)
            {
                if (mask.start.a || mask.end.a)
                {
                    return error(ErrorCode::InvalidInput, "This spline has no acceleration boundary variables");
                }
            }
            if constexpr (Spline::kDegree < 7)
            {
                if (mask.start.j || mask.end.j)
                {
                    return error(ErrorCode::InvalidInput, "This spline has no jerk boundary variables");
                }
            }

            auto &layout = prepared_.layout;
            layout.durations.clear();
            layout.waypoints.clear();
            std::int64_t offset = 0;
            for (int i = 0; i < segment_count; ++i)
            {
                if (mask.durations[i])
                {
                    layout.durations.push_back({i, static_cast<int>(offset++)});
                }
            }
            for (int i = 0; i <= segment_count; ++i)
            {
                if (!mask.waypoints[i])
                {
                    continue;
                }
                const int dof = spaceMap().dimension(i);
                if (dof <= 0 || offset + dof > std::numeric_limits<int>::max())
                {
                    return error(ErrorCode::InvalidInput, "Invalid spatial decision dimension");
                }
                layout.waypoints.push_back({i, static_cast<int>(offset), dof});
                offset += dof;
            }
            layout.boundary_offset = static_cast<int>(offset);
            forEachBoundary(prepared_.problem.boundary,
                            [&](const auto &)
                            {
                                offset += DIM;
                            });
            const int auxiliary = auxiliaryDimension();
            if (auxiliary < 0 || offset + auxiliary > std::numeric_limits<int>::max())
            {
                return error(ErrorCode::InvalidInput, "Invalid auxiliary decision dimension");
            }
            layout.auxiliary_offset = static_cast<int>(offset);
            layout.dimension = static_cast<int>(offset + auxiliary);
            return Status::success();
        }

        /** @brief Allocate evaluation buffers and precompute the normalized quadrature basis.
         * @return Success or an unsupported sample-count status; requires a valid decision layout.
         * @param packing Optional layout for contiguous integral basis blocks.
         * @note Mutates owned storage during preparation only; evaluation reuses these buffers.
         */
        Status prepareEvaluationStorage(BasisPacking packing)
        {
            const int segment_count = prepared_.num_segments;
            const auto &options = prepared_.options;
            const int auxiliary = prepared_.layout.dimension - prepared_.layout.auxiliary_offset;
            const std::int64_t total_samples =
                static_cast<std::int64_t>(segment_count) * (options.integration_steps + 1);
            if (total_samples > std::numeric_limits<int>::max())
            {
                return error(ErrorCode::ResourceLimit, "Sample count exceeds supported indices");
            }
            const std::int64_t sample_count = prepared_.sample_capability ? total_samples : 0;

            prepared_.nodes.resize(static_cast<std::size_t>(options.integration_steps) + 1);
            for (int k = 0; k <= options.integration_steps; ++k)
            {
                auto &node = prepared_.nodes[k];
                node.alpha = static_cast<double>(k) / options.integration_steps;
                node.weight = (k == 0 || k == options.integration_steps) ? 0.5 : 1.0;
                node.measure_partial = node.weight / options.integration_steps;

                using BasisRow = Eigen::Matrix<double, 1, Spline::kCoefficientCount>;
                BasisRow position;
                BasisRow velocity;
                BasisRow acceleration;
                BasisRow jerk;
                BasisRow snap;
                BasisRow crackle;
                Spline::computeBasisFunctions(node.alpha, position, velocity, acceleration, jerk, snap,
                                              crackle);
                node.basis << position, velocity, acceleration, jerk, snap;
                node.state_basis = node.basis.template topRows<kJerk + 1>();
            }

            // Pack complete blocks only. Recording and incomplete tails use the regular node array.
            prepared_.packing = prepared_.sample_capability ? BasisPacking::None : packing;
            const bool positions = prepared_.packing == BasisPacking::Positions;
            const int lanes = positions ? kBlockRows : kPairSize;
            const auto blocks = prepared_.packing == BasisPacking::None ? 0 : prepared_.nodes.size() / lanes;
            prepared_.basis_blocks.resize(blocks);
            for (std::size_t block = 0; block < blocks; ++block)
            {
                auto &basis = prepared_.basis_blocks[block];
                for (int lane = 0; lane < lanes; ++lane)
                {
                    const auto &node = prepared_.nodes[block * lanes + lane];
                    if (positions)
                    {
                        basis.row(lane) = node.basis.row(kPosition);
                    }
                    else
                    {
                        basis.template middleRows<kStateRows>(lane * kStateRows) = node.state_basis;
                    }
                }
            }
            buffers_.prepare(segment_count, auxiliary, static_cast<Eigen::Index>(sample_count));
            if (prepared_.sample_capability)
            {
                // Seed even reused records. A new mesh can have the same total number of nodes.
                for (int segment = 0; segment < segment_count; ++segment)
                {
                    for (int step = 0; step <= options.integration_steps; ++step)
                    {
                        const int index = segment * (options.integration_steps + 1) + step;
                        auto &sample = buffers_.integral_samples[index];
                        sample.point = integralPoint(segment, step, 0.0, 0.0, 0.0);
                        sample.trap_weight = prepared_.nodes[step].weight;
                    }
                }
            }

            // Fixed parameters are initialized once; only auxiliary maps can later change them.
            state_.durations = prepared_.problem.durations;
            state_.waypoints = prepared_.problem.waypoints;
            state_.bc = prepared_.problem.boundary;
            state_.start_time = prepared_.problem.start_time;
            if constexpr (has_auxiliary)
            {
                state_.mapped_durations.resize(prepared_.layout.durations.size());
            }
            state_.auxiliary_vars.resize(auxiliary);
            return Status::success();
        }

        /** @brief Prepare owned input, decision layout, reusable storage and the initial candidate.
         * @param problem Physical reference input, copied before changing potentially aliased state.
         * @param options Fixed integration and energy settings.
         * @param need_samples Whether the objective requires recorded sample storage.
         * @param packing Optional basis layout selected by the integrand derivative order.
         * @return Success or a preparation failure that leaves no usable candidate.
         * @note Requires exclusive access; allocation and user map exceptions follow prepare().
         */
        Status prepareImpl(const Problem &problem, const OptimizerOptions &options, bool need_samples,
                           BasisPacking packing)
        {
            // Snapshot first: callers may pass this optimizer's current problem view.
            Problem snapshot = problem;
            prepared_.status = {ErrorCode::NotPrepared, "Optimizer is not prepared"};
            const Status input = validateProblem(snapshot, options);
            if (!input)
            {
                return failPreparation(input);
            }
            prepared_.problem = std::move(snapshot);
            prepared_.num_segments = static_cast<int>(prepared_.problem.durations.size());
            prepared_.options = options;
            prepared_.sample_capability = need_samples || options.record_samples;

            // Resolve maps and offsets before sizing the buffers consumed by evaluation.
            const Status layout = prepareDecisionLayout();
            if (!layout)
            {
                return failPreparation(layout);
            }
            const Status storage = prepareEvaluationStorage(packing);
            if (!storage)
            {
                return failPreparation(storage);
            }

            // Encode once and build the initial candidate through the same path as later trials.
            auto initial = encodeInitialGuess();
            if (!initial)
            {
                return failPreparation(initial.status());
            }
            prepared_.initial_variables = std::move(initial).value();
            const Status built = buildCandidate(prepared_.initial_variables);
            if (!built)
            {
                return failPreparation(built);
            }
            return prepared_.status = Status::success();
        }

        /** @brief Reject malformed decisions without discarding the prepared workspace.
         * @param x Decision coordinates in the prepared layout.
         * @return Success or an unprepared, wrong-size or nonfinite-input error.
         */
        Status validateDecision(const Eigen::VectorXd &x)
        {
            if (!isPrepared())
            {
                return prepared_.status;
            }
            if (x.size() != decisionDimension())
            {
                state_.spline.invalidate();
                return error(ErrorCode::DimensionMismatch, "Decision vector has wrong size");
            }
            if (!detail::allFinite(x))
            {
                state_.spline.invalidate();
                return error(ErrorCode::InvalidInput, "Nonfinite decision vector");
            }
            return Status::success();
        }

        /** @brief Decode trusted decision coordinates and construct one trial trajectory.
         * @param x Finite decision vector matching the prepared layout; checked by the entry point.
         * @return Success, or an explicit map, duration-domain, knot or factorization failure.
         * @pre Successful spatial/auxiliary maps preserve declared shapes and prepared topology.
         * @note Requires exclusive optimizer access. Failure invalidates the candidate spline.
         */
        Status buildCandidate(const Eigen::VectorXd &x)
        {
            const auto reject = [&](Status status)
            {
                state_.spline.invalidate();
                return status;
            };

            // Auxiliary maps may modify even fixed coordinates, so restore those inputs per trial.
            if constexpr (has_auxiliary)
            {
                const auto &reference = prepared_.problem;
                state_.durations = reference.durations;
                state_.waypoints = reference.waypoints;
                state_.bc = reference.boundary;
                state_.start_time = reference.start_time;
            }

            for (const auto &variable : prepared_.layout.durations)
            {
                auto value = timeMap().forward(x(variable.offset));
                if (const auto status = detail::mappingStatus(value); !status)
                {
                    return reject(status);
                }
                const double duration = detail::mappingValue(value);
                if (!(duration > 0.0) || !std::isfinite(duration))
                {
                    return reject({ErrorCode::NumericalFailure, "Mapped duration must be finite and positive",
                                   variable.segment_index});
                }
                state_.durations[variable.segment_index] = duration;
                if constexpr (has_auxiliary)
                {
                    state_.mapped_durations(variable.offset) = duration;
                }
            }

            for (const auto &variable : prepared_.layout.waypoints)
            {
                auto point = spaceMap().forward(x.segment(variable.offset, variable.dof), variable.point_index);
                if (const auto status = detail::mappingStatus(point); !status)
                {
                    return reject(status);
                }
                if (detail::mappingValue(point).size() != DIM)
                {
                    return reject({ErrorCode::DimensionMismatch, "Spatial map output size mismatch",
                                   variable.point_index});
                }
                state_.waypoints.row(variable.point_index) = detail::mappingValue(point).transpose();
            }

            // Boundary coordinates follow the active waypoints in the prepared layout.
            int offset = prepared_.layout.boundary_offset;
            forEachBoundary(state_.bc,
                            [&](auto &value)
                            {
                                value = x.template segment<DIM>(offset);
                                offset += DIM;
                            });
            if constexpr (has_auxiliary)
            {
                state_.auxiliary_vars =
                    x.segment(prepared_.layout.auxiliary_offset, state_.auxiliary_vars.size());
                MutableParameters<Spline> state{state_.durations, state_.waypoints, state_.bc,
                                                state_.start_time};
                if (const auto status = auxiliaryMap().apply(state_.auxiliary_vars, state); !status)
                {
                    return reject(status);
                }
            }

            // The spline verifies the resulting topology and time axis after all maps have run.
            return state_.spline.update(state_.durations, state_.waypoints, state_.start_time, state_.bc);
        }

    public:
        /** @brief Create an exclusive workspace awaiting prepare(). */
        SplineOptimizer() = default;

        /** @brief Own maps by value, or borrow an explicitly wrapped longer-lived parameterization.
         * @param parameterization Maps owned by value or explicitly borrowed for the lifetime of this solve.
         */
        explicit SplineOptimizer(Parameterization parameterization)
            : parameterization_(std::move(parameterization))
        {
        }

        /** @brief Disable copying of the exclusive workspace. */
        SplineOptimizer(const SplineOptimizer &) = delete;

        /** @brief Disable copying of the exclusive workspace. */
        SplineOptimizer &operator=(const SplineOptimizer &) = delete;

        /** @brief Transfer the solve and invalidate all prior views; the source becomes unprepared.
         * @param[in,out] other Source object. Moving invalidates its views and resets its state.
         */
        SplineOptimizer(SplineOptimizer &&other)
            : parameterization_(std::move(other.parameterization_)), prepared_(std::move(other.prepared_)),
              state_(std::move(other.state_)), buffers_(std::move(other.buffers_))
        {
            other.prepared_.status = {ErrorCode::NotPrepared, "Optimizer is not prepared"};
            other.state_ = WorkingState{};
        }

        /** @brief Transfer ownership and invalidate all earlier borrowed views.
         * @param[in,out] other Source object. Moving invalidates its views and resets its state.
         * @return Reference to this object.
         */
        SplineOptimizer &operator=(SplineOptimizer &&other)
        {
            if (this != &other)
            {
                parameterization_ = std::move(other.parameterization_);
                prepared_ = std::move(other.prepared_);
                state_ = std::move(other.state_);
                buffers_ = std::move(other.buffers_);
                other.prepared_.status = {ErrorCode::NotPrepared, "Optimizer is not prepared"};
                other.state_ = WorkingState{};
            }
            return *this;
        }

        /** @brief Prepare the initial trial with default options.
         * @param problem Physical input with durations in seconds, copied before preparation.
         * @param objective Objective whose type determines the required sampling buffers.
         * @return Success or a validation, mapping or construction failure. Failure withdraws the workspace.
         */
        template <class Objective,
                  std::enable_if_t<!std::is_same_v<detail::Plain<Objective>, OptimizerOptions>, int> = 0>
        Status prepare(const Problem &problem, const Objective &objective)
        {
            return prepare(problem, OptimizerOptions{}, objective);
        }

        /** @brief Prepare all library storage needed by the objective; no objective reference is retained.
         * @param problem Physical input with durations in seconds, copied before preparation.
         * @param options Fixed quadrature, cost weights, recording policy and coordinate mask.
         * @param objective Objective whose type determines the required sampling buffers.
         * @return Success or a validation, mapping or construction failure. Failure withdraws the workspace.
         */
        template <class Objective>
        Status prepare(const Problem &problem, const OptimizerOptions &options, const Objective &objective)
        {
            using O = detail::Plain<Objective>;
            validateObjective<O>();
            BasisPacking packing = BasisPacking::None;
            if constexpr (IntegralStage<O>::valid)
            {
                using Cost = detail::Plain<decltype(detail::unwrap(objective.integral))>;
                constexpr int order = detail::IntegralDerivativeOrder<Cost>::value;
                if constexpr (order == kPosition)
                {
                    packing = BasisPacking::Positions;
                }
                else if constexpr (kPackStatePairs<order>)
                {
                    packing = BasisPacking::StatePairs;
                }
            }
            return prepareImpl(problem, options, SampleStage<O>::present, packing);
        }

        /** @brief Check whether the layout and initial candidate were prepared.
         * @return True if the workspace can accept new trials.
         */
        bool isPrepared() const noexcept
        {
            return static_cast<bool>(prepared_.status);
        }

        /** @brief Count active and auxiliary coordinates.
         * @return Size of the decision vector, zero before preparation.
         */
        int decisionDimension() const noexcept
        {
            return isPrepared() ? prepared_.layout.dimension : 0;
        }

        /** @brief Borrow the original physical input.
         * @return Read-only reference until preparation, movement or destruction.
         */
        const Problem &problem() const & noexcept
        {
            return prepared_.problem;
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        const Problem &problem() const && noexcept = delete;

        /** @brief Borrow the ordering of decision coordinates.
         * @return Read-only layout until preparation, movement or destruction.
         */
        const DecisionLayout &layout() const & noexcept
        {
            return prepared_.layout;
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        const DecisionLayout &layout() const && noexcept = delete;

        /** @brief Inspect the expanded selection of direct variables.
         * @return Read-only mask until preparation, movement or destruction.
         */
        const OptimizationMask &activeMask() const & noexcept
        {
            return prepared_.options.mask;
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        const OptimizationMask &activeMask() const && noexcept = delete;

        /** @brief Borrow the last built polynomial; inspect evaluation/update status before use.
         * @note Any evaluation, preparation or movement invalidates previously obtained views/samplers.
         * @return Borrowed view valid until the next mutation or destruction.
         */
        const Polynomial &polynomial() const &
        {
            return state_.spline.polynomial();
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        const Polynomial &polynomial() const && = delete;

        /** @brief Save an independent snapshot of the last built candidate.
         * @return Polynomial owning its coefficients and breakpoints.
         */
        Polynomial copyPolynomial() const
        {
            return polynomial();
        }

        /** @brief Borrow current physical parameters for diagnostics without exposing mutable storage.
         * @return Read-only references invalidated by evaluation, preparation, movement or destruction.
         * @note After a failed decode, values may be partial; the returned evaluation status determines validity.
         *       Inspect the original decision vector when replaying a rejected candidate.
         */
        ParameterView<Spline> parameters() const &
        {
            return parameterView();
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        ParameterView<Spline> parameters() const && = delete;

        /** @brief Return unweighted minimum-derivative energy of the last constructed trajectory.
         * @return Finite energy in physical-time units, or an explicit state/numerical failure.
         * @note Read-only and allocation-free; a valid trial is not necessarily an accepted solution.
         */
        StatusOr<double> energy() const
        {
            if (!state_.spline.isValid())
            {
                return Status{ErrorCode::InvalidState, "Energy requires a valid candidate"};
            }
            const double value = state_.spline.energy();
            if (!std::isfinite(value))
            {
                return Status{ErrorCode::NumericalFailure, "Nonfinite spline energy"};
            }
            return value;
        }

        /** @brief Borrow records from the latest successful recording evaluation; otherwise empty.
         * @return Read-only samples or an empty buffer. The next trial invalidates this view.
         */
        const SampleBuffer &recordedSamples() const & noexcept
        {
            static const SampleBuffer empty;
            return isPrepared() && buffers_.samples_valid ? buffers_.integral_samples : empty;
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        const SampleBuffer &recordedSamples() const && noexcept = delete;

        /** @brief Copy the initial coordinates encoded once during preparation.
         * @return Owning vector, independent of subsequent trial evaluations and caller edits.
         * @pre prepare() succeeded and isPrepared() remains true; checked by assertion.
         * @note Allocates the returned vector. Rejected trials do not invalidate preparation;
         *       failed preparation and moving from the optimizer invalidate this precondition.
         */
        Eigen::VectorXd initialGuess() const
        {
            assert(isPrepared() && "Prepare the optimizer before requesting an initial guess");
            return prepared_.initial_variables;
        }

        /** @brief Rebuild a candidate without evaluating costs; use the solver's final accepted vector after solving.
         * @param x Accepted coordinates, not necessarily the solver's final trial callback.
         * @return Failure invalidates the working polynomial; its storage and preparation remain reusable.
         */
#if defined(__GNUC__) || defined(__clang__)
        __attribute__((noinline))
#endif
        Status update(const Eigen::VectorXd &x)
        {
            buffers_.samples_valid = false;
            if (const auto status = validateDecision(x); !status)
            {
                return status;
            }
            return buildCandidate(x);
        }

        /** @brief Evaluate one candidate with statically bound named objective stages.
         * @param x Prepared-size finite decision vector.
         * @param[out] gradient Owning decision gradient; resized as needed and cleared on failure. Must not alias x.
         * @param[in,out] objective Named cost members borrowed only for this synchronous call.
         * @param executor Segment executor; parallel calls require a thread-safe integral member.
         * @return Finite cost and success, or infinity with a failure status.
         * @note Prepared fixed-topology evaluation reuses storage; an unmatched owning output may allocate. User callbacks own their allocation
         *       and exception behavior. Preparation must include the objective, with default or explicit options.
         */
        template <class Objective, class Executor = SerialExecutor>
        EvaluationResult evaluate(const Eigen::VectorXd &x, Eigen::VectorXd &gradient, Objective &objective,
                                  const Executor &executor = {})
        {
            buffers_.samples_valid = false;
            using O = detail::Plain<Objective>;
            validateObjective<O>();
            if (isPrepared())
            {
                gradient.resize(decisionDimension());
            }
            if (const auto status = validateDecision(x); !status)
            {
                return failEvaluation(status, gradient);
            }
            if constexpr (SampleStage<O>::present)
            {
                if (!prepared_.sample_capability)
                {
                    return failEvaluation(
                        error(ErrorCode::SamplingNotPrepared,
                              "Prepare with the objective before evaluating its sample stage"),
                        gradient);
                }
            }

            // Decode once, then accumulate all independent coefficient/time partials before the adjoint.
            gradient.setZero();
            const Status built = buildCandidate(x);
            if (!built)
            {
                return failEvaluation(built, gradient);
            }

            // Integration overwrites every segment. Other stages add to initialized buffers.
            constexpr bool needs_integral = IntegralStage<O>::present;
            if constexpr (!needs_integral)
            {
                if constexpr (SampleStage<O>::present || CoefficientStage<O>::present)
                {
                    buffers_.grad_coeffs.setZero();
                }
                buffers_.grad_times.setZero();
            }
            buffers_.grad_start_time = 0.0;
            double cost = 0.0;
            if (const auto status = accumulateCoefficientCosts(objective, executor, cost); !status)
            {
                return failEvaluation(status, gradient);
            }

            // A norm can underflow. Only skip the adjoint when every coefficient partial is exactly zero.
            bool needs_adjoint = false;
            if constexpr (needs_integral || SampleStage<O>::present || CoefficientStage<O>::present)
            {
                needs_adjoint = (buffers_.grad_coeffs.array() != 0.0).any();
            }
            if (needs_adjoint)
            {
                state_.spline.backward(buffers_.grad_coeffs, buffers_.grad_times, buffers_.grads);
            }
            else
            {
                detail::initializeGradients(buffers_.grad_times, buffers_.grads);
            }

            // Physical costs and auxiliary maps act before ordinary time/space coordinate pullbacks.
            cost += accumulateEnergy();
            if (const auto status = accumulateParameterCosts(objective, cost, gradient); !status)
            {
                return failEvaluation(status, gradient);
            }
            if (const auto status = writeDecisionGradient(x, gradient); !status)
            {
                return failEvaluation(status, gradient);
            }

            // Direct decision penalties add to the mapped gradient; publish only finite results.
            if constexpr (DecisionStage<O>::valid)
            {
                const auto result = detail::toEvaluationResult(objective.decision(
                    DecisionView{x, prepared_.layout}, Eigen::Ref<Eigen::VectorXd>(gradient)));
                if (!result)
                {
                    return failEvaluation(result.status, gradient);
                }
                cost += result.cost;
            }
            if (!std::isfinite(cost) || !detail::allFinite(gradient) ||
                !std::isfinite(buffers_.grad_start_time))
            {
                return failEvaluation(
                    error(ErrorCode::NumericalFailure, "Nonfinite objective or decision gradient"), gradient);
            }
            return {cost, Status::success()};
        }

    private:
        /** @brief Accumulate integral, sample and coefficient costs before the spline adjoint.
         * @param[in,out] objective Statically bound callbacks borrowed for this evaluation only.
         * @param executor Segment executor; parallel integral callbacks must be thread-safe.
         * @param[in,out] cost Running scalar objective. Integration overwrites its buffers before later stages add to them.
         * @note Uses the current candidate and prepared buffers; no library allocation occurs.
         * @return Success with the documented output, or an explicit input/state/numerical failure.
         */
        template <class Objective, class Executor>
        Status accumulateCoefficientCosts(Objective &objective, const Executor &executor, double &cost)
        {
            using O = detail::Plain<Objective>;
            const bool record_samples = SampleStage<O>::present || prepared_.options.record_samples;
            constexpr bool needs_integral = IntegralStage<O>::present;
            if constexpr (needs_integral)
            {
                const auto result = evaluateIntegral(objective, executor, record_samples);
                if (!result)
                {
                    return result.status;
                }
                cost += result.cost;
            }
            else if (record_samples)
            {
                recordSamples(executor);
            }
            if constexpr (SampleStage<O>::valid)
            {
                buffers_.sample_position_grad_buffer.setZero();
                buffers_.sample_time_grad_buffer.setZero();
                SampleGradientView<Spline> output{buffers_.sample_position_grad_buffer,
                                                  buffers_.sample_time_grad_buffer};
                const auto result =
                    detail::toEvaluationResult(objective.sample(buffers_.integral_samples, output));
                if (!result)
                {
                    return result.status;
                }
                cost += result.cost;
                accumulateSampleCostGradients();
            }
            if constexpr (CoefficientStage<O>::valid)
            {
                auto input = parameterView();
                CoefficientGradientView<Spline> output{buffers_.grad_coeffs, buffers_.grad_times,
                                                       buffers_.grad_start_time};
                const auto result = detail::toEvaluationResult(objective.coefficient(input, output));
                if (!result)
                {
                    return result.status;
                }
                cost += result.cost;
            }
            return Status::success();
        }

        /** @brief Add physical-parameter costs and reverse auxiliary maps after the spline adjoint.
         * @param[in,out] objective Borrowed callbacks for direct physical-parameter costs.
         * @param[in,out] cost Additive scalar objective.
         * @param[in,out] gradient Pre-sized decision gradient; writes only auxiliary coordinates here.
         * @note Mutates owned physical gradients before ordinary time/space map pullbacks.
         * @return Success with the documented output, or an explicit input/state/numerical failure.
         */
        template <class Objective>
        Status accumulateParameterCosts(Objective &objective, double &cost, Eigen::VectorXd &gradient)
        {
            using O = detail::Plain<Objective>;
            const double duration_weight = prepared_.options.duration_weight;
            if (duration_weight != 0.0)
            {
                buffers_.grads.durations.array() += duration_weight;
                cost +=
                    duration_weight * std::accumulate(state_.durations.begin(), state_.durations.end(), 0.0);
            }
            if constexpr (ParameterStage<O>::valid)
            {
                auto input = parameterView();
                auto output = parameterGradient();
                const auto result = detail::toEvaluationResult(objective.parameter(input, output));
                if (!result)
                {
                    return result.status;
                }
                cost += result.cost;
            }

            if constexpr (has_auxiliary)
            {
                buffers_.auxiliary_grad_buffer.setZero();
                auto input = parameterView();
                auto output = parameterGradient();
                const Status status =
                    auxiliaryMap().backward(state_.auxiliary_vars, input, output,
                                            Eigen::Ref<Eigen::VectorXd>(buffers_.auxiliary_grad_buffer));
                if (!status)
                {
                    return status;
                }
                gradient.segment(prepared_.layout.auxiliary_offset, buffers_.auxiliary_grad_buffer.size()) =
                    buffers_.auxiliary_grad_buffer;
            }
            return Status::success();
        }

        /** @brief Dispatch to the integrand's compile-time derivative order.
         * @param[in,out] objective Borrowed callbacks for this synchronous evaluation.
         * @param executor Synchronous segment executor. Parallel calls require a thread-safe integrand.
         * @param record_samples Whether to retain positions and velocities for later stages.
         * @return Integral cost or the first callback error in segment order.
         */
        template <class Objective, class Executor>
        EvaluationResult evaluateIntegral(Objective &objective, const Executor &executor, bool record_samples)
        {
            using O = detail::Plain<Objective>;
            EvaluationResult result{0.0, Status::success()};
            if constexpr (IntegralStage<O>::valid)
            {
                auto &integral = detail::unwrap(objective.integral);
                using Cost = detail::Plain<decltype(integral)>;
                constexpr int order = detail::IntegralDerivativeOrder<Cost>::value;
                static_assert(order >= 0 && order <= 4,
                              "Integral kDerivativeOrder must be between zero and four");
                if constexpr (order >= 0 && order <= 4)
                {
                    result = accumulateIntegralCost<order>(integral, record_samples, executor);
                    buffers_.samples_valid = record_samples && result.status.ok();
                }
            }
            return result;
        }

        /** @brief Add energy directly to the prepared physical gradients.
         * @return Weighted energy; the candidate was successfully built before this stage.
         * @note No temporary gradient, resizing, or repeated runtime validity check.
         */
        double accumulateEnergy()
        {
            const double weight = prepared_.options.energy_weight;
            if (weight == 0.0)
            {
                return 0.0;
            }
            return state_.spline.energyAndGradientAdd(buffers_.grads, weight);
        }

        /** @brief Map one physical waypoint gradient into its decision slice.
         * @param variable Layout of this waypoint in the decision vector.
         * @param x Original decision coordinates.
         * @param physical Physical position gradient.
         * @param[out] gradient Pre-sized output. Only the current waypoint slice is written.
         * @return Success or the spatial map's original domain error.
         * @note Isolate dynamic user maps on GCC to avoid spurious wide-load warnings for fixed Eigen vectors.
         */
#if defined(__GNUC__) && __GNUC__ >= 15 && defined(__AVX512F__) && !defined(__clang__)
        __attribute__((noinline))
#endif
        Status writePointGradient(const PointVariable &variable, const Eigen::VectorXd &x,
                                  const Vector &physical, Eigen::VectorXd &gradient) const
        {
            return detail::invokeMapping(
                [&]
                {
                    return spaceMap().backward(x.segment(variable.offset, variable.dof), physical,
                                               variable.point_index,
                                               gradient.segment(variable.offset, variable.dof));
                });
        }

        /** @brief Pull physical derivatives back through the ordinary parameter maps.
         * @param x Original decision coordinates matching the layout.
         * @param[in,out] gradient Pre-sized decision gradient. The auxiliary slice is preserved.
         * @return Success or a rejected map status.
         */
        Status writeDecisionGradient(const Eigen::VectorXd &x, Eigen::VectorXd &gradient) const
        {
            const auto &physical_gradients = buffers_.grads;
            for (const auto &variable : prepared_.layout.durations)
            {
                const double tau = x(variable.offset);
                // Auxiliary pullbacks return derivatives in the original mapped coordinates.
                // A time map using its physical argument must see the duration before apply().
                double mapped_duration = state_.durations[variable.segment_index];
                if constexpr (has_auxiliary)
                {
                    mapped_duration = state_.mapped_durations(variable.offset);
                }
                const auto result = timeMap().backward(tau, mapped_duration,
                                                       physical_gradients.durations(variable.segment_index));
                if (const auto status = detail::mappingStatus(result); !status)
                {
                    return status;
                }
                gradient(variable.offset) = detail::mappingValue(result);
            }

            for (const auto &variable : prepared_.layout.waypoints)
            {
                if constexpr (std::is_same_v<detail::Plain<decltype(spaceMap())>, IdentitySpatialMap<DIM>>)
                {
                    gradient.template segment<DIM>(variable.offset) =
                        physical_gradients.waypoints.row(variable.point_index).transpose();
                    continue;
                }
                const Vector physical = physical_gradients.waypoints.row(variable.point_index).transpose();
                const auto status = writePointGradient(variable, x, physical, gradient);
                if (!status)
                {
                    return status;
                }
            }

            // Boundary coordinates follow the active waypoints in the prepared layout.
            int offset = prepared_.layout.boundary_offset;
            forEachBoundary(physical_gradients.boundary,
                            [&](const auto &value)
                            {
                                gradient.template segment<DIM>(offset) = value;
                                offset += DIM;
                            });
            return Status::success();
        }

        /** @brief Reverse recorded position/trajectory-time partials into owned coefficient/time buffers.
         * @note Requires sample-capable preparation and callback outputs with their fixed shapes.
         *       Reuses exclusive buffers without allocation; explicit time partials are always accumulated.
         */
        void accumulateSampleCostGradients()
        {
            const int nodes = prepared_.options.integration_steps + 1;
            for (int segment = 0; segment < prepared_.num_segments; ++segment)
            {
                const int base = segment * Spline::kCoefficientCount;
                auto coefficients = buffers_.grad_coeffs.template middleRows<Spline::kCoefficientCount>(base);
                double duration_partial = buffers_.grad_times(segment);
                double time_partial = 0.0;
                for (int step = 0; step < nodes; ++step)
                {
                    const int index = segment * nodes + step;
                    const auto &sample = buffers_.integral_samples[index];
                    const auto position_partial = buffers_.sample_position_grad_buffer.row(index);
                    // Exact component tests preserve tiny nonzero partials and propagate NaNs.
                    if ((position_partial.array() != 0.0).any())
                    {
                        coefficients.noalias() += sample.b_p.transpose() * position_partial;
                        duration_partial += position_partial.dot(sample.v) * sample.point.alpha;
                    }

                    const double explicit_time = buffers_.sample_time_grad_buffer(index);
                    duration_partial += explicit_time * sample.point.alpha;
                    time_partial += explicit_time;
                }
                buffers_.grad_times(segment) = duration_partial;
                buffers_.trajectory_time_grad_buffer(segment) = time_partial;
            }

            accumulateTrajectoryTimeGradients();
        }

        /** @brief Reverse explicit trajectory-time partials to earlier durations and the common start time.
         * @note Each buffer entry sums the current stage's partials within one segment. Called once
         *       per stage, after local-duration terms are added; preserves reverse accumulation order.
         */
        void accumulateTrajectoryTimeGradients()
        {
            double accumulator = 0.0;
            for (int i = prepared_.num_segments - 1; i > 0; --i)
            {
                accumulator += buffers_.trajectory_time_grad_buffer(i);
                buffers_.grad_times(i - 1) += accumulator;
            }
            buffers_.grad_start_time += accumulator + buffers_.trajectory_time_grad_buffer(0);
        }

        /** @brief Express a segment's coefficients on the unit time interval.
         * @param segment Valid candidate segment index.
         * @param[out] coefficients Fixed-size normalized coefficient block.
         * @param[out] powers Ascending physical duration powers used by the pullback and records.
         * @note Reads the current candidate only; separate outputs permit parallel segment execution.
         */
        void prepareIntegralSegment(int segment, SegmentCoefficients &coefficients, SegmentPowers &powers) const
        {
            const double duration = state_.durations[segment];
            powers(0) = 1.0;
            for (int k = 1; k < Spline::kCoefficientCount; ++k)
            {
                powers(k) = powers(k - 1) * duration;
            }
            const auto source =
                state_.spline.polynomial().coefficients().template middleRows<Spline::kCoefficientCount>(
                    segment * Spline::kCoefficientCount);
            for (int k = 0; k < Spline::kCoefficientCount; ++k)
            {
                coefficients.row(k) = powers(k) * source.row(k);
            }
        }

        /** @brief Store one prepared quadrature point for a later sample cost or diagnostics.
         * @param point Physical location with its segment and quadrature indices.
         * @param powers Duration powers mapping the position basis to physical time.
         * @param position Physical position.
         * @param velocity Physical velocity per second.
         * @note Writes one disjoint record in preallocated storage; no shared accumulation.
         */
        void recordSample(const IntegralPointInfo &point, const SegmentPowers &powers, const Vector &position,
                          const Vector &velocity)
        {
            auto &sample =
                buffers_.integral_samples[point.segment_index * (point.step_count + 1) + point.step_index];
            // A rejected integral can leave a partially updated segment. Cache by node so retries are safe.
            if (sample.point.segment_duration != point.segment_duration)
            {
                sample.point.segment_duration = point.segment_duration;
                sample.point.step_size = point.step_size;
                sample.point.segment_time = point.segment_time;
                sample.b_p =
                    prepared_.nodes[point.step_index].basis.row(kPosition).array() * powers.transpose().array();
            }
            // Earlier segments can shift the absolute time even when the local duration is unchanged.
            sample.point.trajectory_time = point.trajectory_time;
            sample.p = position;
            sample.v = velocity;
        }

        /** @brief Attach the same physical time coordinates to recorded and integrated samples.
         * @param segment Source segment index.
         * @param step Node index, including both endpoints.
         * @param duration_s Positive physical duration in seconds.
         * @param step_s Physical quadrature spacing in seconds.
         * @param start_s Segment start on the source timeline in seconds.
         * @return Independent point descriptor with normalized, local and absolute times.
         */
        IntegralPointInfo integralPoint(int segment, int step, double duration_s, double step_s,
                                        double start_s) const
        {
            const double alpha = prepared_.nodes[step].alpha;
            const double local_s = alpha * duration_s;
            return {segment,
                    prepared_.num_segments,
                    step,
                    prepared_.options.integration_steps,
                    alpha,
                    duration_s,
                    step_s,
                    local_s,
                    start_s + local_s};
        }

        /** @brief Record positions and velocities when no integral objective is present.
         * @param executor Segment executor with disjoint writes to prepared sample storage.
         * @note Requires a valid candidate and sample-capable preparation. No cost/gradient work occurs.
         */
        template <class Executor>
        void recordSamples(const Executor &executor)
        {
            const int steps = prepared_.options.integration_steps;
            const double inverse_steps = 1.0 / steps;
            const auto record_segment = [&](int segment)
            {
                SegmentCoefficients coefficients;
                SegmentPowers powers;
                prepareIntegralSegment(segment, coefficients, powers);
                const double duration_s = state_.durations[segment];
                const double step_s = duration_s * inverse_steps;
                const double start_s = state_.spline.breakpoints()[segment];

                // A sample cost only needs positions and the velocity used for time drift.
                for (int step = 0; step <= steps; ++step)
                {
                    const auto point = integralPoint(segment, step, duration_s, step_s, start_s);
                    const Eigen::Matrix<double, 2, DIM> values =
                        prepared_.nodes[step].basis.template topRows<2>() * coefficients;
                    recordSample(point, powers, values.row(kPosition).transpose(),
                                 values.row(kVelocity).transpose() / duration_s);
                }
            };
            executor(0, prepared_.num_segments, record_segment);
            buffers_.samples_valid = true;
        }

        /** @brief Per-segment partials in unit-interval coordinates, private to one worker. */
        struct IntegralAccumulator
        {
            SegmentCoefficients coefficients = SegmentCoefficients::Zero();
            double cost = 0.0;
            double duration_partial = 0.0;
            double explicit_time_partial = 0.0;

            /** @brief Add the measure, derivative scaling and explicit sample time terms.
             * @param node Unit-interval quadrature data.
             * @param weight Physical quadrature weight in seconds.
             * @param value Unweighted integrand.
             * @param time_partial Explicit derivative with respect to trajectory time.
             * @param scaling Sum of order times the state and partial dot product.
             */
            void addCost(const QuadratureNode &node, double weight, double value, double time_partial,
                         double scaling = 0.0)
            {
                cost += value * weight;
                duration_partial += (value - scaling) * node.measure_partial;
                duration_partial += time_partial * node.alpha * weight;
                explicit_time_partial += time_partial * weight;
            }
        };

        /** @brief Physical time factors for derivatives of the unit-interval polynomial. */
        struct DerivativeScales
        {
            double velocity;
            double acceleration;
            double jerk;
            double snap;

            /** @brief Compute reciprocal duration powers once per source segment.
             * @param inverse_s Reciprocal of the positive segment duration in seconds.
             */
            explicit DerivativeScales(double inverse_s)
                : velocity(inverse_s), acceleration(velocity * inverse_s), jerk(acceleration * inverse_s),
                  snap(jerk * inverse_s)
            {
            }
        };

        /** @brief Accumulate state partials for one node, including derivative scaling with duration.
         * @param node Unit-interval basis at the current sample.
         * @param state Physical state with derivatives in seconds.
         * @param partials Unweighted callback gradients through Order.
         * @param scale Inverse duration powers for this segment.
         * @param weight Quadrature weight in seconds.
         * @param[in,out] sum Accumulates coefficient partials in normalized coordinates.
         * @return Sum of order times derivative contracted with its partial, before measure scaling.
         */
        template <int Order>
        static double accumulateStatePartials(const QuadratureNode &node, const IntegralState<DIM> &state,
                                              const IntegralGradient<DIM> &partials,
                                              const DerivativeScales &scale, double weight,
                                              IntegralAccumulator &sum)
        {
            // Inactive constraints can still contribute cost and explicit time derivatives.
            // Compare components directly so even partials too small to square are preserved.
            if constexpr (Order >= kVelocity)
            {
                if ((partials.p.array() == 0.0).all() && (partials.v.array() == 0.0).all() &&
                    (Order < kAcceleration || (partials.a.array() == 0.0).all()) &&
                    (Order < kJerk || (partials.j.array() == 0.0).all()) &&
                    (Order < kSnap || (partials.s.array() == 0.0).all()))
                {
                    return 0.0;
                }
            }

            // At fixed normalized coefficients, the duration partial of derivative d is -d/T times its value.
            const auto addPartial = [&](int order, const Vector &partial, double factor)
            {
                sum.coefficients.noalias() +=
                    node.basis.row(order).transpose() * (factor * partial.transpose());
            };

            addPartial(kPosition, partials.p, weight);
            double derivative_scaling = 0.0;
            if constexpr (Order >= kVelocity)
            {
                addPartial(kVelocity, partials.v, weight * scale.velocity);
                derivative_scaling += kVelocity * partials.v.dot(state.v);
            }
            if constexpr (Order >= kAcceleration)
            {
                addPartial(kAcceleration, partials.a, weight * scale.acceleration);
                derivative_scaling += kAcceleration * partials.a.dot(state.a);
            }
            if constexpr (Order >= kJerk)
            {
                addPartial(kJerk, partials.j, weight * scale.jerk);
                derivative_scaling += kJerk * partials.j.dot(state.j);
            }
            if constexpr (Order >= kSnap)
            {
                addPartial(kSnap, partials.s, weight * scale.snap);
                derivative_scaling += kSnap * partials.s.dot(state.s);
            }
            return derivative_scaling;
        }

        /** @brief Preserve callback diagnostics and supply a missing global node index.
         * @param status Failed callback status.
         * @param point Current integration node, including both copies of shared endpoints.
         * @return Failure identifying the rejected node or the original user index.
         */
        static Status pointFailure(Status status, const IntegralPointInfo &point)
        {
            if (status.index < 0)
            {
                status.index = point.segment_index * (point.step_count + 1) + point.step_index;
            }
            return status;
        }

        /** @brief Evaluate one point and pull its partials back to normalized coefficients and time.
         * @param[in,out] integral Returns unweighted cost and physical partials. Parallel calls must be reentrant.
         * @param point Quadrature location on the source time axis, in seconds.
         * @param values Normalized state rows beginning with position.
         * @param coefficients Ascending powers used for the separate snap evaluation.
         * @param powers Duration powers for recording the physical position basis.
         * @param scale Inverse duration powers for this segment.
         * @param record Whether to retain this point in the segment's exclusive sample range.
         * @param[in,out] sum Cost and partials for this segment.
         * @return Success or the original callback failure.
         */
        template <int Order, class Integral, class Values>
        Status integratePoint(Integral &integral, const IntegralPointInfo &point, const Values &values,
                              const SegmentCoefficients &coefficients, const SegmentPowers &powers,
                              const DerivativeScales &scale, bool record, IntegralAccumulator &sum)
        {
            const auto &node = prepared_.nodes[point.step_index];
            IntegralState<DIM> state;
            state.p = values.row(kPosition).transpose();
            if (Order >= kVelocity || record)
            {
                // Recorded positions need velocity for the discrete sample time pullback.
                state.v = scale.velocity * values.row(kVelocity).transpose();
            }
            if constexpr (Order >= kAcceleration)
            {
                state.a = scale.acceleration * values.row(kAcceleration).transpose();
            }
            if constexpr (Order >= kJerk)
            {
                state.j = scale.jerk * values.row(kJerk).transpose();
            }
            if constexpr (Order >= kSnap)
            {
                state.s = scale.snap * (node.basis.row(kSnap) * coefficients).transpose();
            }

            // The callback supplies unweighted partials in physical time.
            IntegralGradient<DIM> partials;
            const auto result = detail::toEvaluationResult(integral(point, state, partials));
            if (!result)
            {
                return pointFailure(result.status, point);
            }

            const double weight = node.weight * point.step_size;
            const double derivative_scaling =
                accumulateStatePartials<Order>(node, state, partials, scale, weight, sum);

            sum.addCost(node, weight, result.cost, partials.trajectory_time, derivative_scaling);
            if (record)
            {
                recordSample(point, powers, state.p, state.v);
            }
            return Status::success();
        }

        /** @brief Evaluate eight packed basis rows with contiguous loads across states or samples.
         * @param basis Unit-interval rows for a full block.
         * @param coefficients Ascending normalized powers.
         * @return Values in the same row order as the prepared block.
         */
        static Eigen::Matrix<double, kBlockRows, DIM> evaluateBlock(const BasisBlock &basis,
                                                                    const SegmentCoefficients &coefficients)
        {
            using Values = Eigen::Matrix<double, kBlockRows, DIM>;
            Values values = Values::Zero();
            for (int power = 0; power < Spline::kCoefficientCount; ++power)
            {
                values.noalias() += basis.col(power) * coefficients.row(power);
            }
            return values;
        }

        /** @brief Integrate a full block of position-only queries without recording samples.
         * @param[in,out] integral Callback invoked once per lane in the original quadrature order.
         * @param coefficients Segment coefficients on the unit interval.
         * @param segment Source piece index.
         * @param first Index of the first quadrature node in the block.
         * @param[in,out] sum Private segment accumulator, discarded on callback failure.
         * @return Success or the first rejected callback with its absolute sample index.
         */
        template <class Integral>
        Status integratePositionBlock(Integral &integral, const SegmentCoefficients &coefficients, int segment,
                                      int first, IntegralAccumulator &sum)
        {
            // Contiguous basis columns evaluate several physical positions per vector instruction.
            const auto &basis = prepared_.basis_blocks[first / kBlockRows];
            using Values = Eigen::Matrix<double, kBlockRows, DIM>;
            const Values positions = evaluateBlock(basis, coefficients);

            const int steps = prepared_.options.integration_steps;
            const double duration_s = state_.durations[segment];
            const double step_s = duration_s * (1.0 / steps);
            const double start_s = state_.spline.breakpoints()[segment];
            Values weighted;
            for (int lane = 0; lane < kBlockRows; ++lane)
            {
                const int step = first + lane;
                const auto point = integralPoint(segment, step, duration_s, step_s, start_s);
                IntegralState<DIM> state;
                state.p = positions.row(lane).transpose();
                IntegralGradient<DIM> partials;
                const auto result = detail::toEvaluationResult(integral(point, state, partials));
                if (!result)
                {
                    return pointFailure(result.status, point);
                }

                const auto &node = prepared_.nodes[step];
                const double weight = node.weight * step_s;
                weighted.row(lane) = weight * partials.p.transpose();
                sum.addCost(node, weight, result.cost, partials.trajectory_time);
            }

            // Switch the vectorization axis to powers for the transpose. Preserve node summation order.
            for (int lane = 0; lane < kBlockRows; ++lane)
            {
                const auto powers = prepared_.nodes[first + lane].basis.row(kPosition);
                sum.coefficients.noalias() += powers.transpose() * weighted.row(lane);
            }
            return Status::success();
        }

        /** @brief Convert unit-interval coefficient partials to physical coefficients and seconds.
         * @param segment Segment whose output rows are overwritten.
         * @param coefficients Normalized powers used in the forward pass.
         * @param powers Duration powers used for coefficient normalization.
         * @param inverse_s Reciprocal segment duration.
         * @param sum Complete quadrature accumulation for this segment.
         */
        void publishIntegralPartials(int segment, const SegmentCoefficients &coefficients,
                                     const SegmentPowers &powers, double inverse_s,
                                     const IntegralAccumulator &sum)
        {
            // A normalized coefficient q_k = T^k c_k contributes k <q_k, dJ/dq_k> / T.
            // The accumulated partial includes every point, so this contraction runs once per segment.
            double coefficient_scaling = 0.0;
            for (int power = 1; power < Spline::kCoefficientCount; ++power)
            {
                coefficient_scaling += power * sum.coefficients.row(power).dot(coefficients.row(power));
            }

            // Publish physical partials before sample and coefficient callbacks add their terms.
            buffers_.grad_times(segment) = sum.duration_partial + coefficient_scaling * inverse_s;
            buffers_.trajectory_time_grad_buffer(segment) = sum.explicit_time_partial;
            const int base = segment * Spline::kCoefficientCount;
            for (int power = 0; power < Spline::kCoefficientCount; ++power)
            {
                buffers_.grad_coeffs.row(base + power) = powers(power) * sum.coefficients.row(power);
            }
        }

        /** @brief Integrate one segment and publish its partials only when all points succeed.
         * @param segment Source segment index.
         * @param[in,out] integral Synchronous integrand. Parallel invocations must be independent.
         * @param record Whether to retain positions and velocities.
         * @return Segment cost or a callback error with the sample index filled in when absent.
         */
        template <int Order, class Integral>
#if defined(__GNUC__) || defined(__clang__)
        // Keep the callback and fixed-size products visible to the same optimizer pass.
        __attribute__((flatten))
#endif
        EvaluationResult integrateSegment(int segment, Integral &integral, bool record)
        {
            SegmentCoefficients coefficients;
            SegmentPowers powers;
            prepareIntegralSegment(segment, coefficients, powers);
            const int steps = prepared_.options.integration_steps;
            const double duration_s = state_.durations[segment];
            const double inverse_s = 1.0 / duration_s;
            const double step_s = duration_s * (1.0 / steps);
            const double start_s = state_.spline.breakpoints()[segment];
            const DerivativeScales scale(inverse_s);
            IntegralAccumulator sum;

            int step = 0;
            if constexpr (Order == kPosition)
            {
                // A different objective may have been used for preparation. Check its layout before reuse.
                if (!record && prepared_.packing == BasisPacking::Positions)
                {
                    for (std::size_t block = 0; block < prepared_.basis_blocks.size(); ++block)
                    {
                        const auto status = integratePositionBlock(integral, coefficients, segment, step, sum);
                        if (!status)
                        {
                            return {std::numeric_limits<double>::infinity(), status};
                        }
                        step += kBlockRows;
                    }
                }
            }

            // Keep callbacks, state pullbacks and error indices in the original node order.
            const auto process = [&](const auto &values, bool retain)
            {
                const auto point = integralPoint(segment, step, duration_s, step_s, start_s);
                const auto status =
                    integratePoint<Order>(integral, point, values, coefficients, powers, scale, retain, sum);
                ++step;
                return status;
            };
            if constexpr (kPackStatePairs<Order>)
            {
                if (!record && prepared_.packing == BasisPacking::StatePairs)
                {
                    for (const auto &basis : prepared_.basis_blocks)
                    {
                        const auto values = evaluateBlock(basis, coefficients);
                        auto status = process(values.template topRows<kStateRows>(), false);
                        if (status)
                        {
                            status = process(values.template bottomRows<kStateRows>(), false);
                        }
                        if (!status)
                        {
                            return {std::numeric_limits<double>::infinity(), status};
                        }
                    }
                }
            }

            // Include both endpoints. Each side of a shared knot gets half weight.
            constexpr int rows = Order <= kVelocity ? kVelocity + 1 : kStateRows;
            while (step <= steps)
            {
                const auto &basis = prepared_.nodes[step].state_basis;
                const Eigen::Matrix<double, rows, DIM> values = basis.template topRows<rows>() * coefficients;
                const auto status = process(values, record);
                if (!status)
                {
                    return {std::numeric_limits<double>::infinity(), status};
                }
            }

            publishIntegralPartials(segment, coefficients, powers, inverse_s, sum);
            return {sum.cost, Status::success()};
        }

        /** @brief Reduce independent segments in trajectory order for deterministic summation.
         * @param[in,out] integral Synchronous integrand. Exceptions must not escape parallel workers.
         * @param record Whether to retain all quadrature points.
         * @param executor Visits each segment exactly once and joins before returning.
         * @return Total integral or the first rejected point in segment order.
         */
        template <int Order, class Integral, class Executor>
        EvaluationResult accumulateIntegralCost(Integral &integral, bool record, const Executor &executor)
        {
            executor(0, prepared_.num_segments,
                     [&](int segment)
                     {
                         buffers_.segment_results[segment] = integrateSegment<Order>(segment, integral, record);
                     });

            double cost = 0.0;
            for (const auto &result : buffers_.segment_results)
            {
                if (!result)
                {
                    return result;
                }
                cost += result.cost;
            }
            accumulateTrajectoryTimeGradients();
            return {cost, Status::success()};
        }
    };

    /** @brief Deduce an owned or explicitly borrowed parameterization type.
     * @param maps Parameterization to copy, move or explicitly borrow.
     * @return An independent, unprepared workspace using the supplied maps.
     */
    template <class Spline, class Parameterization>
    auto makeOptimizer(Parameterization &&maps)
    {
        return SplineOptimizer<Spline, std::decay_t<Parameterization>>(std::forward<Parameterization>(maps));
    }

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

    /** @brief Compare a complete objective pullback to central differences and restore the base candidate.
     * @param[in,out] optimizer Prepared, exclusively owned workspace.
     * @param x Base decision coordinates.
     * @param[in,out] objective Borrowed costs, valid for all perturbations and the final restoration.
     * @param step Positive perturbation in decision units.
     * @param tolerance Absolute tolerance on the Euclidean gradient error.
     * @return Owning diagnostics. Failed candidates propagate status; the base is restored even on failure.
     * @note This diagnostic allocates and evaluates the objective repeatedly. User exceptions propagate.
     */
    template <class Optimizer, class Objective>
    GradientCheckResult checkGradients(Optimizer &optimizer, const Eigen::VectorXd &x, Objective &objective,
                                       double step = 1e-6, double tolerance = 1e-4)
    {
        GradientCheckResult result;
        if (!std::isfinite(step) || step <= 0.0 || !std::isfinite(tolerance) || tolerance <= 0.0)
        {
            result.status = {ErrorCode::InvalidInput,
                             "Gradient-check step and tolerance must be finite and positive"};
            return result;
        }
        result.analytical.resize(x.size());
        result.numerical.setZero(x.size());
        const auto base = optimizer.evaluate(x, result.analytical, objective);
        result.status = base.status;
        if (!base)
        {
            return result;
        }
        Eigen::VectorXd perturbed = x;
        Eigen::VectorXd scratch(x.size());
        for (Eigen::Index i = 0; i < x.size(); ++i)
        {
            // If either perturbation rounds back to the base point, the difference is meaningless.
            const double upper = x(i) + step;
            const double lower = x(i) - step;
            if (!(upper > x(i) && lower < x(i)) || !std::isfinite(upper - lower))
            {
                result.status = {ErrorCode::NumericalFailure, "Unrepresentable finite-difference step",
                                 static_cast<int>(i)};
                break;
            }
            perturbed(i) = upper;
            const auto plus = optimizer.evaluate(perturbed, scratch, objective);
            if (!plus)
            {
                result.status = plus.status;
                break;
            }
            perturbed(i) = lower;
            const auto minus = optimizer.evaluate(perturbed, scratch, objective);
            if (!minus)
            {
                result.status = minus.status;
                break;
            }
            result.numerical(i) = (plus.cost - minus.cost) / (upper - lower);
            perturbed(i) = x(i);
        }

        // Restore the base candidate even when a user map rejected a perturbation.
        const auto restored = optimizer.evaluate(x, scratch, objective);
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
        constexpr double kRelativeScaleFloor = 1e-9;
        result.relative_error =
            result.error_norm / std::max(kRelativeScaleFloor, result.analytical.stableNorm());
        result.max_absolute_error =
            difference.size() ? difference.cwiseAbs().maxCoeff(&result.max_error_index) : 0.0;
        if (!std::isfinite(result.error_norm))
        {
            result.status = {ErrorCode::NumericalFailure, "Nonfinite gradient difference"};
        }
        else if (result.error_norm > tolerance)
        {
            result.status = {ErrorCode::GradientMismatch, "Analytical and numerical gradients differ"};
        }
        return result;
    }
} // namespace SplineTrajectory
#endif
