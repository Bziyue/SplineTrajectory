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

/** @file SplineConvexHull.hpp
 * @brief Shared immutable Bezier kernels and exclusive differentiable hull workspaces.
 */

#ifndef SPLINE_CONVEX_HULL_HPP
#define SPLINE_CONVEX_HULL_HPP

#include "SplineTrajectory.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace SplineTrajectory
{
    /** @brief Physical derivative order and binary subdivision depth. */
    struct HullOptions
    {
        DerivativeOrder derivative_order = Deriv::Pos;
        int subdivision_depth = 0;
    };

    /** @brief 冷缓存数值数组负载，不计分配器、容器头、缓存索引和调用方输出。 */
    struct HullStorageRequirements
    {
        std::size_t shared_kernel_bytes = 0;
        std::size_t workspace_bytes = 0;
        std::size_t preparation_scratch_bytes = 0;
        int source_segments = 0;
        int source_coefficients = 0;
        int pieces_per_segment = 0;
        int controls_per_piece = 0;
        int total_pieces = 0;

        /** @brief 检查正尺寸和分片数的一致性。
         * @return 拓扑与负载均非空且一致时为真。
         */
        bool isValid() const noexcept
        {
            return source_segments > 0 && controls_per_piece > 0 &&
                   controls_per_piece <= source_coefficients && pieces_per_segment > 0 && total_pieces > 0 &&
                   total_pieces % source_segments == 0 &&
                   total_pieces / source_segments == pieces_per_segment && shared_kernel_bytes &&
                   workspace_bytes && preparation_scratch_bytes;
        }
    };

    namespace detail
    {
        /** @brief Topology-only conversion data, shared as const across dimensions and workspaces. */
        struct ConvexHullKernel
        {
            int source_num_coeffs = 0;
            int derivative_order = 0;
            int degree = 0;
            int subdivision_depth = 0;
            int leaves_per_segment = 1;
            static constexpr int kMaxFixedControls = 8;
            Eigen::MatrixXd stacked_power_to_control;
            Eigen::MatrixXd control_adjoint;
            Eigen::VectorXd derivative_factors;
            Eigen::VectorXd leaf_begin_fractions;
        };

        struct HullKernelFactory
        {
            static constexpr int kMaxSubdivisionDepth = 16;

            /** @brief Check the element count and byte size before multiplying dimensions.
             * @param rows Positive matrix height.
             * @param columns Positive matrix width.
             * @return True when Eigen and the allocator can represent the requested shape.
             */
            template <class Scalar>
            static bool fitsMatrix(int rows, int columns) noexcept
            {
                constexpr auto max_elements = std::numeric_limits<std::size_t>::max() / sizeof(Scalar);
                return rows <= std::numeric_limits<Eigen::Index>::max() / columns &&
                       static_cast<std::size_t>(rows) <= max_elements / static_cast<std::size_t>(columns);
            }

            /** @brief Compute the multiplier from repeated monomial differentiation.
             * @param n Nonnegative power.
             * @param count Number of derivatives, between zero and n.
             * @return The product n!/(n-count)!.
             */
            static double fallingFactorial(int n, int count)
            {
                double result = 1.0;
                for (int i = 0; i < count; ++i)
                {
                    result *= static_cast<double>(n - i);
                }
                return result;
            }

            /** @brief Build the lower triangular Bernstein conversion.
             * @param degree Nonnegative polynomial degree.
             * @return Owned unit-interval matrix for ascending powers.
             */
            static Eigen::MatrixXd powerToControlMatrix(int degree)
            {
                Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(degree + 1, degree + 1);
                for (int i = 0; i <= degree; ++i)
                {
                    // Form C(i,k) / C(degree,k) directly. Neither binomial has to fit in a double.
                    long double ratio = 1.0L;
                    matrix(i, 0) = 1.0;
                    for (int k = 1; k <= i; ++k)
                    {
                        ratio *= static_cast<long double>(i - k + 1) / (degree - k + 1);
                        matrix(i, k) = static_cast<double>(ratio);
                    }
                }
                return matrix;
            }

            struct KernelKey
            {
                int source_count;
                int derivative_order;
                int depth;

                /** @brief Order kernels by the three inputs that determine the transformation.
                 * @param other Another conversion key.
                 * @return True when this key precedes the other in lexicographic order.
                 */
                bool operator<(const KernelKey &other) const
                {
                    return std::tie(source_count, derivative_order, depth) <
                           std::tie(other.source_count, other.derivative_order, other.depth);
                }
            };

            /** @brief Compose the affine power restriction with the basis transform for each leaf.
             * @param[in,out] kernel Preallocated kernel receiving stacked transforms and leaf offsets.
             * @param basis_matrix Unit-interval conversion from ascending powers to control points.
             */
            static void buildSubdivisions(ConvexHullKernel &kernel, const Eigen::MatrixXd &basis_matrix)
            {
                // Each leaf shares the binomial factors and the powers of h in (a + h u)^k.
                const int count = kernel.degree + 1;
                const long double width = 1.0L / kernel.leaves_per_segment;
                Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic> scaled(count, count);
                for (int column = 0; column < count; ++column)
                {
                    scaled(0, column) = 1.0L;
                    for (int row = 1; row <= column; ++row)
                    {
                        scaled(row, column) = scaled(row - 1, column) * width * (column - row + 1) / row;
                    }
                }

                // Only the offset changes between leaves. Fill the upper triangle by diagonals.
                Eigen::MatrixXd restriction = Eigen::MatrixXd::Zero(count, count);
                for (int leaf = 0; leaf < kernel.leaves_per_segment; ++leaf)
                {
                    const long double begin = leaf * width;
                    kernel.leaf_begin_fractions(leaf) = static_cast<double>(begin);
                    long double begin_power = 1.0L;
                    for (int offset = 0; offset < count; ++offset)
                    {
                        for (int row = 0; row < count - offset; ++row)
                        {
                            restriction(row, row + offset) =
                                static_cast<double>(scaled(row, row + offset) * begin_power);
                        }
                        begin_power *= begin;
                    }
                    kernel.stacked_power_to_control.middleRows(leaf * count, count).noalias() =
                        basis_matrix * restriction;
                }
            }

            /** @brief Precompute an immutable normalized-power conversion for trusted topology.
             * @param source_num_coeffs Source coefficient count.
             * @param derivative_order Physical derivative order below the source coefficient count.
             * @param subdivision_depth Binary depth in [0, 16], asserted before shifting.
             * @return Shared owning kernel; allocation sizes must fit memory and index capacity.
             */
            static std::shared_ptr<const ConvexHullKernel> buildKernel(int source_num_coeffs,
                                                                       int derivative_order,
                                                                       int subdivision_depth)
            {
                assert(subdivision_depth >= 0 && subdivision_depth <= kMaxSubdivisionDepth);
                assert(derivative_order >= 0 && derivative_order < source_num_coeffs);
                const int degree = source_num_coeffs - derivative_order - 1;
                const int control_count = degree + 1;
                const int leaves = int{1} << subdivision_depth;
                const Eigen::Index stacked_rows = Eigen::Index(leaves) * control_count;

                auto kernel = std::make_shared<ConvexHullKernel>();
                kernel->source_num_coeffs = source_num_coeffs;
                kernel->derivative_order = derivative_order;
                kernel->degree = degree;
                kernel->subdivision_depth = subdivision_depth;
                kernel->leaves_per_segment = leaves;
                kernel->stacked_power_to_control.resize(static_cast<Eigen::Index>(stacked_rows), control_count);
                kernel->derivative_factors.resize(control_count);
                kernel->leaf_begin_fractions.resize(leaves);

                const Eigen::MatrixXd basis_matrix = powerToControlMatrix(degree);
                // At depth zero the restriction is the identity.
                if (leaves == 1)
                {
                    kernel->leaf_begin_fractions(0) = 0.0;
                    kernel->stacked_power_to_control = basis_matrix;
                }
                else
                {
                    buildSubdivisions(*kernel, basis_matrix);
                }

                // Pack the transpose once per shared topology. Larger polynomials use the original columns.
                if (control_count <= ConvexHullKernel::kMaxFixedControls)
                {
                    kernel->control_adjoint = kernel->stacked_power_to_control.transpose();
                }

                for (int power = 0; power <= degree; ++power)
                {
                    kernel->derivative_factors(power) =
                        fallingFactorial(power + derivative_order, derivative_order);
                }
                return kernel;
            }

            /** @brief Reuse or construct the immutable conversion for a trusted topology.
             * @param source_num_coeffs Source coefficient count.
             * @param derivative_order Physical derivative order.
             * @param subdivision_depth Binary depth in [0, 16].
             * @return Shared owning kernel; cache access is synchronized and does not retain expired workspaces.
             */
            static std::shared_ptr<const ConvexHullKernel> acquireKernel(int source_num_coeffs,
                                                                         int derivative_order,
                                                                         int subdivision_depth)
            {
                using Cache = std::map<KernelKey, std::weak_ptr<const ConvexHullKernel>>;
                static Cache cache;
                static std::mutex cache_mutex;
                const KernelKey key{source_num_coeffs, derivative_order, subdivision_depth};
                {
                    std::lock_guard<std::mutex> lock(cache_mutex);
                    const auto found = cache.find(key);
                    if (found != cache.end())
                    {
                        if (auto kernel = found->second.lock())
                        {
                            return kernel;
                        }
                    }
                }

                // Build outside the lock. On a race, keep the first published kernel that is still alive.
                auto candidate = buildKernel(source_num_coeffs, derivative_order, subdivision_depth);
                std::lock_guard<std::mutex> lock(cache_mutex);
                // Prune weak entries on misses only. No cache lookup is needed on fixed-topology updates.
                for (auto it = cache.begin(); it != cache.end();)
                {
                    if (it->second.expired())
                    {
                        it = cache.erase(it);
                    }
                    else
                    {
                        ++it;
                    }
                }
                auto &entry = cache[key];
                if (auto published = entry.lock())
                {
                    return published;
                }
                entry = candidate;
                return candidate;
            }
        };
    } // namespace detail

    /**
     * @brief Convex-hull control-point representation of a PPolyND or one of its
     *        physical-time derivatives.
     *
     * Rows in controls() are piece-major. Every piece owns degree()+1 consecutive
     * rows. A subdivision depth s creates 2^s pieces for every source polynomial
     * segment. Subdivision preserves the original Bezier curve.
     *
     * Topology-only conversion matrices live in a shared immutable ConvexHullKernel.
     * Each object retains only its source values, control points, temporal
     * metadata, and preallocated scratch required by update()/backwardAdd(); it
     * does not retain or sample the source trajectory.
     * Callers guarantee valid input polynomials, supported options, finite partials and matching
     * pre-sized input/output shapes, within a representable numerical working range.
     * Preparation checks topology and representable storage sizes. No control or gradient scans occur.
     * A rejected topology leaves an empty workspace. A prepared workspace is invalid until updated.
     * Update requires a prepared workspace; adjoints require updated controls. These state
     * preconditions are asserted in debug builds; methods return values or void directly.
     * Fixed-topology update/adjoint does not allocate; allocation exceptions during preparation
     * remain standard allocation failures.
     */
    template <int DIM>
    class ConvexHullWorkspace
    {
    public:
        static constexpr int kMatrixOptions = (DIM == 1) ? Eigen::ColMajor : Eigen::RowMajor;
        using Vector = Eigen::Matrix<double, DIM, 1>;
        using RowVector = Eigen::Matrix<double, 1, DIM>;
        using CoefficientMatrix = Eigen::Matrix<double, Eigen::Dynamic, DIM, kMatrixOptions>;

        struct PieceInfo
        {
            int source_segment = 0;
            int subdivision_index = 0;
            double source_fraction_begin = 0.0;
            double source_fraction_end = 1.0;
            double start_time = 0.0;
            double duration = 0.0;
        };

        struct BackwardResult
        {
            CoefficientMatrix coefficients;
            Eigen::VectorXd durations;
        };

        /** @brief Borrow one piece's metadata and controls; workspace mutation invalidates the view. */
        class Piece
        {
            const ConvexHullWorkspace *workspace_;
            int index_;
            friend class ConvexHullWorkspace;

            /** @brief Bind a read-only hull piece without copying its controls.
             * @param workspace Borrowed workspace, alive and unmodified while this view is in use.
             * @param index Valid piece index.
             */
            Piece(const ConvexHullWorkspace &workspace, int index) : workspace_(&workspace), index_(index)
            {
            }

        public:
            /** @brief Inspect this piece's source interval and physical times.
             * @return Metadata borrowed until the workspace changes.
             */
            const PieceInfo &info() const
            {
                return workspace_->pieceInfo(index_);
            }

            /** @brief Borrow the current control points after update().
             * @return Read-only rows valid until workspace mutation or destruction.
             */
            auto controls() const
            {
                return workspace_->pieceControls(index_);
            }
        };

        /** @brief Select a prepared leaf in segment-major order.
         * @param index Valid piece index.
         * @return A view invalidated by workspace mutation or destruction.
         */
        Piece piece(int index) const &
        {
            return Piece(*this, index);
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        Piece piece(int) const && = delete;

        EIGEN_MAKE_ALIGNED_OPERATOR_NEW

        /** @brief Create an empty workspace awaiting topology preparation. */
        ConvexHullWorkspace() = default;

        /** @brief Configure and update an owning hull workspace from one polynomial.
         * @param polynomial Valid source in physical time; values are copied, not borrowed.
         * @param options Physical derivative order and subdivision depth.
         * @return Independent mutable workspace with a shared immutable conversion kernel.
         * @note An unsupported topology returns an empty workspace.
         * @note Allocates and synchronizes the kernel cache; allocation failures propagate normally.
         */
        template <int MaxCoefficients>
        static ConvexHullWorkspace fromPPoly(const PPolyND<DIM, MaxCoefficients> &polynomial,
                                             HullOptions options = {})
        {
            ConvexHullWorkspace result;
            result.update(polynomial, options);
            return result;
        }

        /** @brief Check topology and storage arithmetic without allocating or consulting the kernel cache.
         * @param num_source_segments Number of polynomial segments.
         * @param source_num_coeffs Number of coefficients per source segment.
         * @param options Physical derivative order and binary subdivision depth.
         * @return Success for representable sizes and derivative factors. Available RAM is caller-dependent.
         */
        static Status validateTopology(int num_source_segments, int source_num_coeffs,
                                       HullOptions options = {}) noexcept
        {
            using Factory = detail::HullKernelFactory;
            const int order = options.derivative_order.value();
            const int depth = options.subdivision_depth;
            if (num_source_segments <= 0 || source_num_coeffs <= 0)
            {
                return {ErrorCode::InvalidInput, "Hull segment and coefficient counts must be positive"};
            }
            if (order < 0 || order >= source_num_coeffs || depth < 0 || depth > Factory::kMaxSubdivisionDepth)
            {
                return {ErrorCode::OutOfRange, "Unsupported hull derivative order or subdivision depth"};
            }

            const int leaves = 1 << depth;
            const int count = source_num_coeffs - order;
            constexpr int max_rows = std::numeric_limits<int>::max();
            if (num_source_segments > max_rows / source_num_coeffs ||
                num_source_segments > max_rows / leaves / count)
            {
                return {ErrorCode::ResourceLimit, "Hull row indices exceed the supported range"};
            }
            const int pieces = num_source_segments * leaves;
            if (!Factory::fitsMatrix<double>(pieces * count, DIM) ||
                !Factory::fitsMatrix<double>(num_source_segments * source_num_coeffs, DIM) ||
                !Factory::fitsMatrix<double>(leaves * count, count) ||
                !Factory::fitsMatrix<long double>(count, count) ||
                static_cast<std::size_t>(pieces) > std::vector<PieceInfo>().max_size())
            {
                return {ErrorCode::ResourceLimit, "Hull storage size cannot be represented"};
            }

            // The highest differentiated power has the largest falling factorial.
            double limit = std::numeric_limits<double>::max();
            for (int i = 0; i < order; ++i)
            {
                limit /= source_num_coeffs - 1 - i;
                if (limit < 1.0)
                {
                    return {ErrorCode::NumericalFailure, "Hull derivative multiplier exceeds double range"};
                }
            }
            return Status::success();
        }

        /** @brief 无分配、无锁估算共享核、独占存储及构造临时矩阵，始终按冷缓存计。
         * @param segments 原始段数。
         * @param coefficients 每段系数数。
         * @param options 导数阶及二分深度。
         * @return 数组字节数，或拓扑、乘加溢出错误。
         */
        static StatusOr<HullStorageRequirements> storageRequirements(int segments, int coefficients,
                                                                     HullOptions options = {}) noexcept
        {
            if (auto status = validateTopology(segments, coefficients, options); !status)
            {
                return status;
            }
            HullStorageRequirements storage;
            storage.source_segments = segments;
            storage.source_coefficients = coefficients;
            storage.pieces_per_segment = 1 << options.subdivision_depth;
            storage.controls_per_piece = coefficients - options.derivative_order.value();
            storage.total_pieces = segments * storage.pieces_per_segment;

            // validateTopology 已验证各矩阵维数相乘安全。低阶核额外保存转置。
            const std::size_t count = storage.controls_per_piece;
            const std::size_t leaves = storage.pieces_per_segment;
            const std::size_t square = count * count;
            const std::size_t copies = count <= detail::ConvexHullKernel::kMaxFixedControls ? 2 : 1;
            using detail::addStorage;
            auto &shared = storage.shared_kernel_bytes;
            auto &owned = storage.workspace_bytes;
            auto &scratch = storage.preparation_scratch_bytes;
            constexpr auto scalar = sizeof(double);
            constexpr auto point = DIM * scalar;
            if (!addStorage(shared, square * leaves, copies * scalar) ||
                !addStorage(shared, count + leaves, scalar) ||
                !addStorage(owned, storage.total_pieces, sizeof(PieceInfo)) ||
                !addStorage(owned, storage.total_pieces * count, point) ||
                !addStorage(owned, segments, scalar) ||
                !addStorage(owned, segments * count, scalar + point) ||
                !addStorage(scratch, square, scalar) ||
                (leaves > 1 && !addStorage(scratch, square, sizeof(long double) + scalar)))
            {
                return Status{ErrorCode::ResourceLimit, "Hull storage sum overflows"};
            }
            return storage;
        }

        /** @brief 从有效多项式读取拓扑，不访问共享缓存。
         * @param polynomial 仅在本次调用期间借用的源。
         * @param options 物理导数阶及二分深度。
         * @return 冷缓存数组负载或源、拓扑错误。
         */
        template <int MaxCoefficients>
        static StatusOr<HullStorageRequirements> storageRequirements(
            const PPolyND<DIM, MaxCoefficients> &polynomial, HullOptions options = {}) noexcept
        {
            if (!polynomial.isValid())
            {
                return Status{ErrorCode::InvalidInput, "Invalid hull source"};
            }
            return storageRequirements(polynomial.numSegments(), polynomial.coefficientCount(), options);
        }

        /** @brief Allocate a fixed topology and acquire its immutable conversion kernel.
         * @param num_source_segments Positive source segment count.
         * @param source_num_coeffs Positive source coefficient count per segment.
         * @param options Physical derivative order and binary subdivision depth.
         * @note Topology sizes must fit supported indices and available memory.
         * @note A topology rejected by validateTopology() clears the workspace without allocating.
         * @return 成功时已准备但尚无数值，拓扑或资源失败清空工作区。
         */
        Status prepare(int num_source_segments, int source_num_coeffs, HullOptions options = {})
        {
            if (auto storage = storageRequirements(num_source_segments, source_num_coeffs, options); !storage)
            {
                *this = {};
                return storage.status();
            }
            // Acquire before resizing so that an exception cannot publish partially prepared storage.
            initialized_ = false;
            auto kernel = detail::HullKernelFactory::acquireKernel(
                source_num_coeffs, options.derivative_order.value(), options.subdivision_depth);
            kernel_.reset();
            num_source_segments_ = num_source_segments;
            const int control_count = kernel->degree + 1;
            const Eigen::Index rows =
                Eigen::Index(num_source_segments_) * kernel->stacked_power_to_control.rows();
            controls_.resize(rows, DIM);
            source_durations_.setZero(num_source_segments_);
            coefficient_scales_.resize(num_source_segments_, control_count);
            normalized_derivative_.resize(Eigen::Index(num_source_segments_) * control_count, DIM);

            pieces_.resize(static_cast<std::size_t>(num_source_segments_) * kernel->leaves_per_segment);

            // Segment ownership and normalized intervals depend only on the prepared topology.
            for (int segment = 0; segment < num_source_segments_; ++segment)
            {
                for (int leaf = 0; leaf < kernel->leaves_per_segment; ++leaf)
                {
                    auto &piece = pieces_[segment * kernel->leaves_per_segment + leaf];
                    piece = PieceInfo{segment,
                                      leaf,
                                      kernel->leaf_begin_fractions(leaf),
                                      static_cast<double>(leaf + 1) / kernel->leaves_per_segment,
                                      0.0,
                                      0.0};
                }
            }
            kernel_ = std::move(kernel);
            return {};
        }

        /** @brief Update numeric data with fixed topology, without allocation or locking.
         * @param polynomial Valid source matching the prepared topology; data are copied.
         * @pre The workspace is prepared; the caller guarantees source validity and matching topology.
         * @note Requires exclusive workspace access, as does backwardAdd().
         */
        template <int MaxCoefficients>
        void update(const PPolyND<DIM, MaxCoefficients> &polynomial)
        {
            assert(isPrepared());
            assert(polynomial.isValid() && polynomial.numSegments() == num_source_segments_);
            assert(polynomial.coefficientCount() == kernel_->source_num_coeffs);
            update(polynomial.breakpoints(), polynomial.coefficients());
        }

        /** @brief 诊断路径检查拓扑、源系数、时间及转换结果。失败后可复用已准备的存储。
         * @param polynomial 本次独占更新期间只读的源。
         * @return 成功时发布控制点，失败时撤销有效标记。
         */
        template <int MaxCoefficients>
        Status updateChecked(const PPolyND<DIM, MaxCoefficients> &polynomial)
        {
            initialized_ = false;
            if (!isPrepared())
            {
                return {ErrorCode::NotPrepared, "Hull not prepared"};
            }
            if (const auto status =
                    validateSource(polynomial, num_source_segments_, kernel_->source_num_coeffs);
                !status)
            {
                return status;
            }

            update(polynomial);
            initialized_ = detail::allFinite(controls_) && detail::allFinite(coefficient_scales_) &&
                           detail::allFinite(normalized_derivative_) &&
                           std::all_of(pieces_.begin(), pieces_.end(), [](const PieceInfo &piece) {
                return std::isfinite(piece.start_time) && piece.duration > 0 && std::isfinite(piece.duration);
            });
            if (!initialized_)
            {
                return {ErrorCode::NumericalFailure, "Unrepresentable hull controls or times"};
            }
            return {};
        }

        /** @brief Update with explicit options, preparing storage only when topology or options change.
         * @param polynomial Valid source polynomial, borrowed for this call.
         * @param options Physical derivative order and subdivision depth.
         * @note Rejected topology leaves an empty workspace, as in prepare().
         * @note Preparation may allocate and synchronize the kernel cache; matching updates do neither.
         */
        template <int MaxCoefficients>
        void update(const PPolyND<DIM, MaxCoefficients> &polynomial, HullOptions options)
        {
            if (!matches(polynomial, options))
            {
                if (!prepare(polynomial, options))
                {
                    return;
                }
            }
            update(polynomial);
        }

        /** @brief Check whether the hull can accept a matching polynomial.
         * @return True if the workspace can accept new trials.
         */
        bool isPrepared() const
        {
            return bool(kernel_);
        }

        /** @brief Check whether current controls and times are available.
         * @return True when coefficients and breakpoints are ready for queries.
         */
        bool isValid() const
        {
            return kernel_ && initialized_;
        }

        /** @brief Compare topology and conversion options without allocating or locking.
         * @param polynomial Valid source polynomial, borrowed for this call.
         * @param options Physical derivative order and subdivision depth.
         * @return True if the current storage and transform can be reused.
         */
        template <int MaxCoefficients>
        bool matches(const PPolyND<DIM, MaxCoefficients> &polynomial, HullOptions options) const
        {
            return kernel_ && polynomial.isValid() && polynomial.numSegments() == num_source_segments_ &&
                   polynomial.coefficientCount() == kernel_->source_num_coeffs &&
                   options.derivative_order == derivativeOrder() &&
                   options.subdivision_depth == subdivisionDepth();
        }

        /** @brief Configure storage; may allocate and synchronize the shared kernel cache.
         * @param polynomial Valid source; only its topology is read during this call.
         * @param options Physical derivative order and subdivision depth.
         * @note Topology sizes must fit supported indices and available memory.
         * @return 成功时已准备，输入或拓扑失败清空工作区。
         */
        template <int MaxCoefficients>
        Status prepare(const PPolyND<DIM, MaxCoefficients> &polynomial, HullOptions options = {})
        {
            if (!polynomial.isValid())
            {
                *this = {};
                return {ErrorCode::InvalidInput, "Invalid hull source"};
            }
            return prepare(polynomial.numSegments(), polynomial.coefficientCount(), options);
        }

        /** @brief Inspect the physical derivative used for controls.
         * @return Derivative order, zero before preparation.
         */
        DerivativeOrder derivativeOrder() const
        {
            return kernel_ ? kernel_->derivative_order : 0;
        }

        /** @brief Inspect the polynomial degree.
         * @return Actual degree, zero for an empty object.
         */
        int degree() const
        {
            return kernel_ ? kernel_->degree : 0;
        }

        /** @brief Inspect the degree before differentiation.
         * @return Source degree, or -1 before preparation.
         */
        int sourceDegree() const
        {
            return kernel_ ? kernel_->source_num_coeffs - 1 : -1;
        }

        /** @brief Inspect the binary subdivision depth.
         * @return Configured depth, zero before preparation.
         */
        int subdivisionDepth() const
        {
            return kernel_ ? kernel_->subdivision_depth : 0;
        }

        /** @brief Count the leaves of each source piece.
         * @return Two to the subdivision depth, zero before preparation.
         */
        int piecesPerSegment() const
        {
            return kernel_ ? kernel_->leaves_per_segment : 0;
        }

        /** @brief Count the original polynomial pieces.
         * @return Source segment count, zero before preparation.
         */
        int numSourceSegments() const
        {
            return kernel_ ? num_source_segments_ : 0;
        }

        /** @brief Count the stored leaf records.
         * @return Total number of pieces across all segments.
         */
        int numPieces() const
        {
            return static_cast<int>(pieces_.size());
        }

        /** @brief Count the controls for one leaf.
         * @return Derivative degree plus one, zero before preparation.
         */
        int controlsPerPiece() const
        {
            return kernel_ ? kernel_->degree + 1 : 0;
        }

        /** @brief Borrow the current control points after update().
         * @return Read-only rows valid until workspace mutation or destruction.
         */
        const CoefficientMatrix &controls() const &
        {
            return controls_;
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        const CoefficientMatrix &controls() const && = delete;

        /** @brief Borrow all prepared leaf intervals in segment order.
         * @return Read-only records valid until mutation. Physical times require update().
         */
        const std::vector<PieceInfo> &pieceInfos() const &
        {
            return pieces_;
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        const std::vector<PieceInfo> &pieceInfos() const && = delete;

        /** @brief Borrow metadata for a prepared piece.
         * @param piece_index Index in [0, numPieces()).
         * @return Borrow valid until preparation or update.
         * @pre The workspace is prepared and the index is in range.
         */
        const PieceInfo &pieceInfo(int piece_index) const &
        {
            assert(isPrepared() && piece_index >= 0 && piece_index < numPieces());
            return pieces_[piece_index];
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        const PieceInfo &pieceInfo(int) const && = delete;

        /** @brief Borrow controls of a valid piece without copying.
         * @param piece_index Index in [0, numPieces()).
         * @return View valid until workspace mutation.
         * @pre The latest update succeeded; the piece index is in range.
         */
        auto pieceControls(int piece_index) const &
        {
            assert(isValid());
            assert(piece_index >= 0 && piece_index < numPieces());
            return controls_.middleRows(piece_index * controlsPerPiece(), controlsPerPiece());
        }

        /** @brief Prevent a dangling view into a temporary owner. */
        auto pieceControls(int) const && = delete;

        /** @brief Allocate and return source coefficient and independent-duration partials.
         * @param control_gradients Finite partials matching the piece-major rows of controls().
         * @return Owned gradients; durations holds local physical-time coefficients fixed.
         * @pre The workspace contains updated controls.
         * @note Requires exclusive workspace access. Pass both outputs to the spline adjoint.
         */
        BackwardResult backward(const CoefficientMatrix &control_gradients)
        {
            assert(isValid());
            BackwardResult result;
            backward(control_gradients, result);
            return result;
        }

        /** @brief Overwrite an owning result, resizing only when its shape changes.
         * @param control_gradients Piece-major partials matching controls(), disjoint from the output.
         * @param[out] result Owned coefficient and duration partials, resized as needed.
         */
        void backward(const CoefficientMatrix &control_gradients, BackwardResult &result)
        {
            backward(control_gradients, result.coefficients, result.durations);
        }

        /** @brief Add geometry partials to a coefficient-gradient view; start_time is unchanged.
         * @param control_gradients Piece-major partials matching controls(), disjoint from the output.
         * @param[in,out] output Pre-sized gradient view, disjoint from the inputs.
         */
        template <class GradientView>
        void backwardAdd(const CoefficientMatrix &control_gradients, GradientView &output)
        {
            backwardAdd(control_gradients, output.coefficients, output.durations);
        }

        /** @brief Add explicit piece-time partials to duration and common-start gradient views.
         * @param piece_start_gradients Explicit partials for each piece start in seconds.
         * @param piece_duration_gradients Explicit partials for each piece duration in seconds.
         * @param[in,out] output Pre-sized gradient view, disjoint from the inputs.
         */
        template <class GradientView>
        void backwardPieceTimesAdd(const Eigen::Ref<const Eigen::VectorXd> &piece_start_gradients,
                                   const Eigen::Ref<const Eigen::VectorXd> &piece_duration_gradients,
                                   GradientView &output) const
        {
            backwardPieceTimesAdd(piece_start_gradients, piece_duration_gradients, output.durations,
                                  output.start_time);
        }

        /** @brief Overwrite owning source partials, resizing only when their shape changes.
         * @param control_gradients Finite partials matching the piece-major rows of controls().
         * @param[out] coefficient_gradients Source coefficient-shaped output in caller-owned storage.
         * @param[out] duration_gradients One independent physical-duration partial per source segment.
         * @pre The workspace contains updated controls.
         * @note Matching output storage is reused. Inputs/outputs must not alias each other or
         *       workspace storage. Requires exclusive workspace and output access.
         */
        void backward(const CoefficientMatrix &control_gradients, CoefficientMatrix &coefficient_gradients,
                      Eigen::VectorXd &duration_gradients)
        {
            assert(isValid());

            coefficient_gradients.setZero(num_source_segments_ * kernel_->source_num_coeffs, DIM);
            duration_gradients.setZero(num_source_segments_);
            accumulateControlGradients(control_gradients, coefficient_gradients, duration_gradients);
        }

        /** @brief Allocation-free additive adjoint after updating a prepared workspace.
         *
         * The destination gradients must already have the exact topology. They
         * are accumulated rather than cleared, allowing several hull costs and
         * derivative orders to share one later spline backward() call.
         * @param control_gradients Finite partials matching the piece-major rows of controls().
         * @param[in,out] coefficient_gradients Source local-power partials, accumulated in place.
         * @param[in,out] duration_gradients Independent time partials at fixed source coefficients.
         * @pre The workspace contains updated controls and the caller supplies matching shapes.
         * @note Inputs/outputs must not alias each other or
         *       workspace storage. The workspace must stay unchanged and output access must be exclusive.
         */
        void backwardAdd(const CoefficientMatrix &control_gradients,
                         Eigen::Ref<CoefficientMatrix> coefficient_gradients,
                         Eigen::Ref<Eigen::VectorXd> duration_gradients)
        {
            assert(isValid());
            accumulateControlGradients(control_gradients, coefficient_gradients, duration_gradients);
        }

        /** @brief Add only the selected leaves' contributions to a coefficient-stage gradient view.
         * @param control_gradients Full piece-major storage. Inactive rows are never read.
         * @param active_pieces Strictly increasing, valid piece indices. An empty list adds nothing.
         * @param[in,out] output Preallocated source coefficient and duration partials.
         */
        template <class GradientView>
        void backwardActiveAdd(const CoefficientMatrix &control_gradients,
                               const std::vector<int> &active_pieces, GradientView &output)
        {
            backwardActiveAdd(control_gradients, active_pieces, output.coefficients, output.durations);
        }

        /** @brief Pull back only active pieces, grouping consecutive leaves of the same source segment.
         * @param control_gradients Full piece-major storage. Only selected rows must contain finite partials.
         * @param active_pieces Strictly increasing, valid piece indices. An empty list adds nothing.
         * @param[in,out] coefficient_gradients Preallocated source coefficient partials.
         * @param[in,out] duration_gradients Direct source duration partials at fixed coefficients.
         * @pre Same workspace, output shape and non-aliasing requirements as backwardAdd().
         */
        void backwardActiveAdd(const CoefficientMatrix &control_gradients,
                               const std::vector<int> &active_pieces,
                               Eigen::Ref<CoefficientMatrix> coefficient_gradients,
                               Eigen::Ref<Eigen::VectorXd> duration_gradients)
        {
            assert(isValid());
            assert(control_gradients.rows() == controls_.rows());
            assert(coefficient_gradients.rows() == num_source_segments_ * kernel_->source_num_coeffs);
            assert(duration_gradients.size() == num_source_segments_);
            if (active_pieces.empty())
            {
                return;
            }
            assert(validSelection(active_pieces));
            if (active_pieces.size() == pieces_.size())
            {
                accumulateControlGradients(control_gradients, coefficient_gradients, duration_gradients);
                return;
            }

            const int count = controlsPerPiece();
            const int leaves = piecesPerSegment();
            dispatchControlCount(
                [&](auto width)
                {
                    auto next = active_pieces.begin();
                    while (next != active_pieces.end())
                    {
                        const int first = *next++;
                        const int segment = first / leaves;
                        const int limit = (segment + 1) * leaves;
                        int end = first + 1;
                        while (next != active_pieces.end() && end < limit && *next == end)
                        {
                            ++end;
                            ++next;
                        }
                        const auto rows = control_gradients.middleRows(first * count, (end - first) * count);
                        const int offset = (first - segment * leaves) * count;
                        backwardRange<decltype(width)::value>(*kernel_, segment, offset, rows,
                                                              coefficient_gradients, duration_gradients);
                    }
                });
        }

        /** @brief Add gradients of piece start times and durations to independent
         * source durations and the common trajectory start time.
         * @param piece_start_gradients Finite partials, one per hull piece, per second.
         * @param piece_duration_gradients Finite duration partials, one per hull piece, per second.
         * @param[in,out] source_duration_gradients Finite accumulated partials, one per source segment.
         * @param[in,out] source_start_time_gradient Finite accumulated common-start partial, per second.
         * @pre Caller guarantees matching shapes and exclusive output access.
         * @pre The workspace contains updated controls and piece times.
         */
        void backwardPieceTimesAdd(const Eigen::Ref<const Eigen::VectorXd> &piece_start_gradients,
                                   const Eigen::Ref<const Eigen::VectorXd> &piece_duration_gradients,
                                   Eigen::Ref<Eigen::VectorXd> source_duration_gradients,
                                   double &source_start_time_gradient) const
        {
            assert(isValid());

            assert(piece_start_gradients.size() == numPieces());
            assert(piece_duration_gradients.size() == numPieces());
            assert(source_duration_gradients.size() == num_source_segments_);
            const double inv_leaves = 1.0 / kernel_->leaves_per_segment;
            // A segment shifts every later leaf start by its entire duration.
            double later_start_sum = 0.0;
            for (int segment = num_source_segments_ - 1; segment >= 0; --segment)
            {
                double this_start_sum = 0.0;
                double local_duration_gradient = 0.0;
                for (int leaf = 0; leaf < kernel_->leaves_per_segment; ++leaf)
                {
                    const int piece = segment * kernel_->leaves_per_segment + leaf;
                    const double start_gradient = piece_start_gradients(piece);
                    this_start_sum += start_gradient;
                    local_duration_gradient += kernel_->leaf_begin_fractions(leaf) * start_gradient +
                                               piece_duration_gradients(piece) * inv_leaves;
                }
                source_duration_gradients(segment) += later_start_sum + local_duration_gradient;
                later_start_sum += this_start_sum;
            }
            source_start_time_gradient += later_start_sum;
        }

        /** @brief Matrix B such that control = B * normalized_ascending_power.
         * @param degree Nonnegative polynomial degree.
         * @return Owned conversion matrix, or an empty matrix for an unrepresentable shape.
         */
        static Eigen::MatrixXd powerToControlMatrix(int degree)
        {
            if (degree < 0 || degree == std::numeric_limits<int>::max() ||
                !detail::HullKernelFactory::fitsMatrix<double>(degree + 1, degree + 1))
            {
                return {};
            }
            return detail::HullKernelFactory::powerToControlMatrix(degree);
        }

    private:
        // Joint integration reuses the same transpose on prefixes of source segments.
        template <int>
        friend class BezierKinematicsWorkspace;
        template <int>
        friend class BezierConstraintWorkspace;

        int num_source_segments_{0};
        bool initialized_{false};

        CoefficientMatrix controls_;
        Eigen::VectorXd source_durations_;
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> coefficient_scales_;
        CoefficientMatrix normalized_derivative_;
        std::vector<PieceInfo> pieces_;
        std::shared_ptr<const detail::ConvexHullKernel> kernel_;

        /** @brief 校验已准备拓扑的行数、段时间及系数。
         * @param polynomial 调用期间借用的源。
         * @param segments 已经验证的原段数。
         * @param count 每段已验证的系数数。
         * @return 拓扑不匹配或物理输入非法时失败。
         */
        template <int MaxCoefficients>
        static Status validateSource(const PPolyND<DIM, MaxCoefficients> &polynomial, int segments, int count)
        {
            if (!polynomial.isValid() || polynomial.numSegments() != segments ||
                polynomial.coefficientCount() != count)
            {
                return {ErrorCode::DimensionMismatch, "Hull source mismatch"};
            }
            if (polynomial.coefficients().rows() != segments * count)
            {
                return {ErrorCode::DimensionMismatch, "Hull coefficient matrix size mismatch"};
            }
            for (int segment = 0; segment < segments; ++segment)
            {
                const double duration = polynomial[segment].duration();
                if (!(duration > 0) || !std::isfinite(duration))
                {
                    return {ErrorCode::InvalidInput, "Invalid hull duration", segment};
                }
            }
            if (!detail::allFinite(polynomial.coefficients()))
            {
                return {ErrorCode::InvalidInput, "Nonfinite hull source"};
            }

            return {};
        }

        /** @brief Check the index contract shared by both sparse pullbacks.
         * @param pieces Nonempty selection in global piece order.
         * @return True for strictly increasing indices within this workspace.
         */
        bool validSelection(const std::vector<int> &pieces) const
        {
            return pieces.front() >= 0 && pieces.back() < numPieces() &&
                   std::adjacent_find(pieces.begin(), pieces.end(), std::greater_equal<int>()) == pieces.end();
        }

        /** @brief Apply the transpose to a contiguous range of one segment's leaves.
         * @tparam Count Controls per leaf, or Eigen::Dynamic for large polynomials.
         * @param kernel Transform at the requested leaf depth, with the same source and derivative order.
         * @param segment Source polynomial slot in the workspace and output views.
         * @param first_row Offset in the stacked transform for this segment.
         * @param partials Borrowed rows of control partials.
         * @param[in,out] coefficient_gradients Physical coefficient partials in ascending powers.
         * @param[in,out] duration_gradients Physical duration partials at fixed coefficients.
         */
        template <int Count, class Partials>
        void backwardRange(const detail::ConvexHullKernel &kernel, int segment, int first_row,
                           const Partials &partials,
                           Eigen::Ref<CoefficientMatrix> coefficient_gradients,
                           Eigen::Ref<Eigen::VectorXd> duration_gradients) const
        {
            const int count = Count == Eigen::Dynamic ? controlsPerPiece() : Count;
            const int base = segment * kernel.source_num_coeffs + kernel.derivative_order;
            const double duration_s = source_durations_(segment);
            double time_partial = 0.0;
            const auto add_power = [&](int power, const auto &partial)
            {
                coefficient_gradients.row(base + power) += coefficient_scales_(segment, power) * partial;
                if (power > 0)
                {
                    // The normalized coefficient for power k includes a factor T^k.
                    const auto value = normalized_derivative_.row(segment * count + power);
                    time_partial += (static_cast<double>(power) / duration_s) * partial.dot(value);
                }
            };

            if constexpr (Count == Eigen::Dynamic)
            {
                const auto &transform = kernel.stacked_power_to_control;
                for (int power = 0; power < count; ++power)
                {
                    RowVector partial = RowVector::Zero();
                    // Only the first leaf has structural zeros above the diagonal.
                    for (Eigen::Index row = std::max(0, power - first_row); row < partials.rows(); ++row)
                    {
                        partial += transform(first_row + row, power) * partials.row(row);
                    }
                    add_power(power, partial);
                }
            }
            else
            {
                const auto &adjoint = kernel.control_adjoint;
                Eigen::Matrix<double, Count, DIM> normalized = Eigen::Matrix<double, Count, DIM>::Zero();
                for (Eigen::Index row = 0; row < partials.rows(); ++row)
                {
                    const auto weights = adjoint.col(first_row + row).template head<Count>();
                    normalized.noalias() += weights * partials.row(row);
                }
                for (int power = 0; power < Count; ++power)
                {
                    add_power(power, normalized.row(power));
                }
            }
            duration_gradients(segment) += time_partial;
        }

        /** @brief Accumulate the dense hull adjoint with one dispatch for all segments.
         * @param control_gradients Borrowed piece-major input partials.
         * @param[in,out] coefficient_gradients Additive local physical-time coefficient partials.
         * @param[in,out] duration_gradients Additive duration partials at fixed source coefficients.
         */
        void accumulateControlGradients(const CoefficientMatrix &control_gradients,
                                        Eigen::Ref<CoefficientMatrix> coefficient_gradients,
                                        Eigen::Ref<Eigen::VectorXd> duration_gradients)
        {
            assert(control_gradients.rows() == controls_.rows());
            assert(coefficient_gradients.rows() == num_source_segments_ * kernel_->source_num_coeffs);
            assert(duration_gradients.size() == num_source_segments_);
            const int rows = controlsPerPiece() * piecesPerSegment();
            dispatchControlCount(
                [&](auto width)
                {
                    for (int segment = 0; segment < num_source_segments_; ++segment)
                    {
                        const auto partials = control_gradients.middleRows(segment * rows, rows);
                        backwardRange<decltype(width)::value>(*kernel_, segment, 0, partials,
                                                              coefficient_gradients, duration_gradients);
                    }
                });
        }

        /** @brief Select a compile-time width for cubic through septic splines and their derivatives.
         * @param operation Receives the actual control count or Eigen::Dynamic for larger inputs.
         * @note The dynamic path keeps arbitrary polynomial degrees available without template expansion.
         */
        template <class Operation>
        void dispatchControlCount(Operation &&operation) const
        {
            switch (controlsPerPiece())
            {
            case 1:
                return operation(std::integral_constant<int, 1>{});
            case 2:
                return operation(std::integral_constant<int, 2>{});
            case 3:
                return operation(std::integral_constant<int, 3>{});
            case 4:
                return operation(std::integral_constant<int, 4>{});
            case 5:
                return operation(std::integral_constant<int, 5>{});
            case 6:
                return operation(std::integral_constant<int, 6>{});
            case 7:
                return operation(std::integral_constant<int, 7>{});
            case 8:
                return operation(std::integral_constant<int, 8>{});
            default:
                return operation(std::integral_constant<int, Eigen::Dynamic>{});
            }
        }

        /** @brief Apply one fixed-size Bezier restriction to normalized powers.
         * @param transform Stacked conversion for all nodes of this depth.
         * @param first_row First control row of the requested node.
         * @param normalized One segment's differentiated coefficients in unit-interval powers.
         * @return Independent control block for the requested node.
         */
        template <int Count, class Powers>
        static Eigen::Matrix<double, Count, DIM> fixedControls(const Eigen::MatrixXd &transform,
                                                               int first_row, const Powers &normalized)
        {
            Eigen::Matrix<double, Count, DIM> controls = Eigen::Matrix<double, Count, DIM>::Zero();
            for (int power = 0; power < Count; ++power)
            {
                controls.noalias() +=
                    transform.col(power).template segment<Count>(first_row) * normalized.row(power);
            }
            return controls;
        }

        /** @brief Convert one normalized polynomial to all its Bezier pieces.
         * @tparam Count Fixed number of controls in each piece.
         * @param segment Source segment with normalized derivatives already available.
         * @note Each column of the transform is contiguous across the controls of a piece.
         */
        template <int Count>
        void writeFixedControls(int segment)
        {
            const auto normalized = normalized_derivative_.template middleRows<Count>(segment * Count);
            const auto &transform = kernel_->stacked_power_to_control;
            const int rows = kernel_->leaves_per_segment * Count;
            for (int row = 0; row < rows; row += Count)
            {
                controls_.template middleRows<Count>(segment * rows + row) =
                    fixedControls<Count>(transform, row, normalized);
            }
        }

        /** @brief Accumulate adjacent control points together to reuse each normalized coefficient.
         * @param segment Source index with normalized derivatives already available.
         * @note Writes this segment's leaves without allocation. Handle an odd final row separately.
         */
        void writeDynamicControls(int segment)
        {
            const int count = controlsPerPiece();
            const auto normalized = normalized_derivative_.middleRows(segment * count, count);
            const auto &transform = kernel_->stacked_power_to_control;
            const int control_count = kernel_->leaves_per_segment * count;
            const int first_row = segment * control_count;
            int row = 0;
            for (; row + 1 < control_count; row += 2)
            {
                Eigen::Matrix<double, 2, DIM> pair = Eigen::Matrix<double, 2, DIM>::Zero();
                // The second row sets the last nonzero power of this pair in the first leaf.
                const int powers = row < count ? std::min(row + 2, count) : count;
                for (int power = 0; power < powers; ++power)
                {
                    pair.noalias() += transform.template block<2, 1>(row, power) * normalized.row(power);
                }
                controls_.template middleRows<2>(first_row + row) = pair;
            }
            if (row < control_count)
            {
                RowVector control = RowVector::Zero();
                for (int power = 0; power < count; ++power)
                {
                    control += transform(row, power) * normalized.row(power);
                }
                controls_.row(first_row + row) = control;
            }
        }

        /** @brief Cache duration scales and normalize one source segment into a workspace slot.
         * @param segment Destination slot, zero for a streaming workspace.
         * @param source Segment index in the input coefficient matrix.
         * @param duration Positive physical duration in seconds.
         * @param coefficients Ascending local powers of the source polynomial.
         */
        void normalizeSegment(int segment, int source, double duration, const CoefficientMatrix &coefficients)
        {
            const int count = controlsPerPiece();
            // Power j of derivative r has scale (j+r)! / j! times duration^j.
            const int base = source * kernel_->source_num_coeffs + kernel_->derivative_order;
            auto scales = coefficient_scales_.row(segment);
            // Preparation clears cached durations. Valid source durations are strictly positive.
            if (duration != source_durations_(segment))
            {
                source_durations_(segment) = duration;
                scales(0) = kernel_->derivative_factors(0);
                double duration_power = 1.0;
                for (int power = 1; power < count; ++power)
                {
                    duration_power *= duration;
                    scales(power) = kernel_->derivative_factors(power) * duration_power;
                }
            }
            auto normalized = normalized_derivative_.middleRows(segment * count, count);
            for (int power = 0; power < count; ++power)
            {
                normalized.row(power) = scales(power) * coefficients.row(base + power);
            }
        }

        /** @brief Refresh hull controls and adjoint caches at the prepared topology.
         * @param breakpoints Strictly increasing physical times, one per segment boundary.
         * @param coefficients Borrowed local-power coefficients; normalized derivatives are retained for the adjoint.
         * @pre The workspace is prepared and the source matches its topology and numerical range.
         * @note Requires exclusive workspace access; fixed-topology updates do not allocate.
         */
        void update(const std::vector<double> &breakpoints, const CoefficientMatrix &coefficients)
        {
            // Every segment has the same control count. Select the fixed-size kernel once.
            dispatchControlCount(
                [&](auto width)
                {
                    constexpr int count = decltype(width)::value;
                    const int leaves = kernel_->leaves_per_segment;
                    for (int segment = 0; segment < num_source_segments_; ++segment)
                    {
                        const double start = breakpoints[segment];
                        const double duration = breakpoints[segment + 1] - start;
                        normalizeSegment(segment, segment, duration, coefficients);
                        if constexpr (count == Eigen::Dynamic)
                        {
                            writeDynamicControls(segment);
                        }
                        else
                        {
                            writeFixedControls<count>(segment);
                        }

                        const double piece_duration = duration / leaves;
                        for (int leaf = 0; leaf < leaves; ++leaf)
                        {
                            auto &piece = pieces_[segment * leaves + leaf];
                            piece.start_time = start + piece.source_fraction_begin * duration;
                            piece.duration = piece_duration;
                        }
                    }
                });
            initialized_ = true;
        }
    };

    /** @brief 由单段 Bernstein 导数控制点给出欧氏范数浮点界，不保证向外舍入。
     * @param polynomial 借用的有效源，系数按局部秒数升幂排列。
     * @param segment_index 从零开始的原段号。
     * @param derivative 非负物理导数阶，超过次数时为零。
     * @return 控制点最大模，或段号、非有限转换错误。仅使用定长栈向量。
     */
    template <int DIM, int MaxCoefficients>
    StatusOr<double> derivativeNormBound(const PPolyND<DIM, MaxCoefficients> &polynomial, int segment_index,
                                         DerivativeOrder derivative)
    {
        if (!polynomial.isValid() || segment_index < 0 || segment_index >= polynomial.numSegments() ||
            derivative.value() < 0)
        {
            return Status{ErrorCode::OutOfRange, "Invalid segment or derivative"};
        }
        const auto piece = polynomial[segment_index];
        const auto coefficients = piece.coefficients();
        if (!detail::allFinite(coefficients))
        {
            return Status{ErrorCode::InvalidInput, "Nonfinite coefficients"};
        }
        const int order = derivative.value();
        const int degree = polynomial.coefficientCount() - 1 - order;
        double bound = 0;
        for (int i = 0; i <= degree; ++i)
        {
            // 递推 C(i,k)/C(degree,k)、时长幂及下降阶乘的乘积，无需生成转换矩阵。
            using Row = Eigen::Matrix<long double, 1, DIM>;
            Row control = Row::Zero();
            long double factor = 1;
            for (int k = 2; k <= order; ++k)
            {
                factor *= k;
            }
            for (int k = 0; k <= i; ++k)
            {
                control += factor * coefficients.row(k + order).template cast<long double>();
                if (k < i)
                {
                    factor *= static_cast<long double>(piece.duration()) * (i - k) / (degree - k) *
                              (order + k + 1) / (k + 1);
                }
            }
            const double norm = static_cast<double>(control.stableNorm());
            if (!std::isfinite(norm))
            {
                return Status{ErrorCode::NumericalFailure, "Nonfinite Bernstein bound", segment_index};
            }
            bound = std::max(bound, norm);
        }
        return bound;
    }

    /** @brief Visit a fixed Bezier mesh while pruning branches with provably zero cost and gradient.
     * @tparam DIM Spatial dimension of each control point.
     * @note Each level uses the same power restriction as a dense hull at that depth. Only one node's
     *       controls are live at a time. Keep a separate workspace for each concurrent traversal.
     */
    template <int DIM>
    class BezierConstraintWorkspace
    {
    public:
        using Hull = ConvexHullWorkspace<DIM>;
        using CoefficientMatrix = typename Hull::CoefficientMatrix;

        /** @brief Prepare one reusable segment buffer and the immutable transforms for every level.
         * @param polynomial Valid source polynomial. Only its topology is read.
         * @param options Physical derivative order and final binary subdivision depth.
         * @return Success or the topology error. Rejected preparation clears the workspace.
         */
        template <int MaxCoefficients>
        Status prepare(const PPolyND<DIM, MaxCoefficients> &polynomial, HullOptions options)
        {
            const int count = polynomial.coefficientCount();
            const auto storage = Hull::storageRequirements(polynomial, options);
            if (!storage)
            {
                *this = {};
                return storage.status();
            }

            // The normalized powers are shared by every node of a source segment.
            if (auto prepared = segment_.prepare(1, count, {options.derivative_order, 0}); !prepared)
            {
                *this = {};
                return prepared;
            }
            levels_.resize(options.subdivision_depth + 1);
            levels_.front() = segment_.kernel_;
            partials_.resize(segment_.controlsPerPiece(), DIM);
            for (int depth = 1; depth <= options.subdivision_depth; ++depth)
            {
                levels_[depth] =
                    detail::HullKernelFactory::acquireKernel(count, options.derivative_order.value(), depth);
            }
            segments_ = polynomial.numSegments();
            return Status::success();
        }

        /** @brief 独占工作区，按流式布局检查全部叶片，调用结束后不保留整张网格。
         * @param polynomial 本次遍历借用的源。
         * @return 准备、拓扑、数值错误或成功。失败后可用原拓扑重试。
         */
        template <int MaxCoefficients>
        Status updateChecked(const PPolyND<DIM, MaxCoefficients> &polynomial)
        {
            if (levels_.empty())
            {
                return {ErrorCode::NotPrepared, "Constraint workspace not prepared"};
            }
            if (auto status = Hull::validateSource(polynomial, segments_, levels_.front()->source_num_coeffs);
                !status)
            {
                return status;
            }

            Status result;
            visitLeaves(polynomial, nullptr, [&](int piece, const CoefficientMatrix &controls)
            {
                if (result && !detail::allFinite(controls))
                {
                    result = {ErrorCode::NumericalFailure, "Nonfinite leaf controls", piece};
                }
            });
            return result;
        }

        /** @brief Visit unresolved leaves in the original segment-major order without allocating.
         * @param polynomial Valid polynomial matching the prepared topology, borrowed for this call.
         * @param certifies_zero Predicate (source segment, controls) for internal nodes only. True must
         *        guarantee zero cost and zero partials for every descendant, including roundoff margins.
         *        Pass nullptr to visit every leaf directly, without constructing any parent controls.
         * @param visit Callback (global leaf index, controls) for each remaining fixed-depth leaf.
         * @pre Successful preparation. Control references expire on callback return.
         * @note A common convex zero-penalty set containing all parent controls also contains every child
         *       control. Return false when uncertain. Depth zero always visits each original segment.
         */
        template <int MaxCoefficients, class Certificate, class Visitor>
        void visitLeaves(const PPolyND<DIM, MaxCoefficients> &polynomial, Certificate &&certifies_zero,
                         Visitor &&visit)
        {
            assert(!levels_.empty() && polynomial.isValid());
            assert(polynomial.numSegments() == segments_);
            assert(polynomial.coefficientCount() == levels_.front()->source_num_coeffs);

            const auto &times = polynomial.breakpoints();
            for (int segment = 0; segment < segments_; ++segment)
            {
                const double duration_s = times[segment + 1] - times[segment];
                segment_.normalizeSegment(0, segment, duration_s, polynomial.coefficients());
                if constexpr (std::is_same_v<std::decay_t<Certificate>, std::nullptr_t>)
                {
                    const auto &kernel = *levels_.back();
                    for (int index = 0; index < kernel.leaves_per_segment; ++index)
                    {
                        visit(segment * kernel.leaves_per_segment + index, nodeControls(kernel, index));
                    }
                }
                else
                {
                    visitBranch(segment, 0, 0, certifies_zero, visit);
                }
            }
        }

        /** @brief Fuse control conversion, a geometric penalty and its additive adjoint.
         * @param polynomial Valid polynomial matching the prepared topology.
         * @param certifies_zero Internal-node predicate as in visitLeaves(), or nullptr for every leaf.
         * @param penalty Callback (global leaf index, controls, zeroed partials) returning the scalar
         *        leaf cost. Write finite derivatives with respect to the controls only.
         * @param[in,out] output Matching coefficient and independent duration gradients. The common
         *        start time is unchanged. Output storage must not alias the input polynomial.
         * @return Sum of leaf costs in mesh order. Requires successful preparation and exclusive use.
         * @note Control and gradient references expire on callback return. No callback may reenter
         *       the workspace. A throwing callback can leave earlier leaf contributions in the output.
         */
        template <int MaxCoefficients, class Certificate, class Penalty, class GradientView>
        double evaluateAdd(const PPolyND<DIM, MaxCoefficients> &polynomial, Certificate &&certifies_zero,
                           Penalty &&penalty, GradientView &output)
        {
            assert(!levels_.empty());
            const auto &leaf = *levels_.back();
            assert(output.coefficients.rows() == segments_ * leaf.source_num_coeffs);
            assert(output.durations.size() == segments_);
            double cost = 0.0;

            // Only the current leaf's partials are live. Retain constant costs with zero gradient.
            const auto evaluate = [&](int piece, const CoefficientMatrix &controls)
            {
                partials_.setZero();
                cost += penalty(piece, controls, partials_);
                if ((partials_.array() == 0.0).all())
                {
                    return;
                }

                // The scratch slot is segment zero. Shift its outputs to the original source segment.
                const int source = piece / leaf.leaves_per_segment;
                const int offset = (piece % leaf.leaves_per_segment) * (leaf.degree + 1);
                const int count = leaf.source_num_coeffs;
                auto coefficients = output.coefficients.middleRows(source * count, count);
                auto duration = output.durations.segment(source, 1);
                segment_.dispatchControlCount(
                    [&](auto width)
                    {
                        segment_.template backwardRange<decltype(width)::value>(
                            leaf, 0, offset, partials_, coefficients, duration);
                    });
            };
            visitLeaves(polynomial, certifies_zero, evaluate);
            return cost;
        }

    private:
        Hull segment_;
        CoefficientMatrix partials_;
        int segments_ = 0;
        std::vector<std::shared_ptr<const detail::ConvexHullKernel>> levels_;

        /** @brief Convert one node directly from normalized powers into the reusable control buffer.
         * @param kernel Transform at this node's depth.
         * @param index Local node index within that level.
         * @return Borrowed controls overwritten by the next node.
         */
        const CoefficientMatrix &nodeControls(const detail::ConvexHullKernel &kernel, int index)
        {
            const int width = kernel.degree + 1;
            const auto &transform = kernel.stacked_power_to_control;
            auto &controls = segment_.controls_;
            segment_.dispatchControlCount(
                [&](auto count)
                {
                    constexpr int rows = decltype(count)::value;
                    if constexpr (rows == Eigen::Dynamic)
                    {
                        const auto block = transform.middleRows(index * width, width);
                        controls.noalias() = block.lazyProduct(segment_.normalized_derivative_);
                    }
                    else
                    {
                        controls.template topRows<rows>() = Hull::template fixedControls<rows>(
                            transform, index * rows, segment_.normalized_derivative_);
                    }
                });
            return controls;
        }

        /** @brief Descend only when the shared convex constraint cannot certify this branch.
         * @param segment Original source segment index.
         * @param depth Current depth, bounded by the validated topology.
         * @param index Local node index at this depth.
         * @param[in,out] certifies_zero Internal-node predicate.
         * @param[in,out] visit Fixed-depth leaf visitor.
         */
        template <class Certificate, class Visitor>
        void visitBranch(int segment, int depth, int index, Certificate &certifies_zero, Visitor &visit)
        {
            const auto &kernel = *levels_[depth];
            const auto &controls = nodeControls(kernel, index);
            if (depth == levels_.back()->subdivision_depth)
            {
                visit(segment * kernel.leaves_per_segment + index, controls);
                return;
            }
            if (certifies_zero(segment, controls))
            {
                return;
            }

            // Child transforms use the same source powers, so the parent buffer can be overwritten.
            visitBranch(segment, depth + 1, 2 * index, certifies_zero, visit);
            visitBranch(segment, depth + 1, 2 * index + 1, certifies_zero, visit);
        }
    };

    /** @brief Joint position, velocity and acceleration controls on a shared Bezier subdivision.
     *
     * Each source segment starts at its own constant and linear power coefficients. Integrating
     * acceleration controls twice avoids subtracting nearby positions on short or translated curves.
     * Use independent ConvexHullWorkspace objects when only a subset of derivatives is needed.
     * @tparam DIM Spatial dimension of each control point.
     */
    template <int DIM>
    class BezierKinematicsWorkspace
    {
    public:
        using Hull = ConvexHullWorkspace<DIM>;
        using CoefficientMatrix = typename Hull::CoefficientMatrix;
        using RowVector = typename Hull::RowVector;

        /** @brief Allocate all three control sets and the acceleration adjoint scratch buffer.
         * @param polynomial Valid source polynomial of degree at least two.
         * @param subdivision_depth Binary subdivision depth shared by all three derivatives.
         * @return 成功后需更新才能访问控制点，源或拓扑错误清空工作区。
         */
        template <int MaxCoefficients>
        Status prepare(const PPolyND<DIM, MaxCoefficients> &polynomial, int subdivision_depth = 0)
        {
            // 位置控制点最多，先验证对应的最大行数。
            const auto storage = Hull::storageRequirements(polynomial, {Deriv::Pos, subdivision_depth});
            if (!storage || polynomial.coefficientCount() < 3)
            {
                *this = {};
                return storage ? Status{ErrorCode::InvalidInput, "Expected degree at least two"}
                               : storage.status();
            }
            if (auto status = acceleration_hull_.prepare(polynomial, {Deriv::Acc, subdivision_depth});
                !status)
            {
                *this = {};
                return status;
            }
            const Eigen::Index pieces = acceleration_hull_.numPieces();
            const int degree = acceleration_hull_.sourceDegree();
            positions_.resize(pieces * (degree + 1), DIM);
            velocities_.resize(pieces * degree, DIM);
            acceleration_partials_.resize(pieces * (degree - 1), DIM);
            return {};
        }

        /** @brief Check that all three control sets have an accepted topology.
         * @return True after successful preparation, including before the first update.
         */
        bool isPrepared() const
        {
            return acceleration_hull_.isPrepared();
        }

        /** @brief Refresh all controls in piece-major order without allocation.
         * @param polynomial Valid source matching the prepared topology.
         * @note Requires exclusive access. Integration restarts at each source segment boundary.
         */
        template <int MaxCoefficients>
        void update(const PPolyND<DIM, MaxCoefficients> &polynomial)
        {
            acceleration_hull_.update(polynomial);
            integrateControls(polynomial);
        }

        /** @brief 检查加速度凸包并验证两次积分的有限性。
         * @param polynomial 在本次独占更新中借用的同拓扑源。
         * @return 准备、输入、转换或积分错误，成功时三套控制点均可用。
         */
        template <int MaxCoefficients>
        Status updateChecked(const PPolyND<DIM, MaxCoefficients> &polynomial)
        {
            if (auto status = acceleration_hull_.updateChecked(polynomial); !status)
            {
                return status;
            }
            integrateControls(polynomial);
            if (!detail::allFinite(positions_) || !detail::allFinite(velocities_))
            {
                acceleration_hull_.initialized_ = false;
                return {ErrorCode::NumericalFailure, "Nonfinite integrated controls"};
            }
            return {};
        }

    private:
        /** @brief 对已更新的加速度积分，按原段重置初值。
         * @param polynomial 与加速度凸包一致的有效源。
         */
        template <int MaxCoefficients>
        void integrateControls(const PPolyND<DIM, MaxCoefficients> &polynomial)
        {
            const auto &coefficients = polynomial.coefficients();
            const int degree = acceleration_hull_.sourceDegree();
            const int leaves = acceleration_hull_.piecesPerSegment();
            for (int segment = 0; segment < acceleration_hull_.numSourceSegments(); ++segment)
            {
                const int first = segment * leaves;
                const double width = acceleration_hull_.pieceInfo(first).duration;
                const double position_step = width / degree;
                const double velocity_step = width / (degree - 1);
                // Keep small displacements separate from the initial values until storing each control.
                const auto initial_position = coefficients.row(segment * (degree + 1));
                const auto initial_velocity = coefficients.row(segment * (degree + 1) + 1);
                RowVector displacement = RowVector::Zero();
                RowVector velocity_change = RowVector::Zero();
                RowVector velocity = initial_velocity;
                for (int piece = first; piece < first + leaves; ++piece)
                {
                    const int p = piece * (degree + 1);
                    const int v = piece * degree;
                    const int a = piece * (degree - 1);
                    // Adjacent leaves share their endpoint values, but retain distinct gradient rows.
                    positions_.row(p) = initial_position + displacement;
                    velocities_.row(v) = velocity;
                    for (int i = 0; i < degree - 1; ++i)
                    {
                        displacement += position_step * velocity;
                        velocity_change += velocity_step * accelerations().row(a + i);
                        velocity = initial_velocity + velocity_change;
                        positions_.row(p + i + 1) = initial_position + displacement;
                        velocities_.row(v + i + 1) = velocity;
                    }
                    displacement += position_step * velocity;
                    positions_.row(p + degree) = initial_position + displacement;
                }
            }
        }

    public:
        /** @brief Borrow the shared subdivision and its physical timing.
         * @return Acceleration workspace with piece indices common to all three outputs.
         */
        const Hull &accelerationHull() const &
        {
            return acceleration_hull_;
        }

        /** @brief Borrow position controls.
         * @return Source degree plus one rows per piece, valid until the next update or preparation.
         */
        const CoefficientMatrix &positions() const &
        {
            return positions_;
        }

        /** @brief Borrow velocity controls.
         * @return Source degree rows per piece, valid until the next update or preparation.
         */
        const CoefficientMatrix &velocities() const &
        {
            return velocities_;
        }

        /** @brief Borrow acceleration controls.
         * @return Source degree minus one rows per piece, valid until the next update or preparation.
         */
        const CoefficientMatrix &accelerations() const &
        {
            return acceleration_hull_.controls();
        }

        const Hull &accelerationHull() const && = delete;
        const CoefficientMatrix &positions() const && = delete;
        const CoefficientMatrix &velocities() const && = delete;
        const CoefficientMatrix &accelerations() const && = delete;

        /** @brief Add the joint adjoint, including the duration dependence of both integration steps.
         * @param position_gradients Partial derivatives matching positions().
         * @param velocity_gradients Partial derivatives matching velocities().
         * @param acceleration_gradients Partial derivatives matching accelerations().
         * @param[in,out] coefficient_gradients Source local-power partials, accumulated in place.
         * @param[in,out] duration_gradients Direct source duration partials at fixed coefficients.
         * @pre Updated workspace and matching finite buffers. Inputs and outputs must not alias.
         * @note Requires exclusive workspace access. Reuses prepared storage.
         */
        void backwardAdd(const CoefficientMatrix &position_gradients,
                         const CoefficientMatrix &velocity_gradients,
                         const CoefficientMatrix &acceleration_gradients,
                         Eigen::Ref<CoefficientMatrix> coefficient_gradients,
                         Eigen::Ref<Eigen::VectorXd> duration_gradients)
        {
            const ControlPartials partials{position_gradients, velocity_gradients, acceleration_gradients};
            checkShapes(partials, coefficient_gradients, duration_gradients);
            const IntegrationMesh mesh(acceleration_hull_);
            const int leaves = mesh.leaves;
            const auto select_all = [](int)
            {
                return true;
            };
            for (int segment = 0; segment < acceleration_hull_.numSourceSegments(); ++segment)
            {
                backwardSegment(mesh, segment, (segment + 1) * leaves, partials, select_all,
                                coefficient_gradients, duration_gradients);
            }
            acceleration_hull_.backwardAdd(acceleration_partials_, coefficient_gradients, duration_gradients);
        }

        /** @brief Add a joint adjoint for the union of active position, velocity and acceleration leaves.
         * @param position_gradients Full position buffer. Only selected rows are read.
         * @param velocity_gradients Full velocity buffer. Only selected rows are read.
         * @param acceleration_gradients Full acceleration buffer. Only selected rows are read.
         * @param active_pieces Strictly increasing leaf indices. An empty list adds nothing.
         * @param[in,out] coefficient_gradients Source local-power partials.
         * @param[in,out] duration_gradients Independent physical duration partials at fixed coefficients.
         * @pre Updated workspace and matching, non-aliasing buffers. Selected partials must be finite.
         */
        void backwardActiveAdd(const CoefficientMatrix &position_gradients,
                               const CoefficientMatrix &velocity_gradients,
                               const CoefficientMatrix &acceleration_gradients,
                               const std::vector<int> &active_pieces,
                               Eigen::Ref<CoefficientMatrix> coefficient_gradients,
                               Eigen::Ref<Eigen::VectorXd> duration_gradients)
        {
            const ControlPartials partials{position_gradients, velocity_gradients, acceleration_gradients};
            checkShapes(partials, coefficient_gradients, duration_gradients);
            if (active_pieces.empty())
            {
                return;
            }
            assert(acceleration_hull_.validSelection(active_pieces));
            if (active_pieces.size() == static_cast<std::size_t>(acceleration_hull_.numPieces()))
            {
                backwardAdd(position_gradients, velocity_gradients, acceleration_gradients,
                            coefficient_gradients, duration_gradients);
                return;
            }

            // Integration restarts at each source knot. A selected leaf only depends on its own prefix.
            const IntegrationMesh mesh(acceleration_hull_);
            const int leaves = mesh.leaves;
            auto next = active_pieces.rbegin();
            const auto consume = [&](int piece)
            {
                if (next == active_pieces.rend() || *next != piece)
                {
                    return false;
                }
                ++next;
                return true;
            };
            while (next != active_pieces.rend())
            {
                const int last = *next;
                const int segment = last / leaves;
                backwardSegment(mesh, segment, last + 1, partials, consume, coefficient_gradients,
                                duration_gradients);

                // Ignore the untouched suffix of the scratch buffer, including values from older calls.
                const int first = segment * leaves;
                const int width = acceleration_hull_.controlsPerPiece();
                const auto prefix = acceleration_partials_.middleRows(first * width, (last + 1 - first) * width);
                acceleration_hull_.dispatchControlCount(
                    [&](auto count)
                    {
                        acceleration_hull_.template backwardRange<decltype(count)::value>(
                            *acceleration_hull_.kernel_, segment, 0, prefix, coefficient_gradients,
                            duration_gradients);
                    });
            }
        }

    private:
        /** @brief Duration derivatives of both integration steps at the prepared topology. */
        struct IntegrationMesh
        {
            int degree;
            int leaves;
            double position_scale;
            double velocity_scale;

            /** @brief Derive both scale factors once for all source segments.
             * @param acceleration Prepared acceleration controls on the common mesh.
             */
            explicit IntegrationMesh(const Hull &acceleration)
                : degree(acceleration.sourceDegree()), leaves(acceleration.piecesPerSegment()),
                  position_scale(1.0 / leaves / degree), velocity_scale(1.0 / leaves / (degree - 1))
            {
            }
        };

        /** @brief Borrowed, piece-major partials with different row counts per derivative. */
        struct ControlPartials
        {
            const CoefficientMatrix &position;
            const CoefficientMatrix &velocity;
            const CoefficientMatrix &acceleration;
        };

        /** @brief Check the shared storage preconditions for both adjoint paths in debug builds.
         * @param partials Input buffers matching the three control arrays.
         * @param coefficients Source coefficient output.
         * @param durations Source duration output in seconds.
         */
        void checkShapes([[maybe_unused]] const ControlPartials &partials,
                         [[maybe_unused]] const Eigen::Ref<CoefficientMatrix> &coefficients,
                         [[maybe_unused]] const Eigen::Ref<Eigen::VectorXd> &durations) const
        {
            assert(acceleration_hull_.isValid());
            assert(partials.position.rows() == positions_.rows());
            assert(partials.velocity.rows() == velocities_.rows());
            assert(partials.acceleration.rows() == accelerations().rows());
            assert(coefficients.rows() == acceleration_hull_.numSourceSegments() *
                                              (acceleration_hull_.sourceDegree() + 1));
            assert(durations.size() == acceleration_hull_.numSourceSegments());
        }

        /** @brief Reverse the integration chain up to the last selected leaf of one source segment.
         * @param mesh Fixed integration topology and duration factors.
         * @param segment Source index, with independent initial position and velocity.
         * @param end Exclusive global leaf index for the prefix to propagate.
         * @param partials Input control gradients. Unselected rows may be uninitialized.
         * @param is_active Called once per leaf in reverse order, including gaps.
         * @param[in,out] coefficient_gradients Accumulated source coefficient partials.
         * @param[in,out] duration_gradients Accumulated source duration partials at fixed coefficients.
         */
        template <class Selection>
        EIGEN_ALWAYS_INLINE void backwardSegment(const IntegrationMesh &mesh, int segment, int end,
                                                  const ControlPartials &partials, Selection is_active,
                                                  Eigen::Ref<CoefficientMatrix> coefficient_gradients,
                                                  Eigen::Ref<Eigen::VectorXd> duration_gradients)
        {
            const int degree = mesh.degree;
            const int first = segment * mesh.leaves;
            const double width = acceleration_hull_.pieceInfo(first).duration;
            const double position_step = width / degree;
            const double velocity_step = width / (degree - 1);
            RowVector position_partial = RowVector::Zero();
            RowVector velocity_partial = RowVector::Zero();
            double position_step_partial = 0.0;
            double velocity_step_partial = 0.0;

            // Even inactive leaves carry endpoint gradients from later active leaves.
            for (int piece = end - 1; piece >= first; --piece)
            {
                const bool active = is_active(piece);
                const int position_base = piece * (degree + 1);
                const int velocity_base = piece * degree;
                const int acceleration_base = piece * (degree - 1);
                if (active)
                {
                    position_partial += partials.position.row(position_base + degree);
                }
                for (int i = degree - 1; i >= 0; --i)
                {
                    position_step_partial += position_partial.dot(velocities_.row(velocity_base + i));
                    if (active)
                    {
                        velocity_partial += partials.velocity.row(velocity_base + i) +
                                            position_step * position_partial;
                        position_partial += partials.position.row(position_base + i);
                    }
                    else
                    {
                        velocity_partial += position_step * position_partial;
                    }
                    if (i > 0)
                    {
                        const int row = acceleration_base + i - 1;
                        velocity_step_partial += velocity_partial.dot(accelerations().row(row));
                        auto target = acceleration_partials_.row(row);
                        if (active)
                        {
                            target = partials.acceleration.row(row) + velocity_step * velocity_partial;
                        }
                        else
                        {
                            target = velocity_step * velocity_partial;
                        }
                    }
                }
            }

            // Position and velocity at the source knot are independent physical coefficients.
            coefficient_gradients.row(segment * (degree + 1)) += position_partial;
            coefficient_gradients.row(segment * (degree + 1) + 1) += velocity_partial;
            duration_gradients(segment) += mesh.position_scale * position_step_partial +
                                           mesh.velocity_scale * velocity_step_partial;
        }

        Hull acceleration_hull_;
        CoefficientMatrix positions_;
        CoefficientMatrix velocities_;
        CoefficientMatrix acceleration_partials_;
    };

    /** @brief Create an owning Bezier hull for one polynomial or its physical derivative.
     * @param polynomial Valid source; copied values do not borrow its lifetime.
     * @param derivative_order Physical derivative order, between zero and the source degree.
     * @param subdivision_depth Binary subdivision depth in [0, 16].
     * @return Updated workspace or an empty workspace if the topology is rejected. May allocate.
     */
    template <int DIM, int MaxCoefficients>
    inline ConvexHullWorkspace<DIM> toBezier(const PPolyND<DIM, MaxCoefficients> &polynomial,
                                             DerivativeOrder derivative_order = Deriv::Pos,
                                             int subdivision_depth = 0)
    {
        return ConvexHullWorkspace<DIM>::fromPPoly(polynomial, {derivative_order, subdivision_depth});
    }

} // namespace SplineTrajectory

#endif
