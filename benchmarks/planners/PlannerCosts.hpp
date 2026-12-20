/* Numerical adapters derived from GCOPTER (MIT) and SUPER (LGPL-3.0-or-later).
 * Copyright (c) 2021 Zhepei Wang and 2025 Yunfan REN.
 * See upstream snapshots and README.md for provenance, retained notices and exact adaptations. */
#pragma once
#include "ProblemData.hpp"
#include "SplineOptimizer.hpp"
#include <native.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace planner_benchmark {
using Native = upstream::Native;
#if PLANNER_GCOPTER
using Spline = SplineTrajectory::QuinticSplineND<3>;
inline constexpr const char *project = "gcopter";
#else
using Spline = SplineTrajectory::SepticSplineND<3>;
inline constexpr const char *project = "super";
#endif
using State = SplineTrajectory::IntegralState<3>;
using Partials = SplineTrajectory::IntegralGradient<3>;

/** @brief Read-only geometry in the native half-space and normalized-square vertex conventions. */
struct Geometry {
    upstream::PolyhedraH planes;
    upstream::PolyhedraV vertices;
    Eigen::VectorXi plane_indices, vertex_indices;
    explicit Geometry(const ProblemData &p) : plane_indices(p.segments), vertex_indices(p.segments-1) {
        for(int i=0;i<p.segments;++i) {
            Eigen::MatrixX4d h(p.usesPolytopeMap()?6:0,4);
            if(p.usesPolytopeMap()) for(int axis=0;axis<3;++axis) {
                h.row(2*axis).setZero(); h(2*axis,axis)=1; h(2*axis,3)=-p.corridor_boxes[i](axis+3);
                h.row(2*axis+1).setZero(); h(2*axis+1,axis)=-1; h(2*axis+1,3)=p.corridor_boxes[i](axis);
            }
            planes.push_back(h); plane_indices(i)=i;
        }
        for(int i=0;i<p.segments-1;++i) {
            Eigen::Matrix3Xd v(3,8);
            const auto &box=p.map_boxes[i];
            v.col(0)=box.head<3>()-box.tail<3>();
            for(int corner=1;corner<8;++corner) for(int axis=0;axis<3;++axis)
                v(axis,corner)=(corner&(1<<axis))?2*box(axis+3):0;
            vertices.push_back(v); vertex_indices(i)=i;
        }
    }
};

/** @brief Minimum signed sphere distances and their gradient, an exact ESDF for disjoint spheres.
 * @note The smallest-index sphere wins ties. Dense clearance checks are sampled, not continuous certificates. */
inline double distance(const ProblemData &p, const Vector &position, Vector *gradient=nullptr) {
    double closest=std::numeric_limits<double>::infinity();
    Vector direction=Vector::Zero();
    for(const auto &sphere:p.obstacles) {
        const Vector offset=position-sphere.head<3>();
        const double length=offset.norm(), value=length-sphere(3);
        if(value<closest) { closest=value; direction=length>1e-12?Vector(offset/length):Vector::Zero(); }
    }
    if(gradient) *gradient=direction;
    return closest;
}
struct PositionPenalty {
    const ProblemData &problem;
    double operator()(const Vector &position, Vector &gradient) const {
        if(problem.scenario!="esdf") return 0;
        Vector direction;
        const double violation=problem.clearance-distance(problem,position,&direction);
        double cost, derivative;
        if(!Native::smoothedL1(violation,problem.smooth,cost,derivative)) return 0;
        gradient-=problem.obstacle_weight*derivative*direction;
        return problem.obstacle_weight*cost;
    }
};

/** @brief Scalar form of the native positive-time map, matching its forward/inverse/pullback formulas. */
using TimeMap = SplineTrajectory::SmoothPositiveTime;

/** @brief Allocation-free native normalized-square box map, or Cartesian coordinates for ESDF. */
struct SpatialMap {
    const ProblemData *problem;
    const Geometry *geometry;
    int dimension(int) const { return problem->usesPolytopeMap()?8:3; }
    SplineTrajectory::StatusOr<Vector> forward(const Eigen::Ref<const Eigen::VectorXd> &x,int index) const {
        if(!problem->usesPolytopeMap()) return Vector(x);
        Eigen::Matrix<double,8,1> unit=x;
        unit.normalize();
        const Vector result = geometry->vertices[index-1].rightCols<7>()*unit.head<7>().cwiseProduct(unit.head<7>())+
                              geometry->vertices[index-1].col(0);
        if (!result.allFinite())
            return SplineTrajectory::Status{SplineTrajectory::ErrorCode::NumericalFailure, "Nonfinite spatial map output", index};
        return result;
    }
    SplineTrajectory::StatusOr<Eigen::VectorXd> inverse(const Vector &point,int index) const {
        if(!problem->usesPolytopeMap()) return Eigen::VectorXd(point);
        const auto &box=problem->map_boxes[index-1];
        const Vector ratio=((point-box.head<3>()).array()/box.tail<3>().array()+1)*0.5;
        Eigen::VectorXd result(8);
        for(int corner=0;corner<8;++corner) {
            double weight=1;
            for(int axis=0;axis<3;++axis) weight*=(corner&(1<<axis))?ratio(axis):1-ratio(axis);
            if(weight<0) return SplineTrajectory::Status{SplineTrajectory::ErrorCode::InvalidInput, "Initial waypoint outside map box", index};
            result(corner?corner-1:7)=std::sqrt(weight);
        }
        return Eigen::VectorXd(result);
    }
    SplineTrajectory::Status backward(const Eigen::Ref<const Eigen::VectorXd> &x,const Vector &gradient,
                      int index,Eigen::Ref<Eigen::VectorXd> output) const {
        if(!problem->usesPolytopeMap()) { output=gradient; return SplineTrajectory::Status::success(); }
        const double inverse=1/x.norm();
        const Eigen::Matrix<double,8,1> unit=x*inverse;
        output.head<7>()=(geometry->vertices[index-1].rightCols<7>().transpose()*gradient).array()*unit.head<7>().array()*2;
        output(7)=0;
        const double projection=unit.dot(output);
        output=(output-unit*projection)*inverse;

        return SplineTrajectory::Status::success();
    }
};
struct Parameterization { TimeMap time; SpatialMap space; SplineTrajectory::NoAuxiliaryMap auxiliary; };
using Optimizer = SplineTrajectory::SplineOptimizer<Spline,Parameterization>;

struct DurationCost {
    double weight;
    template<class Curve>
    SplineTrajectory::EvaluationResult operator()(const SplineTrajectory::ParameterView<Curve> &state,
        SplineTrajectory::ParameterGradientView<Curve> &output) const
    {
        const auto &times = state.durations;
        auto &gradient = output.durations;
        gradient.array()+=weight;
        return {weight*std::accumulate(times.begin(),times.end(),0.0), SplineTrajectory::Status::success()};
    }
};
/** @brief Add the native cubic penalty on mapped coordinate norms without overwriting physical gradients. */
struct DomainCost {
    const ProblemData &problem;
    SplineTrajectory::EvaluationResult operator()(const SplineTrajectory::DecisionView &view,Eigen::Ref<Eigen::VectorXd> gradient) const {
        if(!problem.usesPolytopeMap()) return {0, SplineTrajectory::Status::success()};
        double cost=0;
        for(const auto &variable:view.layout.waypoints) {
            const auto q=view.variables.segment(variable.offset,variable.dof);
            const double violation=q.squaredNorm()-1;
            if(violation>0) { cost+=violation*violation*violation; gradient.segment(variable.offset,variable.dof)+=6*violation*violation*q; }
        }
        return {cost, SplineTrajectory::Status::success()};
    }
};

/** @brief Unweighted point penalties for the serial structured optimizer.
 * @note The objective owns its flatness scratch. The optimizer applies quadrature weights.
 */
struct IntegralCost
{
    static constexpr int kDerivativeOrder = 3;

    /** @brief Bind the immutable problem and initialize the physical model.
     * @param input Planner data that must outlive this objective.
     * @param corridor Prepared geometry with the same lifetime.
     */
    IntegralCost(const ProblemData &input, const Geometry &corridor) : problem(input), geometry(corridor)
    {
        const auto &[mass, gravity, horizontal_drag, vertical_drag, parasitic_drag, smoothing] =
            problem.physical;
        flatmap.reset(mass, gravity, horizontal_drag, vertical_drag, parasitic_drag, smoothing);
    }

    /** @brief Evaluate one physical sample, keeping direct state gradients on inactive flatness constraints.
     * @param info Source segment and sample location in seconds.
     * @param state Physical position through jerk.
     * @param[out] out Unweighted state partials, initially zero.
     * @return Point cost or a numerical failure for a nonfinite flatness state.
     */
    SplineTrajectory::EvaluationResult operator()(const SplineTrajectory::IntegralPointInfo &info,
                                                  const State &state, Partials &out)
    {
        // Native spatial and derivative penalties act directly on the polynomial state.
        double cost = positionCost(info, state.p, out.p);
        addBound(state.v, kSpeed, kSpeedWeight, out.v, cost);
#if !PLANNER_GCOPTER
        addWaypointCost(info, state.p, out.p, cost);
        addBound(state.a, kAcceleration, kAccelerationWeight, out.a, cost);
        addBound(state.j, kJerk, kJerkWeight, out.j, cost);

        // SUPER enables both flatness penalties together.
        if (penaltyWeight(kOmegaWeight) <= 0.0 || penaltyWeight(kThrustWeight) <= 0.0)
        {
            return {cost, SplineTrajectory::Status::success()};
        }
#endif

        // Evaluate every enabled bound before deciding whether its pullback is needed.
        double thrust;
        Eigen::Vector4d quaternion;
        Vector omega;
        flatmap.forward(state.v, state.a, state.j, 0.0, 0.0, thrust, quaternion, omega);
        if (!std::isfinite(thrust) || !quaternion.allFinite() || !omega.allFinite())
        {
            return {cost, {SplineTrajectory::ErrorCode::NumericalFailure, "Nonfinite flatness state"}};
        }

        Vector omega_partial = Vector::Zero();
        Eigen::Vector4d quaternion_partial = Eigen::Vector4d::Zero();
        addBound(omega, kOmega, kOmegaWeight, omega_partial, cost);
#if PLANNER_GCOPTER
        addTiltCost(quaternion, quaternion_partial, cost);
#endif
        const double thrust_partial = addThrustCost(thrust, cost);
        if (thrust_partial == 0.0 && (quaternion_partial.array() == 0.0).all() &&
            (omega_partial.array() == 0.0).all())
        {
            return {cost, SplineTrajectory::Status::success()};
        }

        // The native pullback writes the combined gradient. Its input must not alias the destination.
        const Partials direct = out;
        double yaw_partial = 0.0;
        double yaw_rate_partial = 0.0;
#if PLANNER_GCOPTER
        flatmap.backward(direct.p, direct.v, thrust_partial, quaternion_partial, omega_partial,
                         out.p, out.v, out.a, out.j, yaw_partial, yaw_rate_partial);
#else
        flatmap.backward(direct.p, direct.v, direct.a, direct.j, thrust_partial, quaternion_partial,
                         omega_partial, out.p, out.v, out.a, out.j, yaw_partial, yaw_rate_partial);
#endif
        return {cost, SplineTrajectory::Status::success()};
    }

private:
    const ProblemData &problem;
    const Geometry &geometry;
    flatness::FlatnessMap flatmap;

    // The two upstream fixture formats assign different slots to the physical limits and weights.
#if PLANNER_GCOPTER
    enum BoundIndex
    {
        kSpeed, kOmega, kTilt, kThrustLower, kThrustUpper
    };
    enum WeightIndex
    {
        kCorridorWeight, kSpeedWeight, kOmegaWeight, kTiltWeight, kThrustWeight
    };
#else
    enum BoundIndex
    {
        kSpeed, kAcceleration, kJerk, kOmega, kThrustLower, kThrustUpper
    };
    enum WeightIndex
    {
        kCorridorWeight, kSpeedWeight, kAccelerationWeight, kJerkWeight, kWaypointWeight,
        kOmegaWeight, kThrustWeight
    };
#endif

    /** @brief Read a physical limit in the native fixture layout.
     * @param index Bound slot for this planner.
     * @return Physical limit in the units of the corresponding state.
     */
    double bound(BoundIndex index) const
    {
#if PLANNER_GCOPTER
        return problem.gcopter_bounds(index);
#else
        return problem.super_bounds(index);
#endif
    }

    /** @brief Read a penalty weight in the native fixture layout.
     * @param index Weight slot for this planner.
     * @return Configured multiplier for the selected penalty.
     */
    double penaltyWeight(WeightIndex index) const
    {
#if PLANNER_GCOPTER
        return problem.gcopter_weights(index);
#else
        return problem.super_weights(index);
#endif
    }

    /** @brief Accumulate the corridor and distance-field terms for one position.
     * @param info Source segment and sample location.
     * @param position Physical position in the corridor frame.
     * @param[in,out] partial Position partial.
     * @return Combined spatial penalty.
     */
    double positionCost(const SplineTrajectory::IntegralPointInfo &info, const Vector &position,
                        Vector &partial) const
    {
        const auto &planes = geometry.planes[info.segment_index];
        constexpr int dimensions = Spline::kDimension;
        const double weight = penaltyWeight(kCorridorWeight);
        double cost = 0.0;
        for (Eigen::Index row = 0; row < planes.rows(); ++row)
        {
            const Vector normal = planes.row(row).head<dimensions>().transpose();
            const double residual = normal.dot(position) + planes(row, dimensions);
            double penalty;
            double derivative;
            if (Native::smoothedL1(residual, problem.smooth, penalty, derivative))
            {
                partial += weight * derivative * normal;
                cost += weight * penalty;
            }
        }
        return cost + PositionPenalty{problem}(position, partial);
    }

    /** @brief Penalize a squared norm above its physical limit.
     * @param value Vector in the units of the selected bound.
     * @param bound_index Index of the norm limit.
     * @param weight_index Index of its penalty weight.
     * @param[in,out] partial Gradient with respect to value.
     * @param[in,out] cost Unweighted point cost.
     */
    void addBound(const Vector &value, BoundIndex bound_index, WeightIndex weight_index,
                  Vector &partial, double &cost) const
    {
        const double limit = bound(bound_index);
        const double weight = penaltyWeight(weight_index);
        double penalty;
        double derivative;
        if (weight > 0.0 && Native::smoothedL1(value.squaredNorm() - limit * limit, problem.smooth,
                                               penalty, derivative))
        {
            partial += weight * derivative * 2.0 * value;
            cost += weight * penalty;
        }
    }

#if PLANNER_GCOPTER
    /** @brief Apply GCOPTER's tilt-angle bound.
     * @param quaternion Unit attitude with the scalar component first.
     * @param[in,out] partial Quaternion partials.
     * @param[in,out] cost Unweighted point cost.
     */
    void addTiltCost(const Eigen::Vector4d &quaternion, Eigen::Vector4d &partial, double &cost) const
    {
        constexpr int x = 1;
        constexpr int y = 2;
        const double cosine = 1.0 - 2.0 * (quaternion(x) * quaternion(x) + quaternion(y) * quaternion(y));
        double penalty;
        double derivative;
        if (Native::smoothedL1(std::acos(cosine) - bound(kTilt), problem.smooth, penalty, derivative))
        {
            const double weight = penaltyWeight(kTiltWeight);
            partial += weight * derivative / std::sqrt(1.0 - cosine * cosine) * 4.0 *
                       Eigen::Vector4d(0.0, quaternion(x), quaternion(y), 0.0);
            cost += weight * penalty;
        }
    }
#else
    /** @brief Apply SUPER's waypoint cost on both copies of each internal knot.
     * @param info Sample location and endpoint flags.
     * @param position Physical position in the waypoint frame.
     * @param[in,out] partial Position partial.
     * @param[in,out] cost Unweighted point cost.
     */
    void addWaypointCost(const SplineTrajectory::IntegralPointInfo &info, const Vector &position,
                         Vector &partial, double &cost) const
    {
        const double weight = penaltyWeight(kWaypointWeight);
        const int waypoint = info.waypointIndex();
        if (weight <= 0.0 || waypoint <= 0 || waypoint >= problem.segments)
        {
            return;
        }

        const Vector difference = position - problem.waypoints.row(waypoint).transpose();
        double penalty;
        double derivative;
        if (Native::smoothedL1(difference.squaredNorm(), problem.smooth, penalty, derivative))
        {
            partial += weight * derivative * 2.0 * difference;
            cost += weight * penalty;
        }
    }
#endif

    /** @brief Apply the two-sided thrust penalty using the native centered interval.
     * @param thrust Physical thrust produced by the forward map.
     * @param[in,out] cost Unweighted point cost.
     * @return Thrust partial, exactly zero inside the permitted interval.
     */
    double addThrustCost(double thrust, double &cost) const
    {
        const double mean = 0.5 * (bound(kThrustLower) + bound(kThrustUpper));
        const double radius = 0.5 * std::abs(bound(kThrustUpper) - bound(kThrustLower));
        const double offset = thrust - mean;
        double penalty;
        double derivative;
        if (!Native::smoothedL1(offset * offset - radius * radius, problem.smooth, penalty, derivative))
        {
            return 0.0;
        }
        const double weight = penaltyWeight(kThrustWeight);
        cost += weight * penalty;
        return weight * derivative * 2.0 * offset;
    }
};

inline SplineTrajectory::SplineInput<Spline::kDimension> splineProblem(const ProblemData &p) {
    SplineTrajectory::SplineInput<Spline::kDimension> problem;
    problem.durations=p.durations; problem.waypoints=p.waypoints;
    problem.boundary.start.v=p.start_derivatives.col(0); problem.boundary.end.v=p.end_derivatives.col(0);
    problem.boundary.start.a=p.start_derivatives.col(1); problem.boundary.end.a=p.end_derivatives.col(1);
    problem.boundary.start.j=p.start_derivatives.col(2); problem.boundary.end.j=p.end_derivatives.col(2);
    return problem;
}
}
