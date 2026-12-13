#include "builtins.hpp"

#include "argos/math.hpp"

#include <stdexcept>
#include <utility>

namespace argos::mission {

namespace {

const argos::gnc::SpacecraftSnapshot* find_spacecraft_by_name(
    const TransitionContext& ctx,
    const std::string& name
) {
    for (const auto& sc : ctx.spacecrafts) {
        if (sc.name == name) {
            return &sc;
        }
    }
    return nullptr;
}

}  // namespace

ComparisonOp parse_comparison_op(const std::string& op) {
    if (op == "<") {
        return ComparisonOp::LESS;
    }
    if (op == "<=") {
        return ComparisonOp::LESS_EQUAL;
    }
    if (op == ">") {
        return ComparisonOp::GREATER;
    }
    if (op == ">=") {
        return ComparisonOp::GREATER_EQUAL;
    }
    throw std::invalid_argument(
        "Unsupported comparison operator '" + op + "'. Expected one of '<', '<=', '>', '>='."
    );
}

bool compare_scalar(double lhs, double rhs, ComparisonOp op) noexcept {
    switch (op) {
        case ComparisonOp::LESS:
            return lhs < rhs;
        case ComparisonOp::LESS_EQUAL:
            return lhs <= rhs;
        case ComparisonOp::GREATER:
            return lhs > rhs;
        case ComparisonOp::GREATER_EQUAL:
            return lhs >= rhs;
    }
    return false;
}

// ============================================================================
// TimeTransition
// ============================================================================

TimeTransition::TimeTransition(double time_threshold, ComparisonOp op)
    : time_threshold_(time_threshold), op_(op) {}

void TimeTransition::configure(const argos::gnc::Params& params) {
    time_threshold_ = params.require_double("time_threshold");
    op_ = parse_comparison_op(params.get_string("comparison", ">="));
}

std::unique_ptr<TransitionConditionBase> TimeTransition::clone() const {
    return std::make_unique<TimeTransition>(*this);
}

bool TimeTransition::evaluate(const TransitionContext& ctx) {
    return compare_scalar(ctx.t, time_threshold_, op_);
}

// ============================================================================
// PhaseDurationTransition
// ============================================================================

PhaseDurationTransition::PhaseDurationTransition(double duration, ComparisonOp op)
    : duration_(duration), op_(op) {}

void PhaseDurationTransition::configure(const argos::gnc::Params& params) {
    duration_ = params.require_double("duration");
    op_ = parse_comparison_op(params.get_string("comparison", ">="));
}

std::unique_ptr<TransitionConditionBase> PhaseDurationTransition::clone() const {
    return std::make_unique<PhaseDurationTransition>(*this);
}

bool PhaseDurationTransition::evaluate(const TransitionContext& ctx) {
    return compare_scalar(ctx.time_in_phase, duration_, op_);
}

// ============================================================================
// RelativeDistanceTransition
// ============================================================================

RelativeDistanceTransition::RelativeDistanceTransition(
    double threshold,
    ComparisonOp op,
    std::string target_name,
    std::optional<argos::gnc::Vec3> reference_point,
    bool use_navigation
)
    : threshold_(threshold),
      op_(op),
      target_name_(std::move(target_name)),
      reference_point_(reference_point),
      use_navigation_(use_navigation) {}

void RelativeDistanceTransition::configure(const argos::gnc::Params& params) {
    threshold_ = params.require_double("threshold");
    op_ = parse_comparison_op(params.get_string("comparison", "<="));
    target_name_ = params.get_string("target_name", "");
    if (params.has("reference_point")) {
        reference_point_ = params.require_vec3("reference_point");
    } else {
        reference_point_.reset();
    }
    use_navigation_ = params.get_bool("use_navigation", false);
}

std::unique_ptr<TransitionConditionBase> RelativeDistanceTransition::clone() const {
    return std::make_unique<RelativeDistanceTransition>(*this);
}

bool RelativeDistanceTransition::evaluate(const TransitionContext& ctx) {
    const argos::gnc::Vec3 self_pos = use_navigation_
        ? ctx.self.navigation_data.spacecraft_state.position
        : ctx.self.snapshot.true_state.position;

    argos::gnc::Vec3 ref_pos = argos::gnc::zero_vec3();
    if (reference_point_.has_value()) {
        ref_pos = *reference_point_;
    } else if (use_navigation_ && target_name_.empty()) {
        ref_pos = ctx.self.navigation_data.target_state.position;
    } else {
        const std::string& resolved_target = target_name_.empty()
            ? ctx.self.snapshot.target_name
            : target_name_;
        if (resolved_target.empty()) {
            throw std::invalid_argument(
                "RelativeDistanceTransition requires a target_name, spacecraft target, or reference_point."
            );
        }
        const auto* target_sc = find_spacecraft_by_name(ctx, resolved_target);
        if (target_sc == nullptr) {
            throw std::invalid_argument(
                "Target spacecraft '" + resolved_target + "' not found in TransitionContext."
            );
        }
        ref_pos = target_sc->true_state.position;
    }

    const double dist = argos::gnc::math::norm(argos::gnc::math::sub(self_pos, ref_pos));
    return compare_scalar(dist, threshold_, op_);
}

// ============================================================================
// RelativeVelocityTransition
// ============================================================================

RelativeVelocityTransition::RelativeVelocityTransition(
    double threshold,
    ComparisonOp op,
    std::string target_name,
    std::optional<argos::gnc::Vec3> reference_velocity,
    bool use_navigation
)
    : threshold_(threshold),
      op_(op),
      target_name_(std::move(target_name)),
      reference_velocity_(reference_velocity),
      use_navigation_(use_navigation) {}

void RelativeVelocityTransition::configure(const argos::gnc::Params& params) {
    threshold_ = params.require_double("threshold");
    op_ = parse_comparison_op(params.get_string("comparison", "<="));
    target_name_ = params.get_string("target_name", "");
    if (params.has("reference_velocity")) {
        reference_velocity_ = params.require_vec3("reference_velocity");
    } else {
        reference_velocity_.reset();
    }
    use_navigation_ = params.get_bool("use_navigation", false);
}

std::unique_ptr<TransitionConditionBase> RelativeVelocityTransition::clone() const {
    return std::make_unique<RelativeVelocityTransition>(*this);
}

bool RelativeVelocityTransition::evaluate(const TransitionContext& ctx) {
    const argos::gnc::Vec3 self_vel = use_navigation_
        ? ctx.self.navigation_data.spacecraft_state.velocity
        : ctx.self.snapshot.true_state.velocity;

    argos::gnc::Vec3 ref_vel = argos::gnc::zero_vec3();
    if (reference_velocity_.has_value()) {
        ref_vel = *reference_velocity_;
    } else if (use_navigation_ && target_name_.empty()) {
        ref_vel = ctx.self.navigation_data.target_state.velocity;
    } else {
        const std::string& resolved_target = target_name_.empty()
            ? ctx.self.snapshot.target_name
            : target_name_;
        if (resolved_target.empty()) {
            throw std::invalid_argument(
                "RelativeVelocityTransition requires a target_name, spacecraft target, or reference_velocity."
            );
        }
        const auto* target_sc = find_spacecraft_by_name(ctx, resolved_target);
        if (target_sc == nullptr) {
            throw std::invalid_argument(
                "Target spacecraft '" + resolved_target + "' not found in TransitionContext."
            );
        }
        ref_vel = target_sc->true_state.velocity;
    }

    const double rel_speed = argos::gnc::math::norm(argos::gnc::math::sub(self_vel, ref_vel));
    return compare_scalar(rel_speed, threshold_, op_);
}

// ============================================================================
// AllOfTransition / AnyOfTransition
// ============================================================================

AllOfTransition::AllOfTransition(
    std::vector<std::shared_ptr<TransitionConditionBase>> conditions
)
    : conditions_(std::move(conditions)) {}

void AllOfTransition::reset() {
    for (auto& cond : conditions_) {
        if (cond) {
            cond->reset();
        }
    }
}

void AllOfTransition::on_phase_enter(const TransitionContext& ctx) {
    for (auto& cond : conditions_) {
        if (cond) {
            cond->on_phase_enter(ctx);
        }
    }
}

std::unique_ptr<TransitionConditionBase> AllOfTransition::clone() const {
    std::vector<std::shared_ptr<TransitionConditionBase>> cloned;
    cloned.reserve(conditions_.size());
    for (const auto& cond : conditions_) {
        if (cond) {
            cloned.emplace_back(cond->clone());
        }
    }
    return std::make_unique<AllOfTransition>(std::move(cloned));
}

bool AllOfTransition::evaluate(const TransitionContext& ctx) {
    for (auto& cond : conditions_) {
        if (!cond || !cond->evaluate(ctx)) {
            return false;
        }
    }
    return true;
}

AnyOfTransition::AnyOfTransition(
    std::vector<std::shared_ptr<TransitionConditionBase>> conditions
)
    : conditions_(std::move(conditions)) {}

void AnyOfTransition::reset() {
    for (auto& cond : conditions_) {
        if (cond) {
            cond->reset();
        }
    }
}

void AnyOfTransition::on_phase_enter(const TransitionContext& ctx) {
    for (auto& cond : conditions_) {
        if (cond) {
            cond->on_phase_enter(ctx);
        }
    }
}

std::unique_ptr<TransitionConditionBase> AnyOfTransition::clone() const {
    std::vector<std::shared_ptr<TransitionConditionBase>> cloned;
    cloned.reserve(conditions_.size());
    for (const auto& cond : conditions_) {
        if (cond) {
            cloned.emplace_back(cond->clone());
        }
    }
    return std::make_unique<AnyOfTransition>(std::move(cloned));
}

bool AnyOfTransition::evaluate(const TransitionContext& ctx) {
    for (auto& cond : conditions_) {
        if (cond && cond->evaluate(ctx)) {
            return true;
        }
    }
    return false;
}

}  // namespace argos::mission
