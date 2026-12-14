#pragma once

#include "argos/mission/transition_base.hpp"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace argos::mission {

enum class ComparisonOp : int {
    LESS = 0,
    LESS_EQUAL = 1,
    GREATER = 2,
    GREATER_EQUAL = 3
};

ComparisonOp parse_comparison_op(const std::string& op);
bool compare_scalar(double lhs, double rhs, ComparisonOp op) noexcept;

class TimeTransition final : public TransitionConditionBase {
public:
    explicit TimeTransition(
        double time_threshold = 0.0,
        ComparisonOp op = ComparisonOp::GREATER_EQUAL
    );

    void configure(const argos::gnc::Params& params) override;
    std::uint32_t required_context_fields() const noexcept override {
        return static_cast<std::uint32_t>(ContextField::NONE);
    }
    std::unique_ptr<TransitionConditionBase> clone() const override;
    bool evaluate(const TransitionContext& ctx) override;

private:
    double time_threshold_ = 0.0;
    ComparisonOp op_ = ComparisonOp::GREATER_EQUAL;
};

class PhaseDurationTransition final : public TransitionConditionBase {
public:
    explicit PhaseDurationTransition(
        double duration = 0.0,
        ComparisonOp op = ComparisonOp::GREATER_EQUAL
    );

    void configure(const argos::gnc::Params& params) override;
    std::uint32_t required_context_fields() const noexcept override {
        return static_cast<std::uint32_t>(ContextField::NONE);
    }
    std::unique_ptr<TransitionConditionBase> clone() const override;
    bool evaluate(const TransitionContext& ctx) override;

private:
    double duration_ = 0.0;
    ComparisonOp op_ = ComparisonOp::GREATER_EQUAL;
};

class RelativeDistanceTransition final : public TransitionConditionBase {
public:
    RelativeDistanceTransition(
        double threshold = 0.0,
        ComparisonOp op = ComparisonOp::LESS_EQUAL,
        std::string target_name = "",
        std::optional<argos::gnc::Vec3> reference_point = std::nullopt,
        bool use_navigation = false
    );

    void configure(const argos::gnc::Params& params) override;
    std::uint32_t required_context_fields() const noexcept override {
        if (use_navigation_) {
            return static_cast<std::uint32_t>(ContextField::SELF_NAVIGATION);
        }
        return reference_point_.has_value()
            ? static_cast<std::uint32_t>(ContextField::SELF_TRUE_STATE)
            : (ContextField::SELF_TRUE_STATE | ContextField::OTHER_SPACECRAFTS);
    }
    std::unique_ptr<TransitionConditionBase> clone() const override;
    bool evaluate(const TransitionContext& ctx) override;

private:
    double threshold_ = 0.0;
    ComparisonOp op_ = ComparisonOp::LESS_EQUAL;
    std::string target_name_;
    std::optional<argos::gnc::Vec3> reference_point_;
    bool use_navigation_ = false;
};

class RelativeVelocityTransition final : public TransitionConditionBase {
public:
    RelativeVelocityTransition(
        double threshold = 0.0,
        ComparisonOp op = ComparisonOp::LESS_EQUAL,
        std::string target_name = "",
        std::optional<argos::gnc::Vec3> reference_velocity = std::nullopt,
        bool use_navigation = false
    );

    void configure(const argos::gnc::Params& params) override;
    std::uint32_t required_context_fields() const noexcept override {
        if (use_navigation_) {
            return static_cast<std::uint32_t>(ContextField::SELF_NAVIGATION);
        }
        return reference_velocity_.has_value()
            ? static_cast<std::uint32_t>(ContextField::SELF_TRUE_STATE)
            : (ContextField::SELF_TRUE_STATE | ContextField::OTHER_SPACECRAFTS);
    }
    std::unique_ptr<TransitionConditionBase> clone() const override;
    bool evaluate(const TransitionContext& ctx) override;

private:
    double threshold_ = 0.0;
    ComparisonOp op_ = ComparisonOp::LESS_EQUAL;
    std::string target_name_;
    std::optional<argos::gnc::Vec3> reference_velocity_;
    bool use_navigation_ = false;
};

class AllOfTransition final : public TransitionConditionBase {
public:
    explicit AllOfTransition(
        std::vector<std::shared_ptr<TransitionConditionBase>> conditions = {}
    );

    void reset() override;
    void on_phase_enter(const TransitionContext& ctx) override;
    std::uint32_t required_context_fields() const noexcept override {
        std::uint32_t mask = 0u;
        for (const auto& c : conditions_) {
            if (c) mask |= c->required_context_fields();
        }
        return mask;
    }
    std::unique_ptr<TransitionConditionBase> clone() const override;
    bool evaluate(const TransitionContext& ctx) override;

private:
    std::vector<std::shared_ptr<TransitionConditionBase>> conditions_;
};

class AnyOfTransition final : public TransitionConditionBase {
public:
    explicit AnyOfTransition(
        std::vector<std::shared_ptr<TransitionConditionBase>> conditions = {}
    );

    void reset() override;
    void on_phase_enter(const TransitionContext& ctx) override;
    std::uint32_t required_context_fields() const noexcept override {
        std::uint32_t mask = 0u;
        for (const auto& c : conditions_) {
            if (c) mask |= c->required_context_fields();
        }
        return mask;
    }
    std::unique_ptr<TransitionConditionBase> clone() const override;
    bool evaluate(const TransitionContext& ctx) override;

private:
    std::vector<std::shared_ptr<TransitionConditionBase>> conditions_;
};

}  // namespace argos::mission
