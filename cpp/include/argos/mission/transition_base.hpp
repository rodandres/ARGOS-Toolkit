#pragma once

#include "argos/params.hpp"
#include "argos/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace argos::mission {

/**
 * Bitmask flags declaring which TransitionContext fields a condition reads.
 * Conditions that override required_context_fields() allow CppMissionManager
 * to skip marshaling unused Python telemetry on every simulation tick.
 */
enum class ContextField : std::uint32_t {
    NONE              = 0u,
    SELF_TRUE_STATE   = 1u << 0,
    SELF_NAVIGATION   = 1u << 1,
    SELF_GUIDANCE     = 1u << 2,
    SELF_CONTROL      = 1u << 3,
    SELF_EXERTED      = 1u << 4,
    OTHER_SPACECRAFTS = 1u << 5,
    MASS_INERTIA      = 1u << 6,
    ALL               = 0xFFFFFFFFu,
};

constexpr std::uint32_t operator|(ContextField a, ContextField b) noexcept {
    return static_cast<std::uint32_t>(a) | static_cast<std::uint32_t>(b);
}
constexpr std::uint32_t operator|(std::uint32_t a, ContextField b) noexcept {
    return a | static_cast<std::uint32_t>(b);
}
constexpr bool has_context_field(std::uint32_t mask, ContextField f) noexcept {
    return (mask & static_cast<std::uint32_t>(f)) != 0u;
}

/**
 * Pure-C++ telemetry snapshot of the owning spacecraft for mission transitions.
 */
struct SpacecraftTelemetry {
    argos::gnc::SpacecraftSnapshot snapshot{};
    argos::gnc::NavigationOutput navigation_data{};
    argos::gnc::GuidanceOutput guidance_data{};
    argos::gnc::ControlOutput control_data{};
    argos::gnc::Vec3 exerted_force = argos::gnc::zero_vec3();
    argos::gnc::Vec3 exerted_torque = argos::gnc::zero_vec3();
};

/**
 * Pure-C++ runtime context passed to TransitionConditionBase::evaluate().
 */
struct TransitionContext {
    double t = 0.0;
    double dt_master = 0.1;
    std::uint64_t tick = 0;
    double max_sim_time = 0.0;

    std::string current_phase_name;
    double phase_entry_time = 0.0;
    double time_in_phase = 0.0;

    SpacecraftTelemetry self{};
    std::vector<argos::gnc::SpacecraftSnapshot> spacecrafts;
};

/**
 * Abstract C++ base class for mission phase transition conditions.
 */
class TransitionConditionBase {
public:
    virtual ~TransitionConditionBase() = default;

    /**
     * Configure the transition condition from Python-supplied parameters.
     */
    virtual void configure(const argos::gnc::Params& /*params*/) {}

    /**
     * Reset internal stateful condition/monitor data.
     */
    virtual void reset() {}

    /**
     * Lifecycle hook invoked when the spacecraft enters a phase that has this
     * transition as an outgoing edge.
     */
    virtual void on_phase_enter(const TransitionContext& /*ctx*/) {}

    /**
     * Create an independent deep copy.
     */
    virtual std::unique_ptr<TransitionConditionBase> clone() const = 0;

    /**
     * Evaluate whether the transition should trigger at the current tick.
     */
    virtual bool evaluate(const TransitionContext& ctx) = 0;

    /**
     * Declare which TransitionContext fields this condition reads.
     * Defaults to ContextField::ALL for full backward compatibility.
     */
    virtual std::uint32_t required_context_fields() const noexcept {
        return static_cast<std::uint32_t>(ContextField::ALL);
    }
};

}  // namespace argos::mission
