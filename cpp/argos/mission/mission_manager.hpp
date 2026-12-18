#pragma once

#include "argos/mission/transition_base.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace argos::mission {

struct TransitionFireResult {
    std::string from_phase;
    std::string to_phase;
    std::string transition_name;
};

/**
 * C++ finite-state-machine engine for ARGOS MissionManager.
 * Supports pure-C++ transitions, mixed Python/C++ transition ordering,
 * phase-entry lifecycle hooks, and chronological impulsive maneuver scheduling.
 */
class CppMissionManager {
public:
    explicit CppMissionManager(std::string initial_phase_name);

    void add_phase(const std::string& phase_name);

    void add_cpp_transition(
        const std::string& from_phase,
        const std::string& target_phase,
        const std::string& transition_name,
        std::shared_ptr<TransitionConditionBase> condition
    );

    void add_python_transition(
        const std::string& from_phase,
        const std::string& target_phase,
        const std::string& transition_name
    );

    const std::string& current_phase() const noexcept { return current_phase_; }
    double phase_entry_time() const noexcept { return phase_entry_time_; }

    void set_current_phase(const std::string& phase_name, double entry_time = 0.0);

    bool has_outgoing_transitions() const;
    bool can_fast_path_current_phase() const;
    std::uint32_t current_phase_required_fields() const noexcept;

    TransitionContext& scratch_context() noexcept { return scratch_ctx_; }
    std::shared_ptr<void>& binding_cache() noexcept { return binding_cache_; }

    /**
     * Evaluate all outgoing C++ transitions of current_phase in registration order.
     * Precondition: can_fast_path_current_phase() == true.
     * Updates current_phase_, phase_entry_time_, and invokes on_phase_enter()
     * on the target phase's C++ transitions when a transition fires.
     */
    std::optional<TransitionFireResult> evaluate_cpp_transitions(
        const TransitionContext& ctx
    );

    /**
     * Notify C++ FSM that a transition occurred (e.g. from a Python condition in mixed mode).
     */
    void notify_phase_changed(
        const std::string& new_phase,
        const TransitionContext& ctx
    );

    /**
     * Reset all registered C++ transition conditions.
     */
    void reset_transitions();

    // ------------------------------------------------------------------------
    // Impulsive Maneuver Scheduling
    // ------------------------------------------------------------------------
    std::size_t add_impulsive_maneuver(double time);
    void mark_maneuver_executed(std::size_t index, bool executed = true);
    std::vector<std::size_t> get_due_impulsive_maneuvers(
        double current_time,
        double atol = 1e-3
    ) const;

private:
    struct TransitionEdge {
        std::string name;
        std::string target_phase;
        std::shared_ptr<TransitionConditionBase> condition;
        bool is_python = false;
    };

    struct ManeuverEntry {
        double time = 0.0;
        bool executed = false;
    };

    std::string current_phase_;
    double phase_entry_time_ = 0.0;
    std::unordered_map<std::string, std::vector<TransitionEdge>> transitions_;
    std::unordered_map<std::string, std::uint32_t> phase_required_fields_;
    std::vector<ManeuverEntry> maneuvers_;
    TransitionContext scratch_ctx_{};
    std::shared_ptr<void> binding_cache_;

    void fire_on_phase_enter(
        const std::string& phase_name,
        const TransitionContext& base_ctx
    );
};

}  // namespace argos::mission
