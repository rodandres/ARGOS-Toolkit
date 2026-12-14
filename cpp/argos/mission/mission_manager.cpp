#include "mission_manager.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace argos::mission {

CppMissionManager::CppMissionManager(std::string initial_phase_name)
    : current_phase_(std::move(initial_phase_name)),
      phase_entry_time_(0.0) {
    transitions_.emplace(current_phase_, std::vector<TransitionEdge>{});
}

void CppMissionManager::add_phase(const std::string& phase_name) {
    transitions_.emplace(phase_name, std::vector<TransitionEdge>{});
}

void CppMissionManager::add_cpp_transition(
    const std::string& from_phase,
    const std::string& target_phase,
    const std::string& transition_name,
    std::shared_ptr<TransitionConditionBase> condition
) {
    if (!condition) {
        throw std::invalid_argument("C++ transition condition must not be null.");
    }
    auto& edges = transitions_[from_phase];
    const std::uint32_t req = condition->required_context_fields();
    phase_required_fields_[from_phase] |= req;
    edges.push_back(TransitionEdge{
        transition_name,
        target_phase,
        std::move(condition),
        false,
    });
}

void CppMissionManager::add_python_transition(
    const std::string& from_phase,
    const std::string& target_phase,
    const std::string& transition_name
) {
    auto& edges = transitions_[from_phase];
    edges.push_back(TransitionEdge{
        transition_name,
        target_phase,
        nullptr,
        true,
    });
}

void CppMissionManager::set_current_phase(
    const std::string& phase_name,
    double entry_time
) {
    current_phase_ = phase_name;
    phase_entry_time_ = entry_time;
}

bool CppMissionManager::has_outgoing_transitions() const {
    const auto it = transitions_.find(current_phase_);
    return it != transitions_.end() && !it->second.empty();
}

bool CppMissionManager::can_fast_path_current_phase() const {
    const auto it = transitions_.find(current_phase_);
    if (it == transitions_.end() || it->second.empty()) {
        return false;
    }
    for (const auto& edge : it->second) {
        if (edge.is_python || !edge.condition) {
            return false;
        }
    }
    return true;
}

std::uint32_t CppMissionManager::current_phase_required_fields() const noexcept {
    const auto it = phase_required_fields_.find(current_phase_);
    if (it == phase_required_fields_.end()) {
        return static_cast<std::uint32_t>(ContextField::ALL);
    }
    return it->second;
}

void CppMissionManager::fire_on_phase_enter(
    const std::string& phase_name,
    const TransitionContext& base_ctx
) {
    const auto it = transitions_.find(phase_name);
    if (it == transitions_.end()) {
        return;
    }
    TransitionContext enter_ctx = base_ctx;
    enter_ctx.current_phase_name = phase_name;
    enter_ctx.phase_entry_time = phase_entry_time_;
    enter_ctx.time_in_phase = 0.0;

    for (auto& edge : it->second) {
        if (!edge.is_python && edge.condition) {
            edge.condition->on_phase_enter(enter_ctx);
        }
    }
}

std::optional<TransitionFireResult> CppMissionManager::evaluate_cpp_transitions(
    const TransitionContext& ctx
) {
    const auto it = transitions_.find(current_phase_);
    if (it == transitions_.end() || it->second.empty()) {
        return std::nullopt;
    }

    const TransitionContext* eval_ptr = &ctx;
    TransitionContext local_ctx;
    if (ctx.current_phase_name != current_phase_ || ctx.phase_entry_time != phase_entry_time_) {
        local_ctx = ctx;
        local_ctx.current_phase_name = current_phase_;
        local_ctx.phase_entry_time = phase_entry_time_;
        local_ctx.time_in_phase = local_ctx.t - phase_entry_time_;
        eval_ptr = &local_ctx;
    }

    for (auto& edge : it->second) {
        if (!edge.is_python && edge.condition && edge.condition->evaluate(*eval_ptr)) {
            TransitionFireResult res{
                current_phase_,
                edge.target_phase,
                edge.name,
            };
            current_phase_ = edge.target_phase;
            phase_entry_time_ = eval_ptr->t;
            fire_on_phase_enter(current_phase_, *eval_ptr);
            return res;
        }
    }

    return std::nullopt;
}

void CppMissionManager::notify_phase_changed(
    const std::string& new_phase,
    const TransitionContext& ctx
) {
    current_phase_ = new_phase;
    phase_entry_time_ = ctx.t;
    fire_on_phase_enter(current_phase_, ctx);
}

void CppMissionManager::reset_transitions() {
    for (auto& [phase, edges] : transitions_) {
        for (auto& edge : edges) {
            if (!edge.is_python && edge.condition) {
                edge.condition->reset();
            }
        }
    }
}

std::size_t CppMissionManager::add_impulsive_maneuver(double time) {
    const std::size_t idx = maneuvers_.size();
    maneuvers_.push_back(ManeuverEntry{time, false});
    return idx;
}

void CppMissionManager::mark_maneuver_executed(std::size_t index, bool executed) {
    if (index >= maneuvers_.size()) {
        throw std::out_of_range("Maneuver index out of range.");
    }
    maneuvers_[index].executed = executed;
}

std::vector<std::size_t> CppMissionManager::get_due_impulsive_maneuvers(
    double current_time,
    double atol
) const {
    std::vector<std::size_t> due;
    for (std::size_t i = 0; i < maneuvers_.size(); ++i) {
        const auto& m = maneuvers_[i];
        if (m.executed) {
            continue;
        }
        if (std::abs(current_time - m.time) <= atol) {
            due.push_back(i);
        } else if (current_time > m.time + atol) {
            std::ostringstream oss;
            oss << "Maneuver scheduled at t=" << m.time
                << " was missed. Current simulation time is t=" << current_time
                << ". Ensure maneuver times align with simulation time steps.";
            throw std::runtime_error(oss.str());
        } else {
            // Maneuvers are sorted chronologically.
            break;
        }
    }
    return due;
}

}  // namespace argos::mission
