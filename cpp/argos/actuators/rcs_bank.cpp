#include "rcs_bank.hpp"

#include <stdexcept>
#include <string>

namespace argos {

namespace {

constexpr Vector3 kZeroVector{0.0, 0.0, 0.0};

bool is_nonzero(const Vector3& vec) noexcept
{
    return vec[0] != 0.0 || vec[1] != 0.0 || vec[2] != 0.0;
}

void apply_stuck_fault(
    RCSFaultSpec& fault,
    Vector3& force,
    Vector3& torque
) noexcept
{
    if (fault.stuck_on) {
        if (
            fault.force_stuck
            && !fault.has_last_valid_force
            && is_nonzero(force)
        ) {
            fault.last_valid_force = force;
            fault.has_last_valid_force = true;
        }

        if (
            fault.torque_stuck
            && !fault.has_last_valid_torque
            && is_nonzero(torque)
        ) {
            fault.last_valid_torque = torque;
            fault.has_last_valid_torque = true;
        }
    } else {
        if (fault.force_stuck && !fault.has_last_valid_force) {
            fault.last_valid_force = kZeroVector;
            fault.has_last_valid_force = true;
        }

        if (fault.torque_stuck && !fault.has_last_valid_torque) {
            fault.last_valid_torque = kZeroVector;
            fault.has_last_valid_torque = true;
        }
    }

    if (fault.force_stuck && fault.has_last_valid_force) {
        force = fault.last_valid_force;
    }

    if (fault.torque_stuck && fault.has_last_valid_torque) {
        torque = fault.last_valid_torque;
    }
}

}  // namespace

RCSThrusterEntry& RCSThrusterBank::entry_at(std::size_t index)
{
    if (index >= entries_.size()) {
        throw std::out_of_range(
            "Thruster index out of range: " + std::to_string(index)
        );
    }
    return entries_[index];
}

const RCSThrusterEntry& RCSThrusterBank::entry_at(std::size_t index) const
{
    if (index >= entries_.size()) {
        throw std::out_of_range(
            "Thruster index out of range: " + std::to_string(index)
        );
    }
    return entries_[index];
}

RCSFaultSpec& RCSThrusterBank::fault_at(
    std::size_t index,
    std::size_t fault_idx
)
{
    RCSThrusterEntry& entry = entry_at(index);
    if (fault_idx >= entry.faults.size()) {
        throw std::out_of_range(
            "Fault index out of range: " + std::to_string(fault_idx)
        );
    }
    return entry.faults[fault_idx];
}

const RCSFaultSpec& RCSThrusterBank::fault_at(
    std::size_t index,
    std::size_t fault_idx
) const
{
    const RCSThrusterEntry& entry = entry_at(index);
    if (fault_idx >= entry.faults.size()) {
        throw std::out_of_range(
            "Fault index out of range: " + std::to_string(fault_idx)
        );
    }
    return entry.faults[fault_idx];
}

std::size_t RCSThrusterBank::add_thruster(
    const Vector3& nominal_force,
    const Vector3& nominal_torque,
    int command_mode
)
{
    if (
        command_mode != static_cast<int>(RCSCommandMode::PWM)
        && command_mode != static_cast<int>(RCSCommandMode::BANGBANG)
    ) {
        throw std::invalid_argument(
            "Invalid RCS command_mode: " + std::to_string(command_mode)
        );
    }

    RCSThrusterEntry entry;
    entry.nominal_force = nominal_force;
    entry.nominal_torque = nominal_torque;
    entry.command_mode = static_cast<RCSCommandMode>(command_mode);

    entries_.push_back(std::move(entry));
    return entries_.size() - 1;
}

std::size_t RCSThrusterBank::size() const noexcept
{
    return entries_.size();
}

void RCSThrusterBank::set_command(
    std::size_t index,
    double on_time,
    bool command_active
)
{
    RCSThrusterEntry& entry = entry_at(index);
    entry.on_time = on_time;
    entry.command_active = command_active;
    entry.has_command_time = false;
    entry.command_time = 0.0;
}

void RCSThrusterBank::set_command_time(
    std::size_t index,
    std::optional<double> command_time
)
{
    RCSThrusterEntry& entry = entry_at(index);
    if (command_time.has_value()) {
        entry.has_command_time = true;
        entry.command_time = *command_time;
    } else {
        entry.has_command_time = false;
        entry.command_time = 0.0;
    }
}

std::optional<double> RCSThrusterBank::get_command_time(
    std::size_t index
) const
{
    const RCSThrusterEntry& entry = entry_at(index);
    if (!entry.has_command_time) {
        return std::nullopt;
    }
    return entry.command_time;
}

void RCSThrusterBank::set_use_python_faults(
    std::size_t index,
    bool use_python
)
{
    entry_at(index).use_python_faults = use_python;
}

void RCSThrusterBank::clear_faults(std::size_t index)
{
    entry_at(index).faults.clear();
}

std::size_t RCSThrusterBank::add_complete_loss_fault(
    std::size_t index,
    bool active
)
{
    RCSThrusterEntry& entry = entry_at(index);
    RCSFaultSpec spec;
    spec.type = RCSFaultType::COMPLETE_LOSS;
    spec.active = active;
    entry.faults.push_back(spec);
    return entry.faults.size() - 1;
}

std::size_t RCSThrusterBank::add_partial_loss_fault(
    std::size_t index,
    double loss_factor,
    bool active
)
{
    RCSThrusterEntry& entry = entry_at(index);
    RCSFaultSpec spec;
    spec.type = RCSFaultType::PARTIAL_LOSS;
    spec.loss_factor = loss_factor;
    spec.active = active;
    entry.faults.push_back(spec);
    return entry.faults.size() - 1;
}

std::size_t RCSThrusterBank::add_stuck_fault(
    std::size_t index,
    bool stuck_on,
    bool force_stuck,
    bool torque_stuck,
    bool active,
    const std::optional<Vector3>& last_valid_force,
    const std::optional<Vector3>& last_valid_torque
)
{
    RCSThrusterEntry& entry = entry_at(index);
    RCSFaultSpec spec;
    spec.type = RCSFaultType::STUCK;
    spec.active = active;
    spec.stuck_on = stuck_on;
    spec.force_stuck = force_stuck;
    spec.torque_stuck = torque_stuck;

    if (last_valid_force.has_value()) {
        spec.has_last_valid_force = true;
        spec.last_valid_force = *last_valid_force;
    }

    if (last_valid_torque.has_value()) {
        spec.has_last_valid_torque = true;
        spec.last_valid_torque = *last_valid_torque;
    }

    entry.faults.push_back(spec);
    return entry.faults.size() - 1;
}

void RCSThrusterBank::set_fault_active(
    std::size_t index,
    std::size_t fault_idx,
    bool active
)
{
    RCSFaultSpec& fault = fault_at(index, fault_idx);
    if (active == fault.active) {
        return;
    }

    fault.active = active;
    if (fault.type == RCSFaultType::STUCK) {
        fault.has_last_valid_force = false;
        fault.has_last_valid_torque = false;
        fault.last_valid_force = kZeroVector;
        fault.last_valid_torque = kZeroVector;
    }
}

void RCSThrusterBank::update_entry(
    RCSThrusterEntry& entry,
    double local_time
)
{
    Vector3 raw_f = kZeroVector;
    Vector3 raw_tau = kZeroVector;

    if (entry.command_active) {
        if (!entry.has_command_time) {
            entry.command_time = local_time;
            entry.has_command_time = true;
        }

        if (entry.command_mode == RCSCommandMode::PWM) {
            const double window_time = local_time - entry.command_time;
            if (window_time < entry.on_time) {
                raw_f = entry.nominal_force;
                raw_tau = entry.nominal_torque;
            }
        } else {
            raw_f = entry.nominal_force;
            raw_tau = entry.nominal_torque;
        }
    }

    entry.raw_force = raw_f;
    entry.raw_torque = raw_tau;

    if (entry.use_python_faults) {
        entry.output_force = raw_f;
        entry.output_torque = raw_tau;
        return;
    }

    Vector3 f = raw_f;
    Vector3 tau = raw_tau;

    for (RCSFaultSpec& fault : entry.faults) {
        if (!fault.active) {
            continue;
        }

        switch (fault.type) {
            case RCSFaultType::COMPLETE_LOSS:
                f = kZeroVector;
                tau = kZeroVector;
                break;

            case RCSFaultType::PARTIAL_LOSS: {
                const double scale = 1.0 - fault.loss_factor;
                f[0] *= scale;
                f[1] *= scale;
                f[2] *= scale;
                tau[0] *= scale;
                tau[1] *= scale;
                tau[2] *= scale;
                break;
            }

            case RCSFaultType::STUCK:
                apply_stuck_fault(fault, f, tau);
                break;
        }
    }

    entry.output_force = f;
    entry.output_torque = tau;
}

void RCSThrusterBank::update_single(std::size_t index, double local_time)
{
    update_entry(entry_at(index), local_time);
}

std::pair<Vector3, Vector3> RCSThrusterBank::update_and_sum(double local_time)
{
    Vector3 total_force = kZeroVector;
    Vector3 total_torque = kZeroVector;

    for (RCSThrusterEntry& entry : entries_) {
        update_entry(entry, local_time);
        if (!entry.use_python_faults) {
            total_force[0] += entry.output_force[0];
            total_force[1] += entry.output_force[1];
            total_force[2] += entry.output_force[2];
            total_torque[0] += entry.output_torque[0];
            total_torque[1] += entry.output_torque[1];
            total_torque[2] += entry.output_torque[2];
        }
    }

    return {total_force, total_torque};
}

std::pair<Vector3, Vector3> RCSThrusterBank::get_raw_output(
    std::size_t index
) const
{
    const RCSThrusterEntry& entry = entry_at(index);
    return {entry.raw_force, entry.raw_torque};
}

std::pair<Vector3, Vector3> RCSThrusterBank::get_output(
    std::size_t index
) const
{
    const RCSThrusterEntry& entry = entry_at(index);
    return {entry.output_force, entry.output_torque};
}

std::pair<std::optional<Vector3>, std::optional<Vector3>>
RCSThrusterBank::get_fault_stuck_state(
    std::size_t index,
    std::size_t fault_idx
) const
{
    const RCSFaultSpec& fault = fault_at(index, fault_idx);
    std::optional<Vector3> force_state;
    std::optional<Vector3> torque_state;

    if (fault.has_last_valid_force) {
        force_state = fault.last_valid_force;
    }
    if (fault.has_last_valid_torque) {
        torque_state = fault.last_valid_torque;
    }

    return {force_state, torque_state};
}

}  // namespace argos
