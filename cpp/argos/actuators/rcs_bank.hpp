#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace argos {

using Vector3 = std::array<double, 3>;

enum class RCSCommandMode : int {
    PWM = 0,
    BANGBANG = 1
};

enum class RCSFaultType : int {
    COMPLETE_LOSS = 0,
    PARTIAL_LOSS = 1,
    STUCK = 2
};

/**
 * Specification and runtime state for a built-in RCS thruster fault mode.
 */
struct RCSFaultSpec {
    RCSFaultType type = RCSFaultType::COMPLETE_LOSS;
    bool active = false;
    double loss_factor = 0.0;
    bool stuck_on = true;
    bool force_stuck = true;
    bool torque_stuck = true;
    bool has_last_valid_force = false;
    bool has_last_valid_torque = false;
    Vector3 last_valid_force{0.0, 0.0, 0.0};
    Vector3 last_valid_torque{0.0, 0.0, 0.0};
};

/**
 * Per-thruster configuration, command state, fault list, and cached outputs.
 */
struct RCSThrusterEntry {
    Vector3 nominal_force{0.0, 0.0, 0.0};
    Vector3 nominal_torque{0.0, 0.0, 0.0};
    RCSCommandMode command_mode = RCSCommandMode::PWM;
    double on_time = 0.0;
    bool command_active = false;
    bool has_command_time = false;
    double command_time = 0.0;
    Vector3 raw_force{0.0, 0.0, 0.0};
    Vector3 raw_torque{0.0, 0.0, 0.0};
    Vector3 output_force{0.0, 0.0, 0.0};
    Vector3 output_torque{0.0, 0.0, 0.0};
    bool use_python_faults = false;
    std::vector<RCSFaultSpec> faults;
};

/**
 * Batch evaluator for spacecraft RCS thrusters and built-in RCS fault modes.
 */
class RCSThrusterBank {
public:
    RCSThrusterBank() = default;

    std::size_t add_thruster(
        const Vector3& nominal_force,
        const Vector3& nominal_torque,
        int command_mode
    );

    std::size_t size() const noexcept;

    void set_command(
        std::size_t index,
        double on_time,
        bool command_active
    );

    void set_command_time(
        std::size_t index,
        std::optional<double> command_time
    );

    std::optional<double> get_command_time(std::size_t index) const;

    void set_use_python_faults(std::size_t index, bool use_python);

    void clear_faults(std::size_t index);

    std::size_t add_complete_loss_fault(std::size_t index, bool active);

    std::size_t add_partial_loss_fault(
        std::size_t index,
        double loss_factor,
        bool active
    );

    std::size_t add_stuck_fault(
        std::size_t index,
        bool stuck_on,
        bool force_stuck,
        bool torque_stuck,
        bool active,
        const std::optional<Vector3>& last_valid_force = std::nullopt,
        const std::optional<Vector3>& last_valid_torque = std::nullopt
    );

    void set_fault_active(
        std::size_t index,
        std::size_t fault_idx,
        bool active
    );

    void update_single(std::size_t index, double local_time);

    std::pair<Vector3, Vector3> update_and_sum(double local_time);

    std::pair<Vector3, Vector3> get_raw_output(std::size_t index) const;

    std::pair<Vector3, Vector3> get_output(std::size_t index) const;

    std::pair<std::optional<Vector3>, std::optional<Vector3>>
    get_fault_stuck_state(std::size_t index, std::size_t fault_idx) const;

private:
    std::vector<RCSThrusterEntry> entries_;

    RCSThrusterEntry& entry_at(std::size_t index);
    const RCSThrusterEntry& entry_at(std::size_t index) const;
    RCSFaultSpec& fault_at(std::size_t index, std::size_t fault_idx);
    const RCSFaultSpec& fault_at(std::size_t index, std::size_t fault_idx) const;

    static void update_entry(RCSThrusterEntry& entry, double local_time);
};

}  // namespace argos
