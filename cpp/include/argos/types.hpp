#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace argos::gnc {

using Vec3 = std::array<double, 3>;
using Quat = std::array<double, 4>;  // Scalar-last: [qx, qy, qz, qw]
using Mat3 = std::array<std::array<double, 3>, 3>;

inline constexpr Vec3 zero_vec3() noexcept {
    return {0.0, 0.0, 0.0};
}

inline constexpr Quat identity_quat() noexcept {
    return {0.0, 0.0, 0.0, 1.0};
}

inline constexpr Mat3 identity_mat3() noexcept {
    return {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
}

/**
 * Translational and rotational spacecraft state variables (SI units).
 * Quaternions follow scalar-last [qx, qy, qz, qw] convention.
 */
struct StateVariables {
    Vec3 position = zero_vec3();
    Vec3 velocity = zero_vec3();
    Vec3 acceleration = zero_vec3();
    Quat attitude = identity_quat();
    Vec3 angular_velocity = zero_vec3();
    Vec3 angular_acceleration = zero_vec3();

    std::string translational_frame = "NONE";
    std::string rotational_frame = "NONE";
};

/**
 * Output of a navigation estimator.
 */
struct NavigationOutput {
    StateVariables spacecraft_state{};
    StateVariables target_state{};
    std::string frame = "NONE";
};

/**
 * Output of a guidance law.
 */
struct GuidanceOutput {
    StateVariables state{};
    std::string frame = "NONE";
};

/**
 * Output of a controller (force [N], torque [N*m]).
 */
struct ControlOutput {
    Vec3 force = zero_vec3();
    Vec3 torque = zero_vec3();
    std::string frame = "BODY";
};

/**
 * Pure-C++ snapshot of a sensor measurement passed to NavigationBase.
 */
struct SensorReading {
    std::string name;
    std::string type;
    double timestamp = 0.0;
    double sample_rate_sec = 0.0;
    Vec3 position = zero_vec3();
    Quat rotation_quat = identity_quat();

    // Generic numeric measurement vector (e.g., 3-vector for IMU/position, 4-vector for attitude).
    std::vector<double> measurement;

    // Populated for composite AbsoluteSensor measurements.
    bool is_absolute_state = false;
    StateVariables spacecraft_state{};
    StateVariables target_state{};
};

/**
 * Snapshot of a spacecraft's physical parameters and true state.
 */
struct SpacecraftSnapshot {
    std::string name;
    double t = 0.0;
    std::uint64_t tick = 0;
    double mass = 0.0;
    Mat3 inertia_tensor = identity_mat3();
    Mat3 inertia_tensor_inv = identity_mat3();
    StateVariables true_state{};
    std::string target_name;
};

/**
 * Pure-C++ simulation context passed to GuidanceBase.
 */
struct SimulationContext {
    double t = 0.0;
    double dt = 0.1;
    double dt_master = 0.1;
    std::uint64_t tick = 0;
    double max_sim_time = 0.0;
    SpacecraftSnapshot self{};
    std::vector<SpacecraftSnapshot> spacecrafts;
};

/**
 * Descriptor of an actuator available to ControlAllocatorBase.
 */
struct ActuatorInfo {
    std::string name;
    std::string type;
    Vec3 direction = {1.0, 0.0, 0.0};
    Vec3 position = zero_vec3();
    double nominal_thrust = 0.0;
    bool override_torque = false;
    double override_torque_value = 0.0;
    int command_mode = 0;  // 0 = PWM, 1 = bangbang
    double modulation_window = 0.5;
    double minimum_on_time = 0.01;
    double activation_threshold = 0.0;
    int rcs_bank_index = -1;  // >= 0 when backed by argos::RCSThrusterBank
};

}  // namespace argos::gnc
