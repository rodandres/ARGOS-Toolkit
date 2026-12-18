#include "builtins.hpp"

#include "argos/math.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace argos::gnc {

// ============================================================================
// IdealNavigation
// ============================================================================

IdealNavigation::IdealNavigation(int sensor_to_be_use)
    : sensor_to_be_use_(sensor_to_be_use) {}

void IdealNavigation::configure(const Params& params) {
    sensor_to_be_use_ = static_cast<int>(params.get_int("sensor_to_be_use", 1));
}

std::unique_ptr<NavigationBase> IdealNavigation::clone() const {
    return std::make_unique<IdealNavigation>(*this);
}

NavigationOutput IdealNavigation::estimate(const std::vector<SensorReading>& sensors) {
    int count = 0;
    for (const auto& sensor : sensors) {
        if (sensor.type == "AbsoluteSensor") {
            ++count;
            if (count == sensor_to_be_use_) {
                NavigationOutput out{};
                out.spacecraft_state = sensor.spacecraft_state;
                out.target_state = sensor.target_state;
                out.frame = "NONE";
                return out;
            }
        }
    }
    throw std::invalid_argument("No AbsoluteSensor found in the provided sensors.");
}

// ============================================================================
// ConstantReferenceGuidance
// ============================================================================

ConstantReferenceGuidance::ConstantReferenceGuidance(
    const Vec3& desired_position,
    const Vec3& desired_velocity,
    const Vec3& desired_acceleration,
    const Quat& desired_quaternion,
    const Vec3& desired_angular_velocity,
    const Vec3& desired_angular_acceleration
)
    : desired_position_(desired_position),
      desired_velocity_(desired_velocity),
      desired_acceleration_(desired_acceleration),
      desired_quaternion_(desired_quaternion),
      desired_angular_velocity_(desired_angular_velocity),
      desired_angular_acceleration_(desired_angular_acceleration) {}

void ConstantReferenceGuidance::configure(const Params& params) {
    desired_position_ = params.get_vec3("desired_position", zero_vec3());
    desired_velocity_ = params.get_vec3("desired_velocity", zero_vec3());
    desired_acceleration_ = params.get_vec3("desired_acceleration", zero_vec3());
    desired_quaternion_ = params.get_quat("desired_quaternion", {1.0, 0.0, 0.0, 0.0});
    desired_angular_velocity_ = params.get_vec3("desired_angular_velocity", zero_vec3());
    desired_angular_acceleration_ = params.get_vec3("desired_angular_acceleration", zero_vec3());
}

std::unique_ptr<GuidanceBase> ConstantReferenceGuidance::clone() const {
    return std::make_unique<ConstantReferenceGuidance>(*this);
}

GuidanceOutput ConstantReferenceGuidance::compute_reference(
    const NavigationOutput& /*navigation_data*/,
    const SimulationContext& /*sim_context*/
) {
    GuidanceOutput out{};
    out.state.position = desired_position_;
    out.state.velocity = desired_velocity_;
    out.state.acceleration = desired_acceleration_;
    out.state.attitude = desired_quaternion_;
    out.state.angular_velocity = desired_angular_velocity_;
    out.state.angular_acceleration = desired_angular_acceleration_;
    out.frame = "NONE";
    return out;
}

// ============================================================================
// PDController
// ============================================================================

PDController::PDController(
    const Vec3& kp_rotational,
    const Vec3& kd_rotational,
    const Vec3& kp_translational,
    const Vec3& kd_translational,
    std::optional<double> minimum_torque,
    std::optional<double> maximum_torque
)
    : kp_rot_(kp_rotational),
      kd_rot_(kd_rotational),
      kp_trans_(kp_translational),
      kd_trans_(kd_translational),
      min_torque_(minimum_torque),
      max_torque_(maximum_torque) {
    if (min_torque_.has_value() && max_torque_.has_value() && *min_torque_ > *max_torque_) {
        throw std::invalid_argument("minimum_torque cannot be greater than maximum_torque.");
    }
}

void PDController::configure(const Params& params) {
    kp_rot_ = params.get_vec3("Kp_rotational", zero_vec3());
    kd_rot_ = params.get_vec3("Kd_rotational", zero_vec3());
    kp_trans_ = params.get_vec3("Kp_translational", zero_vec3());
    kd_trans_ = params.get_vec3("Kd_translational", zero_vec3());
    if (params.has("minimum_torque")) {
        min_torque_ = params.require_double("minimum_torque");
    } else {
        min_torque_.reset();
    }
    if (params.has("maximum_torque")) {
        max_torque_ = params.require_double("maximum_torque");
    } else {
        max_torque_.reset();
    }
    if (min_torque_.has_value() && max_torque_.has_value() && *min_torque_ > *max_torque_) {
        throw std::invalid_argument("minimum_torque cannot be greater than maximum_torque.");
    }
}

std::unique_ptr<ControllerBase> PDController::clone() const {
    return std::make_unique<PDController>(*this);
}

ControlOutput PDController::compute_control(
    const NavigationOutput& navigation_output,
    const GuidanceOutput& guidance_output
) {
    const Quat actual_q = math::quat_normalize(navigation_output.spacecraft_state.attitude);
    const Quat q_err = math::quat_error(guidance_output.state.attitude, actual_q);

    Vec3 q_vec{q_err[0], q_err[1], q_err[2]};
    if (q_err[3] < 0.0) {
        q_vec[0] = -q_vec[0];
        q_vec[1] = -q_vec[1];
        q_vec[2] = -q_vec[2];
    }

    const Vec3& omega = navigation_output.spacecraft_state.angular_velocity;
    Vec3 torque{
        -kp_rot_[0] * q_vec[0] - kd_rot_[0] * omega[0],
        -kp_rot_[1] * q_vec[1] - kd_rot_[1] * omega[1],
        -kp_rot_[2] * q_vec[2] - kd_rot_[2] * omega[2]
    };

    if (min_torque_.has_value() && max_torque_.has_value()) {
        torque = math::clamp_vec3(torque, *min_torque_, *max_torque_);
    }

    const Vec3 pos_err = math::sub(
        guidance_output.state.position,
        navigation_output.spacecraft_state.position
    );
    const Vec3 vel_err = math::sub(
        guidance_output.state.velocity,
        navigation_output.spacecraft_state.velocity
    );

    const Vec3 force{
        kp_trans_[0] * pos_err[0] + kd_trans_[0] * vel_err[0],
        kp_trans_[1] * pos_err[1] + kd_trans_[1] * vel_err[1],
        kp_trans_[2] * pos_err[2] + kd_trans_[2] * vel_err[2]
    };

    return ControlOutput{force, torque, "BODY"};
}

// ============================================================================
// PDAttitudeController
// ============================================================================

PDAttitudeController::PDAttitudeController(
    const Vec3& kp,
    const Vec3& kd,
    std::optional<double> minimum_torque,
    std::optional<double> maximum_torque
)
    : kp_(kp),
      kd_(kd),
      min_torque_(minimum_torque),
      max_torque_(maximum_torque) {
    if (min_torque_.has_value() && max_torque_.has_value() && *min_torque_ > *max_torque_) {
        throw std::invalid_argument("minimum_torque cannot be greater than maximum_torque.");
    }
}

void PDAttitudeController::configure(const Params& params) {
    kp_ = params.get_vec3("Kp", zero_vec3());
    kd_ = params.get_vec3("Kd", zero_vec3());
    if (params.has("minimum_torque")) {
        min_torque_ = params.require_double("minimum_torque");
    } else {
        min_torque_.reset();
    }
    if (params.has("maximum_torque")) {
        max_torque_ = params.require_double("maximum_torque");
    } else {
        max_torque_.reset();
    }
    if (min_torque_.has_value() && max_torque_.has_value() && *min_torque_ > *max_torque_) {
        throw std::invalid_argument("minimum_torque cannot be greater than maximum_torque.");
    }
}

std::unique_ptr<ControllerBase> PDAttitudeController::clone() const {
    return std::make_unique<PDAttitudeController>(*this);
}

ControlOutput PDAttitudeController::compute_control(
    const NavigationOutput& navigation_output,
    const GuidanceOutput& guidance_output
) {
    const Quat actual_q = math::quat_normalize(navigation_output.spacecraft_state.attitude);
    const Quat q_err = math::quat_error(guidance_output.state.attitude, actual_q);

    Vec3 q_vec{q_err[0], q_err[1], q_err[2]};
    if (q_err[3] < 0.0) {
        q_vec[0] = -q_vec[0];
        q_vec[1] = -q_vec[1];
        q_vec[2] = -q_vec[2];
    }

    const Vec3& omega = navigation_output.spacecraft_state.angular_velocity;
    Vec3 torque{
        -kp_[0] * q_vec[0] - kd_[0] * omega[0],
        -kp_[1] * q_vec[1] - kd_[1] * omega[1],
        -kp_[2] * q_vec[2] - kd_[2] * omega[2]
    };

    if (min_torque_.has_value() && max_torque_.has_value()) {
        torque = math::clamp_vec3(torque, *min_torque_, *max_torque_);
    }

    return ControlOutput{zero_vec3(), torque, "BODY"};
}

// ============================================================================
// BasicRCSAllocator
// ============================================================================

std::unique_ptr<ControlAllocatorBase> BasicRCSAllocator::clone() const {
    return std::make_unique<BasicRCSAllocator>(*this);
}

void BasicRCSAllocator::allocate(
    const ControlOutput& control_output,
    std::vector<double>& commands_out
) {
    commands_out.assign(actuators_.size(), 0.0);

    const Vec3& torque = control_output.torque;
    const double torque_mag = math::norm(torque);
    const Vec3 torque_dir = (torque_mag != 0.0)
        ? Vec3{torque[0] / torque_mag, torque[1] / torque_mag, torque[2] / torque_mag}
        : zero_vec3();

    for (std::size_t i = 0; i < actuators_.size(); ++i) {
        const double dp = math::dot(actuators_[i].direction, torque_dir);
        if (dp > 0.0) {
            commands_out[i] = dp * torque_mag;
        } else {
            commands_out[i] = 0.0;
        }
    }
}

// ============================================================================
// MultiRCSAllocator
// ============================================================================

std::unique_ptr<ControlAllocatorBase> MultiRCSAllocator::clone() const {
    return std::make_unique<MultiRCSAllocator>(*this);
}

void MultiRCSAllocator::set_actuators(const std::vector<ActuatorInfo>& actuators) {
    actuators_ = actuators;

    for (auto& axis_pair : trans_buckets_) {
        axis_pair[0].clear();
        axis_pair[1].clear();
    }
    for (auto& axis_pair : rot_buckets_) {
        axis_pair[0].clear();
        axis_pair[1].clear();
    }

    static const std::string kTransPrefix = "translational_thruster";
    static const std::string kRotPrefix = "rotational_thruster";

    for (std::size_t idx = 0; idx < actuators_.size(); ++idx) {
        const auto& act = actuators_[idx];
        const bool is_trans = act.name.rfind(kTransPrefix, 0) == 0;
        const bool is_rot = !is_trans && (act.name.rfind(kRotPrefix, 0) == 0);
        if (!is_trans && !is_rot) {
            continue;
        }

        const double capacity = is_trans ? act.nominal_thrust : act.override_torque_value;
        auto& buckets = is_trans ? trans_buckets_ : rot_buckets_;

        for (std::size_t axis = 0; axis < 3; ++axis) {
            const double d = act.direction[axis];
            if (d > 0.0) {
                buckets[axis][1].push_back({capacity, idx});
            } else if (d < 0.0) {
                buckets[axis][0].push_back({capacity, idx});
            }
        }
    }

    auto cmp = [](const Candidate& a, const Candidate& b) {
        return a.capacity < b.capacity;
    };
    for (std::size_t axis = 0; axis < 3; ++axis) {
        for (std::size_t s = 0; s < 2; ++s) {
            std::stable_sort(trans_buckets_[axis][s].begin(), trans_buckets_[axis][s].end(), cmp);
            std::stable_sort(rot_buckets_[axis][s].begin(), rot_buckets_[axis][s].end(), cmp);
        }
    }
}

void MultiRCSAllocator::allocate_vector(
    const Vec3& command,
    const std::array<std::array<std::vector<Candidate>, 2>, 3>& buckets,
    std::vector<double>& commands_out
) {
    constexpr double kCloseAtol = 1e-8;  // Matches np.isclose(requested, 0.0)

    for (std::size_t axis = 0; axis < 3; ++axis) {
        const double requested = command[axis];
        if (std::abs(requested) <= kCloseAtol) {
            continue;
        }

        const std::size_t sign_idx = (requested > 0.0) ? 1 : 0;
        const double magnitude = std::abs(requested);
        const auto& candidates = buckets[axis][sign_idx];
        if (candidates.empty()) {
            continue;
        }

        std::size_t selected_idx = candidates.back().index;
        for (const auto& cand : candidates) {
            if (cand.capacity >= magnitude) {
                selected_idx = cand.index;
                break;
            }
        }

        commands_out[selected_idx] = magnitude;
    }
}

void MultiRCSAllocator::allocate(
    const ControlOutput& control_output,
    std::vector<double>& commands_out
) {
    commands_out.assign(actuators_.size(), 0.0);
    allocate_vector(control_output.force, trans_buckets_, commands_out);
    allocate_vector(control_output.torque, rot_buckets_, commands_out);
}

}  // namespace argos::gnc
