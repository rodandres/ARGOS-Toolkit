#pragma once

#include "argos/gnc/allocator_base.hpp"
#include "argos/gnc/controller_base.hpp"
#include "argos/gnc/guidance_base.hpp"
#include "argos/gnc/navigation_base.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace argos::gnc {

class IdealNavigation final : public NavigationBase {
public:
    explicit IdealNavigation(int sensor_to_be_use = 1);

    void configure(const Params& params) override;
    std::unique_ptr<NavigationBase> clone() const override;
    NavigationOutput estimate(const std::vector<SensorReading>& sensors) override;

    int sensor_to_be_use() const noexcept { return sensor_to_be_use_; }

private:
    int sensor_to_be_use_ = 1;
};

class ConstantReferenceGuidance final : public GuidanceBase {
public:
    ConstantReferenceGuidance(
        const Vec3& desired_position = zero_vec3(),
        const Vec3& desired_velocity = zero_vec3(),
        const Vec3& desired_acceleration = zero_vec3(),
        const Quat& desired_quaternion = {1.0, 0.0, 0.0, 0.0},
        const Vec3& desired_angular_velocity = zero_vec3(),
        const Vec3& desired_angular_acceleration = zero_vec3()
    );

    void configure(const Params& params) override;
    std::unique_ptr<GuidanceBase> clone() const override;
    GuidanceOutput compute_reference(
        const NavigationOutput& navigation_data,
        const SimulationContext& sim_context
    ) override;

private:
    Vec3 desired_position_ = zero_vec3();
    Vec3 desired_velocity_ = zero_vec3();
    Vec3 desired_acceleration_ = zero_vec3();
    Quat desired_quaternion_ = {1.0, 0.0, 0.0, 0.0};
    Vec3 desired_angular_velocity_ = zero_vec3();
    Vec3 desired_angular_acceleration_ = zero_vec3();
};

class PDController final : public ControllerBase {
public:
    PDController(
        const Vec3& kp_rotational = zero_vec3(),
        const Vec3& kd_rotational = zero_vec3(),
        const Vec3& kp_translational = zero_vec3(),
        const Vec3& kd_translational = zero_vec3(),
        std::optional<double> minimum_torque = std::nullopt,
        std::optional<double> maximum_torque = std::nullopt
    );

    void configure(const Params& params) override;
    std::unique_ptr<ControllerBase> clone() const override;
    ControlOutput compute_control(
        const NavigationOutput& navigation_output,
        const GuidanceOutput& guidance_output
    ) override;

private:
    Vec3 kp_rot_ = zero_vec3();
    Vec3 kd_rot_ = zero_vec3();
    Vec3 kp_trans_ = zero_vec3();
    Vec3 kd_trans_ = zero_vec3();
    std::optional<double> min_torque_;
    std::optional<double> max_torque_;
};

class PDAttitudeController final : public ControllerBase {
public:
    PDAttitudeController(
        const Vec3& kp = zero_vec3(),
        const Vec3& kd = zero_vec3(),
        std::optional<double> minimum_torque = std::nullopt,
        std::optional<double> maximum_torque = std::nullopt
    );

    void configure(const Params& params) override;
    std::unique_ptr<ControllerBase> clone() const override;
    ControlOutput compute_control(
        const NavigationOutput& navigation_output,
        const GuidanceOutput& guidance_output
    ) override;

private:
    Vec3 kp_ = zero_vec3();
    Vec3 kd_ = zero_vec3();
    std::optional<double> min_torque_;
    std::optional<double> max_torque_;
};

class BasicRCSAllocator final : public ControlAllocatorBase {
public:
    BasicRCSAllocator() = default;

    std::unique_ptr<ControlAllocatorBase> clone() const override;
    void allocate(
        const ControlOutput& control_output,
        std::vector<double>& commands_out
    ) override;
};

class MultiRCSAllocator final : public ControlAllocatorBase {
public:
    MultiRCSAllocator() = default;

    std::unique_ptr<ControlAllocatorBase> clone() const override;
    void set_actuators(const std::vector<ActuatorInfo>& actuators) override;
    void allocate(
        const ControlOutput& control_output,
        std::vector<double>& commands_out
    ) override;

private:
    struct Candidate {
        double capacity;
        std::size_t index;
    };

    // [axis 0..2][sign 0=neg, 1=pos]
    std::array<std::array<std::vector<Candidate>, 2>, 3> trans_buckets_{};
    std::array<std::array<std::vector<Candidate>, 2>, 3> rot_buckets_{};

    static void allocate_vector(
        const Vec3& command,
        const std::array<std::array<std::vector<Candidate>, 2>, 3>& buckets,
        std::vector<double>& commands_out
    );
};

}  // namespace argos::gnc
