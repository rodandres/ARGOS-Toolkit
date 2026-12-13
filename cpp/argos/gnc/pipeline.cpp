#include "pipeline.hpp"

#include <chrono>
#include <stdexcept>

namespace argos::gnc {

namespace {

using SteadyClock = std::chrono::steady_clock;

double elapsed_seconds(SteadyClock::time_point start) noexcept {
    return std::chrono::duration<double>(SteadyClock::now() - start).count();
}

}  // namespace

void GncPipeline::set_navigation(std::shared_ptr<NavigationBase> nav) {
    navigation_ = std::move(nav);
}

void GncPipeline::set_guidance(std::shared_ptr<GuidanceBase> guid) {
    guidance_ = std::move(guid);
}

void GncPipeline::set_controller(std::shared_ptr<ControllerBase> ctrl) {
    controller_ = std::move(ctrl);
}

void GncPipeline::set_allocator(std::shared_ptr<ControlAllocatorBase> alloc) {
    allocator_ = std::move(alloc);
    if (allocator_ && !actuators_.empty()) {
        allocator_->set_actuators(actuators_);
    }
}

void GncPipeline::set_actuators(const std::vector<ActuatorInfo>& actuators) {
    actuators_ = actuators;
    commands_.assign(actuators_.size(), 0.0);
    if (allocator_) {
        allocator_->set_actuators(actuators_);
    }
}

void GncPipeline::apply_commands_to_rcs_bank(
    const std::vector<ActuatorInfo>& actuators,
    const std::vector<double>& commands,
    argos::RCSThrusterBank& bank
) {
    const std::size_t n = actuators.size();
    for (std::size_t i = 0; i < n; ++i) {
        const auto& info = actuators[i];
        if (info.rcs_bank_index < 0) {
            continue;
        }
        double cmd = (i < commands.size()) ? commands[i] : 0.0;
        if (cmd < 0.0) {
            cmd = 0.0;
        }

        double on_time = 0.0;
        bool command_active = false;

        if (info.command_mode == 0) {
            // PWM mode — exact match to RCSThruster._compute_pwm_command
            const double denom = info.override_torque
                ? info.override_torque_value
                : info.nominal_thrust;
            double duty_cycle = cmd / denom;
            if (duty_cycle < 0.0) {
                duty_cycle = 0.0;
            } else if (duty_cycle > 1.0) {
                duty_cycle = 1.0;
            }
            on_time = duty_cycle * info.modulation_window;
            command_active = true;
            if (on_time < info.minimum_on_time) {
                on_time = 0.0;
                command_active = false;
            }
        } else {
            // Bang-bang mode — exact match to RCSThruster._compute_bangbang_command
            command_active = (cmd >= info.activation_threshold);
        }

        bank.set_command(
            static_cast<std::size_t>(info.rcs_bank_index),
            on_time,
            command_active
        );
    }
}

double GncPipeline::run_navigation(
    const std::vector<SensorReading>& sensors,
    bool profile
) {
    if (!navigation_) {
        throw std::runtime_error("GncPipeline has no C++ navigation algorithm configured.");
    }
    const auto t0 = profile ? SteadyClock::now() : SteadyClock::time_point{};
    nav_output_ = navigation_->estimate(sensors);
    return profile ? elapsed_seconds(t0) : 0.0;
}

double GncPipeline::run_guidance(
    const SimulationContext& sim_context,
    bool profile
) {
    if (!guidance_) {
        throw std::runtime_error("GncPipeline has no C++ guidance algorithm configured.");
    }
    const auto t0 = profile ? SteadyClock::now() : SteadyClock::time_point{};
    guid_output_ = guidance_->compute_reference(nav_output_, sim_context);
    return profile ? elapsed_seconds(t0) : 0.0;
}

double GncPipeline::run_control_and_allocate(
    argos::RCSThrusterBank* rcs_bank,
    bool profile
) {
    if (!controller_) {
        throw std::runtime_error("GncPipeline has no C++ controller configured.");
    }
    const auto t0 = profile ? SteadyClock::now() : SteadyClock::time_point{};
    ctrl_output_ = controller_->compute_control(nav_output_, guid_output_);
    if (allocator_) {
        commands_.assign(actuators_.size(), 0.0);
        allocator_->allocate(ctrl_output_, commands_);
        if (rcs_bank != nullptr) {
            apply_commands_to_rcs_bank(actuators_, commands_, *rcs_bank);
        }
    }
    return profile ? elapsed_seconds(t0) : 0.0;
}

void GncPipeline::run_allocate_only(argos::RCSThrusterBank* rcs_bank) {
    if (!allocator_) {
        throw std::runtime_error("GncPipeline has no C++ control allocator configured.");
    }
    commands_.assign(actuators_.size(), 0.0);
    allocator_->allocate(ctrl_output_, commands_);
    if (rcs_bank != nullptr) {
        apply_commands_to_rcs_bank(actuators_, commands_, *rcs_bank);
    }
}

PipelineStepTiming GncPipeline::step(
    bool run_nav,
    const std::vector<SensorReading>* sensors,
    bool run_guid,
    const SimulationContext* sim_context,
    bool run_ctrl,
    argos::RCSThrusterBank* rcs_bank,
    bool profile
) {
    PipelineStepTiming timing{};

    if (run_nav && navigation_) {
        if (sensors == nullptr) {
            throw std::invalid_argument("sensors must be provided when run_nav is true.");
        }
        timing.nav_seconds = run_navigation(*sensors, profile);
        timing.ran_nav = true;
    }

    if (run_guid && guidance_) {
        if (sim_context == nullptr) {
            throw std::invalid_argument("sim_context must be provided when run_guid is true.");
        }
        timing.guid_seconds = run_guidance(*sim_context, profile);
        timing.ran_guid = true;
    }

    if (run_ctrl && controller_) {
        timing.ctrl_seconds = run_control_and_allocate(rcs_bank, profile);
        timing.ran_ctrl = true;
    }

    return timing;
}

}  // namespace argos::gnc
