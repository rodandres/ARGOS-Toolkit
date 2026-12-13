#pragma once

#include "../actuators/rcs_bank.hpp"
#include "argos/gnc/allocator_base.hpp"
#include "argos/gnc/controller_base.hpp"
#include "argos/gnc/guidance_base.hpp"
#include "argos/gnc/navigation_base.hpp"
#include "argos/types.hpp"

#include <memory>
#include <vector>

namespace argos::gnc {

struct PipelineStepTiming {
    double nav_seconds = 0.0;
    double guid_seconds = 0.0;
    double ctrl_seconds = 0.0;
    bool ran_nav = false;
    bool ran_guid = false;
    bool ran_ctrl = false;
};

/**
 * Coordinates C++ GNC stages (Navigation -> Guidance -> Controller -> Allocator -> RCSThrusterBank)
 * without crossing back into Python between consecutive C++ stages.
 */
class GncPipeline {
public:
    GncPipeline() = default;

    void set_navigation(std::shared_ptr<NavigationBase> nav);
    void set_guidance(std::shared_ptr<GuidanceBase> guid);
    void set_controller(std::shared_ptr<ControllerBase> ctrl);
    void set_allocator(std::shared_ptr<ControlAllocatorBase> alloc);
    void set_actuators(const std::vector<ActuatorInfo>& actuators);

    bool has_navigation() const noexcept { return navigation_ != nullptr; }
    bool has_guidance() const noexcept { return guidance_ != nullptr; }
    bool has_controller() const noexcept { return controller_ != nullptr; }
    bool has_allocator() const noexcept { return allocator_ != nullptr; }

    void set_navigation_output(const NavigationOutput& nav_out) { nav_output_ = nav_out; }
    void set_guidance_output(const GuidanceOutput& guid_out) { guid_output_ = guid_out; }
    void set_control_output(const ControlOutput& ctrl_out) { ctrl_output_ = ctrl_out; }

    const NavigationOutput& navigation_output() const noexcept { return nav_output_; }
    const GuidanceOutput& guidance_output() const noexcept { return guid_output_; }
    const ControlOutput& control_output() const noexcept { return ctrl_output_; }
    const std::vector<double>& actuator_commands() const noexcept { return commands_; }

    /**
     * Run Navigation in C++.
     */
    double run_navigation(const std::vector<SensorReading>& sensors, bool profile);

    /**
     * Run Guidance in C++ using current nav_output_.
     */
    double run_guidance(const SimulationContext& sim_context, bool profile);

    /**
     * Run Controller + Allocator in C++ using current nav_output_ and guid_output_,
     * and directly push RCS commands into bank (if non-null).
     * Returns elapsed seconds when profile=true.
     */
    double run_control_and_allocate(
        argos::RCSThrusterBank* rcs_bank,
        bool profile
    );

    /**
     * Run only Allocator in C++ using current ctrl_output_, and push RCS commands into bank.
     */
    void run_allocate_only(argos::RCSThrusterBank* rcs_bank);

    /**
     * Run any subset of due C++ stages in a single C++ call.
     */
    PipelineStepTiming step(
        bool run_nav,
        const std::vector<SensorReading>* sensors,
        bool run_guid,
        const SimulationContext* sim_context,
        bool run_ctrl,
        argos::RCSThrusterBank* rcs_bank,
        bool profile
    );

    /**
     * Apply allocated scalar commands directly to an RCSThrusterBank
     * using exact RCSThruster PWM / bang-bang semantics.
     */
    static void apply_commands_to_rcs_bank(
        const std::vector<ActuatorInfo>& actuators,
        const std::vector<double>& commands,
        argos::RCSThrusterBank& bank
    );

private:
    std::shared_ptr<NavigationBase> navigation_;
    std::shared_ptr<GuidanceBase> guidance_;
    std::shared_ptr<ControllerBase> controller_;
    std::shared_ptr<ControlAllocatorBase> allocator_;

    std::vector<ActuatorInfo> actuators_;
    std::vector<double> commands_;

    NavigationOutput nav_output_{};
    GuidanceOutput guid_output_{};
    ControlOutput ctrl_output_{};
};

}  // namespace argos::gnc
