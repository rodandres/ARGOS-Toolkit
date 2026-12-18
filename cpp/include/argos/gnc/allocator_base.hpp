#pragma once

#include "argos/params.hpp"
#include "argos/types.hpp"

#include <memory>
#include <vector>

namespace argos::gnc {

/**
 * Abstract C++ base class for spacecraft control allocators.
 */
class ControlAllocatorBase {
public:
    virtual ~ControlAllocatorBase() = default;

    /**
     * Configure the allocator from Python-supplied parameters.
     */
    virtual void configure(const Params& /*params*/) {}

    /**
     * Reset internal allocator state.
     */
    virtual void reset() {}

    /**
     * Create an independent deep copy.
     */
    virtual std::unique_ptr<ControlAllocatorBase> clone() const = 0;

    /**
     * Receive the list of actuators attached to the spacecraft.
     * Subclasses may override to pre-index or cache actuator metadata.
     */
    virtual void set_actuators(const std::vector<ActuatorInfo>& actuators) {
        actuators_ = actuators;
    }

    /**
     * Allocate a high-level control command among the configured actuators.
     *
     * commands_out is pre-sized to actuators_.size() and zero-initialized before
     * each call; the allocator writes the scalar command for actuator i into
     * commands_out[i].
     */
    virtual void allocate(
        const ControlOutput& control_output,
        std::vector<double>& commands_out
    ) = 0;

protected:
    std::vector<ActuatorInfo> actuators_;
};

}  // namespace argos::gnc
