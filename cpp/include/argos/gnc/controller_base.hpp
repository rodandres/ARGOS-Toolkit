#pragma once

#include "argos/params.hpp"
#include "argos/types.hpp"

#include <memory>

namespace argos::gnc {

/**
 * Abstract C++ base class for spacecraft controllers.
 */
class ControllerBase {
public:
    virtual ~ControllerBase() = default;

    /**
     * Configure the controller from Python-supplied parameters.
     */
    virtual void configure(const Params& /*params*/) {}

    /**
     * Reset internal controller state (e.g. integrators, filters).
     */
    virtual void reset() {}

    /**
     * Create an independent deep copy.
     */
    virtual std::unique_ptr<ControllerBase> clone() const = 0;

    /**
     * Compute commanded force [N] and torque [N*m] from navigation and guidance outputs.
     */
    virtual ControlOutput compute_control(
        const NavigationOutput& navigation_output,
        const GuidanceOutput& guidance_output
    ) = 0;
};

}  // namespace argos::gnc
