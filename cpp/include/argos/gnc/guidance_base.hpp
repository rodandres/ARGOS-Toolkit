#pragma once

#include "argos/params.hpp"
#include "argos/types.hpp"

#include <memory>

namespace argos::gnc {

/**
 * Abstract C++ base class for spacecraft guidance laws.
 */
class GuidanceBase {
public:
    virtual ~GuidanceBase() = default;

    /**
     * Configure the guidance law from Python-supplied parameters.
     */
    virtual void configure(const Params& /*params*/) {}

    /**
     * Reset internal guidance state (e.g. trajectory phase or timers).
     */
    virtual void reset() {}

    /**
     * Create an independent deep copy.
     */
    virtual std::unique_ptr<GuidanceBase> clone() const = 0;

    /**
     * Compute the desired spacecraft reference state.
     */
    virtual GuidanceOutput compute_reference(
        const NavigationOutput& navigation_data,
        const SimulationContext& sim_context
    ) = 0;
};

}  // namespace argos::gnc
