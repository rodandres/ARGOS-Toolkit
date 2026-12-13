#pragma once

#include "argos/params.hpp"
#include "argos/types.hpp"

#include <memory>
#include <vector>

namespace argos::gnc {

/**
 * Abstract C++ base class for spacecraft navigation algorithms.
 */
class NavigationBase {
public:
    virtual ~NavigationBase() = default;

    /**
     * Configure the estimator from Python-supplied parameters.
     */
    virtual void configure(const Params& /*params*/) {}

    /**
     * Reset internal filter/estimator state.
     */
    virtual void reset() {}

    /**
     * Create an independent deep copy (used by Spacecraft/MissionPhase copy & Monte Carlo).
     */
    virtual std::unique_ptr<NavigationBase> clone() const = 0;

    /**
     * Estimate spacecraft and optional target states from sensor readings.
     */
    virtual NavigationOutput estimate(const std::vector<SensorReading>& sensors) = 0;
};

}  // namespace argos::gnc
