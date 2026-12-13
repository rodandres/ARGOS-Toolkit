#pragma once

#include "argos/gnc/allocator_base.hpp"
#include "argos/gnc/controller_base.hpp"
#include "argos/gnc/guidance_base.hpp"
#include "argos/gnc/navigation_base.hpp"
#include "argos/mission/transition_base.hpp"
#include "argos/params.hpp"

#include <memory>
#include <string>

namespace argos::gnc {

std::shared_ptr<NavigationBase> load_navigation_plugin(
    const std::string& library_path,
    const Params& params
);

std::shared_ptr<GuidanceBase> load_guidance_plugin(
    const std::string& library_path,
    const Params& params
);

std::shared_ptr<ControllerBase> load_controller_plugin(
    const std::string& library_path,
    const Params& params
);

std::shared_ptr<ControlAllocatorBase> load_allocator_plugin(
    const std::string& library_path,
    const Params& params
);

std::shared_ptr<argos::mission::TransitionConditionBase> load_transition_plugin(
    const std::string& library_path,
    const Params& params
);

std::shared_ptr<NavigationBase> clone_navigation(const std::shared_ptr<NavigationBase>& ptr);
std::shared_ptr<GuidanceBase> clone_guidance(const std::shared_ptr<GuidanceBase>& ptr);
std::shared_ptr<ControllerBase> clone_controller(const std::shared_ptr<ControllerBase>& ptr);
std::shared_ptr<ControlAllocatorBase> clone_allocator(const std::shared_ptr<ControlAllocatorBase>& ptr);
std::shared_ptr<argos::mission::TransitionConditionBase> clone_transition(
    const std::shared_ptr<argos::mission::TransitionConditionBase>& ptr
);

}  // namespace argos::gnc
