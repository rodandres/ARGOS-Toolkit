#pragma once

#include <pybind11/pybind11.h>

namespace argos::mission {

void bind_mission(pybind11::module_& m);

}  // namespace argos::mission
