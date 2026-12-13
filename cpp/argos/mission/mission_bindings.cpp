#include "mission_bindings.hpp"

#include "builtins.hpp"
#include "mission_manager.hpp"
#include "../gnc/plugin_loader.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace argos::mission {

namespace {

using argos::gnc::ControlOutput;
using argos::gnc::GuidanceOutput;
using argos::gnc::Mat3;
using argos::gnc::NavigationOutput;
using argos::gnc::Params;
using argos::gnc::Quat;
using argos::gnc::SpacecraftSnapshot;
using argos::gnc::StateVariables;
using argos::gnc::Vec3;

Vec3 py_to_vec3(py::handle obj, const char* name) {
    py::array_t<double, py::array::c_style | py::array::forcecast> arr =
        py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(obj);
    if (!arr || arr.ndim() != 1 || arr.shape(0) != 3) {
        throw std::invalid_argument(
            std::string(name) + " must be a 1D array with 3 elements."
        );
    }
    const double* p = arr.data();
    return {p[0], p[1], p[2]};
}

Quat py_to_quat(py::handle obj, const char* name) {
    py::array_t<double, py::array::c_style | py::array::forcecast> arr =
        py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(obj);
    if (!arr || arr.ndim() != 1 || arr.shape(0) != 4) {
        throw std::invalid_argument(
            std::string(name) + " must be a 1D array with 4 elements."
        );
    }
    const double* p = arr.data();
    return {p[0], p[1], p[2], p[3]};
}

Mat3 py_to_mat3(py::handle obj, const char* name) {
    py::array_t<double, py::array::c_style | py::array::forcecast> arr =
        py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(obj);
    if (!arr || arr.ndim() != 2 || arr.shape(0) != 3 || arr.shape(1) != 3) {
        throw std::invalid_argument(
            std::string(name) + " must be a 2D array with shape (3, 3)."
        );
    }
    const double* p = arr.data();
    return {{{p[0], p[1], p[2]}, {p[3], p[4], p[5]}, {p[6], p[7], p[8]}}};
}

std::string frame_name_from_py(py::handle frame_obj) {
    if (!frame_obj || frame_obj.is_none()) {
        return "NONE";
    }
    if (py::isinstance<py::str>(frame_obj)) {
        return frame_obj.cast<std::string>();
    }
    if (py::hasattr(frame_obj, "name")) {
        return frame_obj.attr("name").cast<std::string>();
    }
    return "NONE";
}

StateVariables py_state_to_cpp(py::handle obj) {
    StateVariables s{};
    if (!obj || obj.is_none()) {
        return s;
    }
    if (py::hasattr(obj, "position") && !obj.attr("position").is_none()) {
        s.position = py_to_vec3(obj.attr("position"), "position");
    }
    if (py::hasattr(obj, "velocity") && !obj.attr("velocity").is_none()) {
        s.velocity = py_to_vec3(obj.attr("velocity"), "velocity");
    }
    if (py::hasattr(obj, "acceleration") && !obj.attr("acceleration").is_none()) {
        s.acceleration = py_to_vec3(obj.attr("acceleration"), "acceleration");
    }
    if (py::hasattr(obj, "attitude") && !obj.attr("attitude").is_none()) {
        s.attitude = py_to_quat(obj.attr("attitude"), "attitude");
    }
    if (py::hasattr(obj, "angular_velocity") && !obj.attr("angular_velocity").is_none()) {
        s.angular_velocity = py_to_vec3(obj.attr("angular_velocity"), "angular_velocity");
    }
    if (py::hasattr(obj, "angular_acceleration") && !obj.attr("angular_acceleration").is_none()) {
        s.angular_acceleration = py_to_vec3(obj.attr("angular_acceleration"), "angular_acceleration");
    }
    if (py::hasattr(obj, "translational_frame")) {
        s.translational_frame = frame_name_from_py(obj.attr("translational_frame"));
    }
    if (py::hasattr(obj, "rotational_frame")) {
        s.rotational_frame = frame_name_from_py(obj.attr("rotational_frame"));
    }
    return s;
}

NavigationOutput py_nav_to_cpp(py::handle obj) {
    NavigationOutput out{};
    if (!obj || obj.is_none()) {
        return out;
    }
    if (py::hasattr(obj, "spacecraft_state")) {
        out.spacecraft_state = py_state_to_cpp(obj.attr("spacecraft_state"));
    }
    if (py::hasattr(obj, "target_state")) {
        out.target_state = py_state_to_cpp(obj.attr("target_state"));
    }
    if (py::hasattr(obj, "frame")) {
        out.frame = frame_name_from_py(obj.attr("frame"));
    }
    return out;
}

GuidanceOutput py_guid_to_cpp(py::handle obj) {
    GuidanceOutput out{};
    if (!obj || obj.is_none()) {
        return out;
    }
    if (py::hasattr(obj, "state")) {
        out.state = py_state_to_cpp(obj.attr("state"));
    }
    if (py::hasattr(obj, "frame")) {
        out.frame = frame_name_from_py(obj.attr("frame"));
    }
    return out;
}

ControlOutput py_ctrl_to_cpp(py::handle obj) {
    ControlOutput out{};
    if (!obj || obj.is_none()) {
        return out;
    }
    if (py::hasattr(obj, "force") && !obj.attr("force").is_none()) {
        out.force = py_to_vec3(obj.attr("force"), "force");
    }
    if (py::hasattr(obj, "torque") && !obj.attr("torque").is_none()) {
        out.torque = py_to_vec3(obj.attr("torque"), "torque");
    }
    if (py::hasattr(obj, "frame")) {
        out.frame = frame_name_from_py(obj.attr("frame"));
    }
    return out;
}

SpacecraftSnapshot py_spacecraft_to_snapshot(py::handle sc) {
    SpacecraftSnapshot snap{};
    if (!sc || sc.is_none()) {
        return snap;
    }
    if (py::hasattr(sc, "name") && !sc.attr("name").is_none()) {
        snap.name = sc.attr("name").cast<std::string>();
    }
    if (py::hasattr(sc, "mass") && !sc.attr("mass").is_none()) {
        snap.mass = sc.attr("mass").cast<double>();
    }
    if (py::hasattr(sc, "inertia_tensor") && !sc.attr("inertia_tensor").is_none()) {
        snap.inertia_tensor = py_to_mat3(sc.attr("inertia_tensor"), "inertia_tensor");
    }
    if (py::hasattr(sc, "inertia_tensor_inv") && !sc.attr("inertia_tensor_inv").is_none()) {
        snap.inertia_tensor_inv = py_to_mat3(sc.attr("inertia_tensor_inv"), "inertia_tensor_inv");
    }
    if (py::hasattr(sc, "spacecraft_data") && !sc.attr("spacecraft_data").is_none()) {
        py::object sd = sc.attr("spacecraft_data");
        if (py::hasattr(sd, "t") && !sd.attr("t").is_none()) {
            snap.t = sd.attr("t").cast<double>();
        }
        if (py::hasattr(sd, "tick") && !sd.attr("tick").is_none()) {
            snap.tick = sd.attr("tick").cast<std::uint64_t>();
        }
        if (py::hasattr(sd, "true_state")) {
            snap.true_state = py_state_to_cpp(sd.attr("true_state"));
        }
        if (py::hasattr(sd, "target_name") && !sd.attr("target_name").is_none()) {
            snap.target_name = sd.attr("target_name").cast<std::string>();
        }
    }
    return snap;
}

SpacecraftTelemetry py_spacecraft_to_telemetry(py::handle sc) {
    SpacecraftTelemetry tel{};
    if (!sc || sc.is_none()) {
        return tel;
    }
    tel.snapshot = py_spacecraft_to_snapshot(sc);
    if (py::hasattr(sc, "spacecraft_data") && !sc.attr("spacecraft_data").is_none()) {
        py::object sd = sc.attr("spacecraft_data");
        if (py::hasattr(sd, "navigation_data")) {
            tel.navigation_data = py_nav_to_cpp(sd.attr("navigation_data"));
        }
        if (py::hasattr(sd, "guidance_data")) {
            tel.guidance_data = py_guid_to_cpp(sd.attr("guidance_data"));
        }
        if (py::hasattr(sd, "control_data")) {
            tel.control_data = py_ctrl_to_cpp(sd.attr("control_data"));
        }
        if (py::hasattr(sd, "exerted_data") && !sd.attr("exerted_data").is_none()) {
            py::object ex = sd.attr("exerted_data");
            if (py::hasattr(ex, "force") && !ex.attr("force").is_none()) {
                tel.exerted_force = py_to_vec3(ex.attr("force"), "exerted_force");
            }
            if (py::hasattr(ex, "torque") && !ex.attr("torque").is_none()) {
                tel.exerted_torque = py_to_vec3(ex.attr("torque"), "exerted_torque");
            }
        }
    }
    return tel;
}

TransitionContext py_transition_context_to_cpp(
    py::handle sim_data,
    py::handle self_sc,
    const std::string& current_phase_name,
    double phase_entry_time
) {
    TransitionContext ctx{};
    ctx.current_phase_name = current_phase_name;
    ctx.phase_entry_time = phase_entry_time;

    if (sim_data && !sim_data.is_none()) {
        if (py::hasattr(sim_data, "t") && !sim_data.attr("t").is_none()) {
            ctx.t = sim_data.attr("t").cast<double>();
        }
        if (py::hasattr(sim_data, "dt_master") && !sim_data.attr("dt_master").is_none()) {
            ctx.dt_master = sim_data.attr("dt_master").cast<double>();
        }
        if (py::hasattr(sim_data, "tick") && !sim_data.attr("tick").is_none()) {
            ctx.tick = sim_data.attr("tick").cast<std::uint64_t>();
        }
        if (py::hasattr(sim_data, "max_sim_time") && !sim_data.attr("max_sim_time").is_none()) {
            ctx.max_sim_time = sim_data.attr("max_sim_time").cast<double>();
        }
        if (py::hasattr(sim_data, "spacecrafts") && !sim_data.attr("spacecrafts").is_none()) {
            py::sequence scs = py::reinterpret_borrow<py::sequence>(sim_data.attr("spacecrafts"));
            ctx.spacecrafts.reserve(scs.size());
            for (py::handle sc : scs) {
                ctx.spacecrafts.push_back(py_spacecraft_to_snapshot(sc));
            }
        }
    }

    if (self_sc && !self_sc.is_none()) {
        ctx.self = py_spacecraft_to_telemetry(self_sc);
        ctx.t = ctx.self.snapshot.t;
        ctx.tick = ctx.self.snapshot.tick;
    } else if (
        sim_data && !sim_data.is_none()
        && py::hasattr(sim_data, "spacecrafts")
        && !sim_data.attr("spacecrafts").is_none()
    ) {
        py::sequence scs = py::reinterpret_borrow<py::sequence>(sim_data.attr("spacecrafts"));
        if (scs.size() == 1) {
            ctx.self = py_spacecraft_to_telemetry(scs[0]);
            ctx.t = ctx.self.snapshot.t;
            ctx.tick = ctx.self.snapshot.tick;
        }
    }

    ctx.time_in_phase = ctx.t - ctx.phase_entry_time;
    return ctx;
}

Params py_dict_to_params(const py::dict& d) {
    Params params;
    for (const auto& item : d) {
        const std::string key = item.first.cast<std::string>();
        py::handle val = item.second;
        if (val.is_none()) {
            continue;
        }
        if (py::isinstance<py::bool_>(val)) {
            params.set(key, val.cast<bool>());
        } else if (py::isinstance<py::int_>(val)) {
            params.set(key, val.cast<std::int64_t>());
        } else if (py::isinstance<py::float_>(val)) {
            params.set(key, val.cast<double>());
        } else if (py::isinstance<py::str>(val)) {
            params.set(key, val.cast<std::string>());
        } else {
            py::array_t<double, py::array::c_style | py::array::forcecast> arr =
                py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(val);
            if (!arr) {
                throw std::invalid_argument(
                    "Unsupported parameter type for key '" + key + "'."
                );
            }
            if (arr.ndim() == 2 && arr.shape(0) == 3 && arr.shape(1) == 3) {
                params.set(key, py_to_mat3(arr, key.c_str()));
            } else if (arr.ndim() == 1 && arr.shape(0) == 3) {
                params.set(key, py_to_vec3(arr, key.c_str()));
            } else if (arr.ndim() == 1 && arr.shape(0) == 4) {
                params.set(key, py_to_quat(arr, key.c_str()));
            } else if (arr.ndim() == 1) {
                const double* p = arr.data();
                params.set(key, std::vector<double>(p, p + arr.shape(0)));
            } else {
                throw std::invalid_argument(
                    "Unsupported array shape for parameter '" + key + "'."
                );
            }
        }
    }
    return params;
}

}  // namespace

void bind_mission(py::module_& m) {
    // ------------------------------------------------------------------------
    // Abstract C++ TransitionConditionBase
    // ------------------------------------------------------------------------
    py::class_<TransitionConditionBase, std::shared_ptr<TransitionConditionBase>>(
        m, "CppTransitionConditionBase"
    )
        .def("reset", &TransitionConditionBase::reset)
        .def("clone", [](const std::shared_ptr<TransitionConditionBase>& self) {
            return argos::gnc::clone_transition(self);
        })
        .def(
            "evaluate_from_python",
            [](
                TransitionConditionBase& self,
                py::handle sim_data,
                py::handle self_sc,
                const std::string& current_phase_name,
                double phase_entry_time
            ) {
                return self.evaluate(
                    py_transition_context_to_cpp(
                        sim_data, self_sc, current_phase_name, phase_entry_time
                    )
                );
            },
            py::arg("simulation_data"),
            py::arg("self_spacecraft") = py::none(),
            py::arg("current_phase_name") = "",
            py::arg("phase_entry_time") = 0.0
        )
        .def(
            "on_phase_enter_from_python",
            [](
                TransitionConditionBase& self,
                py::handle sim_data,
                py::handle self_sc,
                const std::string& current_phase_name,
                double phase_entry_time
            ) {
                self.on_phase_enter(
                    py_transition_context_to_cpp(
                        sim_data, self_sc, current_phase_name, phase_entry_time
                    )
                );
            },
            py::arg("simulation_data"),
            py::arg("self_spacecraft") = py::none(),
            py::arg("current_phase_name") = "",
            py::arg("phase_entry_time") = 0.0
        );

    // ------------------------------------------------------------------------
    // Built-in C++ Transition Conditions
    // ------------------------------------------------------------------------
    py::class_<TimeTransition, TransitionConditionBase, std::shared_ptr<TimeTransition>>(
        m, "CppTimeTransition"
    )
        .def(
            py::init([](double time_threshold, const std::string& comparison) {
                return std::make_shared<TimeTransition>(
                    time_threshold, parse_comparison_op(comparison)
                );
            }),
            py::arg("time_threshold"),
            py::arg("comparison") = ">="
        );

    py::class_<PhaseDurationTransition, TransitionConditionBase, std::shared_ptr<PhaseDurationTransition>>(
        m, "CppPhaseDurationTransition"
    )
        .def(
            py::init([](double duration, const std::string& comparison) {
                return std::make_shared<PhaseDurationTransition>(
                    duration, parse_comparison_op(comparison)
                );
            }),
            py::arg("duration"),
            py::arg("comparison") = ">="
        );

    py::class_<RelativeDistanceTransition, TransitionConditionBase, std::shared_ptr<RelativeDistanceTransition>>(
        m, "CppRelativeDistanceTransition"
    )
        .def(
            py::init([](
                double threshold,
                const std::string& comparison,
                const std::string& target_name,
                py::handle reference_point,
                bool use_navigation
            ) {
                std::optional<Vec3> ref;
                if (reference_point && !reference_point.is_none()) {
                    ref = py_to_vec3(reference_point, "reference_point");
                }
                return std::make_shared<RelativeDistanceTransition>(
                    threshold,
                    parse_comparison_op(comparison),
                    target_name,
                    ref,
                    use_navigation
                );
            }),
            py::arg("threshold"),
            py::arg("comparison") = "<=",
            py::arg("target_name") = "",
            py::arg("reference_point") = py::none(),
            py::arg("use_navigation") = false
        );

    py::class_<RelativeVelocityTransition, TransitionConditionBase, std::shared_ptr<RelativeVelocityTransition>>(
        m, "CppRelativeVelocityTransition"
    )
        .def(
            py::init([](
                double threshold,
                const std::string& comparison,
                const std::string& target_name,
                py::handle reference_velocity,
                bool use_navigation
            ) {
                std::optional<Vec3> ref;
                if (reference_velocity && !reference_velocity.is_none()) {
                    ref = py_to_vec3(reference_velocity, "reference_velocity");
                }
                return std::make_shared<RelativeVelocityTransition>(
                    threshold,
                    parse_comparison_op(comparison),
                    target_name,
                    ref,
                    use_navigation
                );
            }),
            py::arg("threshold"),
            py::arg("comparison") = "<=",
            py::arg("target_name") = "",
            py::arg("reference_velocity") = py::none(),
            py::arg("use_navigation") = false
        );

    py::class_<AllOfTransition, TransitionConditionBase, std::shared_ptr<AllOfTransition>>(
        m, "CppAllOfTransition"
    )
        .def(
            py::init<std::vector<std::shared_ptr<TransitionConditionBase>>>(),
            py::arg("conditions")
        );

    py::class_<AnyOfTransition, TransitionConditionBase, std::shared_ptr<AnyOfTransition>>(
        m, "CppAnyOfTransition"
    )
        .def(
            py::init<std::vector<std::shared_ptr<TransitionConditionBase>>>(),
            py::arg("conditions")
        );

    // ------------------------------------------------------------------------
    // Dynamic Transition Plugin Loader
    // ------------------------------------------------------------------------
    m.def(
        "load_transition_plugin",
        [](const std::string& path, const py::dict& params) {
            return argos::gnc::load_transition_plugin(path, py_dict_to_params(params));
        },
        py::arg("library_path"),
        py::arg("params") = py::dict()
    );

    // ------------------------------------------------------------------------
    // CppMissionManager
    // ------------------------------------------------------------------------
    py::class_<TransitionFireResult>(m, "CppTransitionFireResult")
        .def_readonly("from_phase", &TransitionFireResult::from_phase)
        .def_readonly("to_phase", &TransitionFireResult::to_phase)
        .def_readonly("transition_name", &TransitionFireResult::transition_name);

    py::class_<CppMissionManager>(m, "CppMissionManager")
        .def(py::init<std::string>(), py::arg("initial_phase_name"))
        .def("add_phase", &CppMissionManager::add_phase, py::arg("phase_name"))
        .def(
            "add_cpp_transition",
            &CppMissionManager::add_cpp_transition,
            py::arg("from_phase"),
            py::arg("target_phase"),
            py::arg("transition_name"),
            py::arg("condition")
        )
        .def(
            "add_python_transition",
            &CppMissionManager::add_python_transition,
            py::arg("from_phase"),
            py::arg("target_phase"),
            py::arg("transition_name")
        )
        .def_property_readonly("current_phase", &CppMissionManager::current_phase)
        .def_property_readonly("phase_entry_time", &CppMissionManager::phase_entry_time)
        .def(
            "set_current_phase",
            &CppMissionManager::set_current_phase,
            py::arg("phase_name"),
            py::arg("entry_time") = 0.0
        )
        .def("has_outgoing_transitions", &CppMissionManager::has_outgoing_transitions)
        .def("can_fast_path_current_phase", &CppMissionManager::can_fast_path_current_phase)
        .def("reset_transitions", &CppMissionManager::reset_transitions)
        .def(
            "evaluate_cpp_from_python",
            [](CppMissionManager& self, py::handle sim_data, py::handle self_sc) {
                return self.evaluate_cpp_transitions(
                    py_transition_context_to_cpp(
                        sim_data, self_sc, self.current_phase(), self.phase_entry_time()
                    )
                );
            },
            py::arg("simulation_data"),
            py::arg("self_spacecraft") = py::none()
        )
        .def(
            "notify_phase_changed_from_python",
            [](
                CppMissionManager& self,
                const std::string& new_phase,
                py::handle sim_data,
                py::handle self_sc
            ) {
                self.notify_phase_changed(
                    new_phase,
                    py_transition_context_to_cpp(
                        sim_data, self_sc, new_phase, self.phase_entry_time()
                    )
                );
            },
            py::arg("new_phase"),
            py::arg("simulation_data"),
            py::arg("self_spacecraft") = py::none()
        )
        .def("add_impulsive_maneuver", &CppMissionManager::add_impulsive_maneuver, py::arg("time"))
        .def(
            "mark_maneuver_executed",
            &CppMissionManager::mark_maneuver_executed,
            py::arg("index"),
            py::arg("executed") = true
        )
        .def(
            "get_due_impulsive_maneuvers",
            &CppMissionManager::get_due_impulsive_maneuvers,
            py::arg("current_time"),
            py::arg("atol") = 1e-3
        );
}

}  // namespace argos::mission
