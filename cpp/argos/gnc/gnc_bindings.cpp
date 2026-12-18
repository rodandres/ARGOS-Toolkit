#include "gnc_bindings.hpp"

#include "builtins.hpp"
#include "pipeline.hpp"
#include "plugin_loader.hpp"

#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace argos::gnc {

namespace {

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

py::array_t<double> vec3_to_py(const Vec3& v) {
    py::array_t<double> arr(3);
    double* p = arr.mutable_data();
    p[0] = v[0];
    p[1] = v[1];
    p[2] = v[2];
    return arr;
}

py::array_t<double> quat_to_py(const Quat& q) {
    py::array_t<double> arr(4);
    double* p = arr.mutable_data();
    p[0] = q[0];
    p[1] = q[1];
    p[2] = q[2];
    p[3] = q[3];
    return arr;
}

py::array_t<double> mat3_to_py(const Mat3& m) {
    py::array_t<double> arr({3, 3});
    double* p = arr.mutable_data();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            p[i * 3 + j] = m[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)];
        }
    }
    return arr;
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

std::vector<SensorReading> py_sensors_to_cpp(py::handle sensors_obj) {
    std::vector<SensorReading> out;
    if (!sensors_obj || sensors_obj.is_none()) {
        return out;
    }
    py::sequence seq = py::reinterpret_borrow<py::sequence>(sensors_obj);
    out.reserve(seq.size());

    for (py::handle s : seq) {
        SensorReading r{};
        if (py::hasattr(s, "name") && !s.attr("name").is_none()) {
            r.name = s.attr("name").cast<std::string>();
        }
        if (py::hasattr(s, "type") && !s.attr("type").is_none()) {
            r.type = s.attr("type").cast<std::string>();
        }
        if (py::hasattr(s, "last_measurement_time") && !s.attr("last_measurement_time").is_none()) {
            r.timestamp = s.attr("last_measurement_time").cast<double>();
        }
        if (py::hasattr(s, "sample_rate_sec") && !s.attr("sample_rate_sec").is_none()) {
            r.sample_rate_sec = s.attr("sample_rate_sec").cast<double>();
        }
        if (py::hasattr(s, "position") && !s.attr("position").is_none()) {
            r.position = py_to_vec3(s.attr("position"), "sensor.position");
        }
        if (py::hasattr(s, "rotation_quat") && !s.attr("rotation_quat").is_none()) {
            r.rotation_quat = py_to_quat(s.attr("rotation_quat"), "sensor.rotation_quat");
        }

        py::object meas = py::none();
        if (py::hasattr(s, "get_measurement")) {
            meas = s.attr("get_measurement")();
        } else if (py::hasattr(s, "measurement")) {
            meas = s.attr("measurement");
        }

        if (r.type == "AbsoluteSensor") {
            r.is_absolute_state = true;
            py::sequence pair = py::reinterpret_borrow<py::sequence>(meas);
            if (pair.size() >= 2) {
                py::sequence sc = py::reinterpret_borrow<py::sequence>(pair[0]);
                py::sequence tgt = py::reinterpret_borrow<py::sequence>(pair[1]);
                if (sc.size() >= 6) {
                    r.spacecraft_state.position = py_to_vec3(sc[0], "sc.position");
                    r.spacecraft_state.velocity = py_to_vec3(sc[1], "sc.velocity");
                    r.spacecraft_state.acceleration = py_to_vec3(sc[2], "sc.acceleration");
                    r.spacecraft_state.attitude = py_to_quat(sc[3], "sc.attitude");
                    r.spacecraft_state.angular_velocity = py_to_vec3(sc[4], "sc.angular_velocity");
                    r.spacecraft_state.angular_acceleration = py_to_vec3(sc[5], "sc.angular_acceleration");
                }
                if (tgt.size() >= 6) {
                    r.target_state.position = py_to_vec3(tgt[0], "target.position");
                    r.target_state.velocity = py_to_vec3(tgt[1], "target.velocity");
                    r.target_state.acceleration = py_to_vec3(tgt[2], "target.acceleration");
                    r.target_state.attitude = py_to_quat(tgt[3], "target.attitude");
                    r.target_state.angular_velocity = py_to_vec3(tgt[4], "target.angular_velocity");
                    r.target_state.angular_acceleration = py_to_vec3(tgt[5], "target.angular_acceleration");
                }
            }
        } else if (!meas.is_none()) {
            py::array_t<double, py::array::c_style | py::array::forcecast> arr =
                py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(meas);
            if (arr) {
                const double* p = arr.data();
                r.measurement.assign(p, p + arr.size());
            }
        }

        out.push_back(std::move(r));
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
        snap.t = sd.attr("t").cast<double>();
        snap.tick = sd.attr("tick").cast<std::uint64_t>();
        snap.true_state = py_state_to_cpp(sd.attr("true_state"));
        if (py::hasattr(sd, "target_name") && !sd.attr("target_name").is_none()) {
            snap.target_name = sd.attr("target_name").cast<std::string>();
        }
    }
    return snap;
}

SimulationContext py_sim_context_to_cpp(py::handle sim_data, py::handle self_sc, double dt_guid) {
    SimulationContext ctx{};
    ctx.dt = dt_guid;
    if (sim_data && !sim_data.is_none()) {
        if (py::hasattr(sim_data, "t")) {
            ctx.t = sim_data.attr("t").cast<double>();
        }
        if (py::hasattr(sim_data, "dt_master")) {
            ctx.dt_master = sim_data.attr("dt_master").cast<double>();
        }
        if (py::hasattr(sim_data, "tick")) {
            ctx.tick = sim_data.attr("tick").cast<std::uint64_t>();
        }
        if (py::hasattr(sim_data, "max_sim_time")) {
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
        ctx.self = py_spacecraft_to_snapshot(self_sc);
        ctx.t = ctx.self.t;
        ctx.tick = ctx.self.tick;
    }
    return ctx;
}

std::vector<ActuatorInfo> py_actuators_to_cpp(py::handle actuators_obj) {
    std::vector<ActuatorInfo> out;
    if (!actuators_obj || actuators_obj.is_none()) {
        return out;
    }
    py::sequence seq = py::reinterpret_borrow<py::sequence>(actuators_obj);
    out.reserve(seq.size());
    for (py::handle act : seq) {
        ActuatorInfo info{};
        if (py::hasattr(act, "name") && !act.attr("name").is_none()) {
            info.name = act.attr("name").cast<std::string>();
        }
        info.type = py::str(act.get_type().attr("__name__")).cast<std::string>();
        if (py::hasattr(act, "direction") && !act.attr("direction").is_none()) {
            info.direction = py_to_vec3(act.attr("direction"), "actuator.direction");
        }
        if (py::hasattr(act, "position") && !act.attr("position").is_none()) {
            info.position = py_to_vec3(act.attr("position"), "actuator.position");
        }
        if (py::hasattr(act, "nominal_thrust") && !act.attr("nominal_thrust").is_none()) {
            info.nominal_thrust = act.attr("nominal_thrust").cast<double>();
        }
        if (py::hasattr(act, "override_torque") && !act.attr("override_torque").is_none()) {
            info.override_torque = act.attr("override_torque").cast<bool>();
        }
        if (py::hasattr(act, "override_torque_value") && !act.attr("override_torque_value").is_none()) {
            info.override_torque_value = act.attr("override_torque_value").cast<double>();
        }
        if (py::hasattr(act, "command_mode") && !act.attr("command_mode").is_none()) {
            const std::string mode = act.attr("command_mode").cast<std::string>();
            info.command_mode = (mode == "PWM") ? 0 : 1;
        }
        if (py::hasattr(act, "modulation_window") && !act.attr("modulation_window").is_none()) {
            info.modulation_window = act.attr("modulation_window").cast<double>();
        }
        if (py::hasattr(act, "minimum_on_time") && !act.attr("minimum_on_time").is_none()) {
            info.minimum_on_time = act.attr("minimum_on_time").cast<double>();
        }
        if (py::hasattr(act, "activation_threshold") && !act.attr("activation_threshold").is_none()) {
            info.activation_threshold = act.attr("activation_threshold").cast<double>();
        }
        if (py::hasattr(act, "_cpp_index") && !act.attr("_cpp_index").is_none()) {
            info.rcs_bank_index = act.attr("_cpp_index").cast<int>();
        }
        out.push_back(std::move(info));
    }
    return out;
}

}  // namespace

void bind_gnc(py::module_& m) {
    // ------------------------------------------------------------------------
    // C++ GNC Data Types
    // ------------------------------------------------------------------------
    py::class_<StateVariables>(m, "GncStateVariables")
        .def(py::init<>())
        .def_property(
            "position",
            [](const StateVariables& s) { return vec3_to_py(s.position); },
            [](StateVariables& s, py::handle v) { s.position = py_to_vec3(v, "position"); }
        )
        .def_property(
            "velocity",
            [](const StateVariables& s) { return vec3_to_py(s.velocity); },
            [](StateVariables& s, py::handle v) { s.velocity = py_to_vec3(v, "velocity"); }
        )
        .def_property(
            "acceleration",
            [](const StateVariables& s) { return vec3_to_py(s.acceleration); },
            [](StateVariables& s, py::handle v) { s.acceleration = py_to_vec3(v, "acceleration"); }
        )
        .def_property(
            "attitude",
            [](const StateVariables& s) { return quat_to_py(s.attitude); },
            [](StateVariables& s, py::handle v) { s.attitude = py_to_quat(v, "attitude"); }
        )
        .def_property(
            "angular_velocity",
            [](const StateVariables& s) { return vec3_to_py(s.angular_velocity); },
            [](StateVariables& s, py::handle v) { s.angular_velocity = py_to_vec3(v, "angular_velocity"); }
        )
        .def_property(
            "angular_acceleration",
            [](const StateVariables& s) { return vec3_to_py(s.angular_acceleration); },
            [](StateVariables& s, py::handle v) { s.angular_acceleration = py_to_vec3(v, "angular_acceleration"); }
        )
        .def_readwrite("translational_frame", &StateVariables::translational_frame)
        .def_readwrite("rotational_frame", &StateVariables::rotational_frame);

    py::class_<NavigationOutput>(m, "GncNavigationOutput")
        .def(py::init<>())
        .def_readwrite("spacecraft_state", &NavigationOutput::spacecraft_state)
        .def_readwrite("target_state", &NavigationOutput::target_state)
        .def_readwrite("frame", &NavigationOutput::frame);

    py::class_<GuidanceOutput>(m, "GncGuidanceOutput")
        .def(py::init<>())
        .def_readwrite("state", &GuidanceOutput::state)
        .def_readwrite("frame", &GuidanceOutput::frame);

    py::class_<ControlOutput>(m, "GncControlOutput")
        .def(py::init<>())
        .def_property(
            "force",
            [](const ControlOutput& c) { return vec3_to_py(c.force); },
            [](ControlOutput& c, py::handle v) { c.force = py_to_vec3(v, "force"); }
        )
        .def_property(
            "torque",
            [](const ControlOutput& c) { return vec3_to_py(c.torque); },
            [](ControlOutput& c, py::handle v) { c.torque = py_to_vec3(v, "torque"); }
        )
        .def_readwrite("frame", &ControlOutput::frame);

    py::class_<PipelineStepTiming>(m, "GncPipelineTiming")
        .def_readonly("nav_seconds", &PipelineStepTiming::nav_seconds)
        .def_readonly("guid_seconds", &PipelineStepTiming::guid_seconds)
        .def_readonly("ctrl_seconds", &PipelineStepTiming::ctrl_seconds)
        .def_readonly("ran_nav", &PipelineStepTiming::ran_nav)
        .def_readonly("ran_guid", &PipelineStepTiming::ran_guid)
        .def_readonly("ran_ctrl", &PipelineStepTiming::ran_ctrl);

    // ------------------------------------------------------------------------
    // Abstract C++ GNC Base Classes (shared_ptr holders for plugin & pybind11 interop)
    // ------------------------------------------------------------------------
    py::class_<NavigationBase, std::shared_ptr<NavigationBase>>(m, "CppNavigationBase")
        .def("reset", &NavigationBase::reset)
        .def("clone", [](const std::shared_ptr<NavigationBase>& self) {
            return clone_navigation(self);
        })
        .def("estimate_from_python_sensors", [](NavigationBase& self, py::handle sensors) {
            return self.estimate(py_sensors_to_cpp(sensors));
        });

    py::class_<GuidanceBase, std::shared_ptr<GuidanceBase>>(m, "CppGuidanceBase")
        .def("reset", &GuidanceBase::reset)
        .def("clone", [](const std::shared_ptr<GuidanceBase>& self) {
            return clone_guidance(self);
        })
        .def(
            "compute_reference_from_python",
            [](GuidanceBase& self, py::handle nav_py, py::handle sim_data_py, py::handle self_sc, double dt_guid) {
                return self.compute_reference(
                    py_nav_to_cpp(nav_py),
                    py_sim_context_to_cpp(sim_data_py, self_sc, dt_guid)
                );
            },
            py::arg("navigation_data"),
            py::arg("simulation_data"),
            py::arg("self_spacecraft") = py::none(),
            py::arg("dt_guid") = 0.1
        );

    py::class_<ControllerBase, std::shared_ptr<ControllerBase>>(m, "CppControllerBase")
        .def("reset", &ControllerBase::reset)
        .def("clone", [](const std::shared_ptr<ControllerBase>& self) {
            return clone_controller(self);
        })
        .def("compute_control_from_python", [](ControllerBase& self, py::handle nav_py, py::handle guid_py) {
            return self.compute_control(py_nav_to_cpp(nav_py), py_guid_to_cpp(guid_py));
        });

    py::class_<ControlAllocatorBase, std::shared_ptr<ControlAllocatorBase>>(m, "CppControlAllocatorBase")
        .def("reset", &ControlAllocatorBase::reset)
        .def("clone", [](const std::shared_ptr<ControlAllocatorBase>& self) {
            return clone_allocator(self);
        })
        .def("set_actuators_from_python", [](ControlAllocatorBase& self, py::handle actuators_py) {
            self.set_actuators(py_actuators_to_cpp(actuators_py));
        })
        .def("allocate_from_python", [](ControlAllocatorBase& self, py::handle ctrl_py) {
            std::vector<double> commands;
            self.allocate(py_ctrl_to_cpp(ctrl_py), commands);
            return commands;
        });

    // ------------------------------------------------------------------------
    // Built-in C++ GNC Classes
    // ------------------------------------------------------------------------
    py::class_<IdealNavigation, NavigationBase, std::shared_ptr<IdealNavigation>>(m, "CppIdealNavigation")
        .def(py::init<int>(), py::arg("sensor_to_be_use") = 1);

    py::class_<ConstantReferenceGuidance, GuidanceBase, std::shared_ptr<ConstantReferenceGuidance>>(
        m, "CppConstantReferenceGuidance"
    )
        .def(
            py::init([](
                py::handle desired_position,
                py::handle desired_velocity,
                py::handle desired_acceleration,
                py::handle desired_quaternion,
                py::handle desired_angular_velocity,
                py::handle desired_angular_acceleration
            ) {
                return std::make_shared<ConstantReferenceGuidance>(
                    py_to_vec3(desired_position, "desired_position"),
                    py_to_vec3(desired_velocity, "desired_velocity"),
                    py_to_vec3(desired_acceleration, "desired_acceleration"),
                    py_to_quat(desired_quaternion, "desired_quaternion"),
                    py_to_vec3(desired_angular_velocity, "desired_angular_velocity"),
                    py_to_vec3(desired_angular_acceleration, "desired_angular_acceleration")
                );
            }),
            py::arg("desired_position"),
            py::arg("desired_velocity"),
            py::arg("desired_acceleration"),
            py::arg("desired_quaternion"),
            py::arg("desired_angular_velocity"),
            py::arg("desired_angular_acceleration")
        );

    py::class_<PDController, ControllerBase, std::shared_ptr<PDController>>(m, "CppPDController")
        .def(
            py::init([](
                py::handle kp_rot,
                py::handle kd_rot,
                py::handle kp_trans,
                py::handle kd_trans,
                std::optional<double> min_torque,
                std::optional<double> max_torque
            ) {
                return std::make_shared<PDController>(
                    py_to_vec3(kp_rot, "Kp_rotational"),
                    py_to_vec3(kd_rot, "Kd_rotational"),
                    py_to_vec3(kp_trans, "Kp_translational"),
                    py_to_vec3(kd_trans, "Kd_translational"),
                    min_torque,
                    max_torque
                );
            }),
            py::arg("Kp_rotational"),
            py::arg("Kd_rotational"),
            py::arg("Kp_translational"),
            py::arg("Kd_translational"),
            py::arg("minimum_torque") = std::nullopt,
            py::arg("maximum_torque") = std::nullopt
        );

    py::class_<PDAttitudeController, ControllerBase, std::shared_ptr<PDAttitudeController>>(
        m, "CppPDAttitudeController"
    )
        .def(
            py::init([](
                py::handle kp,
                py::handle kd,
                std::optional<double> min_torque,
                std::optional<double> max_torque
            ) {
                return std::make_shared<PDAttitudeController>(
                    py_to_vec3(kp, "Kp"),
                    py_to_vec3(kd, "Kd"),
                    min_torque,
                    max_torque
                );
            }),
            py::arg("Kp"),
            py::arg("Kd"),
            py::arg("minimum_torque") = std::nullopt,
            py::arg("maximum_torque") = std::nullopt
        );

    py::class_<BasicRCSAllocator, ControlAllocatorBase, std::shared_ptr<BasicRCSAllocator>>(
        m, "CppBasicRCSAllocator"
    )
        .def(py::init<>());

    py::class_<MultiRCSAllocator, ControlAllocatorBase, std::shared_ptr<MultiRCSAllocator>>(
        m, "CppMultiRCSAllocator"
    )
        .def(py::init<>());

    // ------------------------------------------------------------------------
    // Dynamic Plugin Loader Functions
    // ------------------------------------------------------------------------
    m.def(
        "load_navigation_plugin",
        [](const std::string& path, const py::dict& params) {
            return load_navigation_plugin(path, py_dict_to_params(params));
        },
        py::arg("library_path"),
        py::arg("params") = py::dict()
    );

    m.def(
        "load_guidance_plugin",
        [](const std::string& path, const py::dict& params) {
            return load_guidance_plugin(path, py_dict_to_params(params));
        },
        py::arg("library_path"),
        py::arg("params") = py::dict()
    );

    m.def(
        "load_controller_plugin",
        [](const std::string& path, const py::dict& params) {
            return load_controller_plugin(path, py_dict_to_params(params));
        },
        py::arg("library_path"),
        py::arg("params") = py::dict()
    );

    m.def(
        "load_allocator_plugin",
        [](const std::string& path, const py::dict& params) {
            return load_allocator_plugin(path, py_dict_to_params(params));
        },
        py::arg("library_path"),
        py::arg("params") = py::dict()
    );

    // ------------------------------------------------------------------------
    // GncPipeline
    // ------------------------------------------------------------------------
    py::class_<GncPipeline>(m, "GncPipeline")
        .def(py::init<>())
        .def("set_navigation", &GncPipeline::set_navigation)
        .def("set_guidance", &GncPipeline::set_guidance)
        .def("set_controller", &GncPipeline::set_controller)
        .def("set_allocator", &GncPipeline::set_allocator)
        .def("set_actuators_from_python", [](GncPipeline& self, py::handle actuators_py) {
            self.set_actuators(py_actuators_to_cpp(actuators_py));
        })
        .def("has_navigation", &GncPipeline::has_navigation)
        .def("has_guidance", &GncPipeline::has_guidance)
        .def("has_controller", &GncPipeline::has_controller)
        .def("has_allocator", &GncPipeline::has_allocator)
        .def("set_navigation_output_from_python", [](GncPipeline& self, py::handle nav_py) {
            self.set_navigation_output(py_nav_to_cpp(nav_py));
        })
        .def("set_guidance_output_from_python", [](GncPipeline& self, py::handle guid_py) {
            self.set_guidance_output(py_guid_to_cpp(guid_py));
        })
        .def("set_control_output_from_python", [](GncPipeline& self, py::handle ctrl_py) {
            self.set_control_output(py_ctrl_to_cpp(ctrl_py));
        })
        .def("get_navigation_output", &GncPipeline::navigation_output, py::return_value_policy::copy)
        .def("get_guidance_output", &GncPipeline::guidance_output, py::return_value_policy::copy)
        .def("get_control_output", &GncPipeline::control_output, py::return_value_policy::copy)
        .def("get_actuator_commands", &GncPipeline::actuator_commands, py::return_value_policy::copy)
        .def(
            "run_navigation_from_python",
            [](GncPipeline& self, py::handle sensors_py, bool profile) {
                return self.run_navigation(py_sensors_to_cpp(sensors_py), profile);
            },
            py::arg("sensors"),
            py::arg("profile") = false
        )
        .def(
            "run_guidance_from_python",
            [](GncPipeline& self, py::handle sim_data_py, py::handle self_sc, double dt_guid, bool profile) {
                return self.run_guidance(py_sim_context_to_cpp(sim_data_py, self_sc, dt_guid), profile);
            },
            py::arg("simulation_data"),
            py::arg("self_spacecraft"),
            py::arg("dt_guid") = 0.1,
            py::arg("profile") = false
        )
        .def(
            "run_control_and_allocate",
            [](GncPipeline& self, argos::RCSThrusterBank* rcs_bank, bool profile) {
                const double dt = self.run_control_and_allocate(rcs_bank, profile);
                const auto& ctrl = self.control_output();
                return py::make_tuple(vec3_to_py(ctrl.force), vec3_to_py(ctrl.torque), dt);
            },
            py::arg("rcs_bank") = nullptr,
            py::arg("profile") = false
        )
        .def(
            "run_control_and_allocate_from_python",
            [](GncPipeline& self, py::handle nav_py, py::handle guid_py, argos::RCSThrusterBank* rcs_bank, bool profile) {
                self.set_navigation_output(py_nav_to_cpp(nav_py));
                self.set_guidance_output(py_guid_to_cpp(guid_py));
                const double dt = self.run_control_and_allocate(rcs_bank, profile);
                const auto& ctrl = self.control_output();
                return py::make_tuple(vec3_to_py(ctrl.force), vec3_to_py(ctrl.torque), dt);
            },
            py::arg("navigation_data"),
            py::arg("guidance_data"),
            py::arg("rcs_bank") = nullptr,
            py::arg("profile") = false
        )
        .def(
            "run_allocate_only_from_python",
            [](GncPipeline& self, py::handle ctrl_py, argos::RCSThrusterBank* rcs_bank) {
                self.set_control_output(py_ctrl_to_cpp(ctrl_py));
                self.run_allocate_only(rcs_bank);
            },
            py::arg("control_output"),
            py::arg("rcs_bank") = nullptr
        )
        .def(
            "step_from_python",
            [](
                GncPipeline& self,
                bool run_nav,
                py::handle sensors_py,
                bool run_guid,
                py::handle sim_data_py,
                py::handle self_sc,
                double dt_guid,
                bool run_ctrl,
                argos::RCSThrusterBank* rcs_bank,
                bool profile
            ) {
                std::vector<SensorReading> sensors;
                if (run_nav && self.has_navigation()) {
                    sensors = py_sensors_to_cpp(sensors_py);
                }
                SimulationContext ctx;
                if (run_guid && self.has_guidance()) {
                    ctx = py_sim_context_to_cpp(sim_data_py, self_sc, dt_guid);
                }
                return self.step(
                    run_nav,
                    (run_nav && self.has_navigation()) ? &sensors : nullptr,
                    run_guid,
                    (run_guid && self.has_guidance()) ? &ctx : nullptr,
                    run_ctrl,
                    rcs_bank,
                    profile
                );
            },
            py::arg("run_nav"),
            py::arg("sensors"),
            py::arg("run_guid"),
            py::arg("simulation_data"),
            py::arg("self_spacecraft"),
            py::arg("dt_guid"),
            py::arg("run_ctrl"),
            py::arg("rcs_bank") = nullptr,
            py::arg("profile") = false
        );
}

}  // namespace argos::gnc
