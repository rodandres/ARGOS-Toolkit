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

// Interned attribute name cache for zero-allocation CPython attribute lookups
struct AttrKeys {
    py::str t{"t"};
    py::str dt_master{"dt_master"};
    py::str tick{"tick"};
    py::str max_sim_time{"max_sim_time"};
    py::str spacecrafts{"spacecrafts"};
    py::str name{"name"};
    py::str mass{"mass"};
    py::str inertia_tensor{"inertia_tensor"};
    py::str inertia_tensor_inv{"inertia_tensor_inv"};
    py::str spacecraft_data{"spacecraft_data"};
    py::str true_state{"true_state"};
    py::str target_name{"target_name"};
    py::str navigation_data{"navigation_data"};
    py::str guidance_data{"guidance_data"};
    py::str control_data{"control_data"};
    py::str exerted_data{"exerted_data"};
    py::str spacecraft_state{"spacecraft_state"};
    py::str target_state{"target_state"};
    py::str state{"state"};
    py::str frame{"frame"};
    py::str position{"position"};
    py::str velocity{"velocity"};
    py::str acceleration{"acceleration"};
    py::str attitude{"attitude"};
    py::str angular_velocity{"angular_velocity"};
    py::str angular_acceleration{"angular_acceleration"};
    py::str translational_frame{"translational_frame"};
    py::str rotational_frame{"rotational_frame"};
    py::str force{"force"};
    py::str torque{"torque"};
};

const AttrKeys& attr_keys() {
    static AttrKeys* keys = new AttrKeys();
    return *keys;
}

inline py::object getattr_opt(py::handle obj, const py::str& key) {
    PyObject* res = PyObject_GetAttr(obj.ptr(), key.ptr());
    if (!res) {
        PyErr_Clear();
        return py::none();
    }
    return py::reinterpret_steal<py::object>(res);
}

inline Vec3 py_to_vec3(py::handle obj, const char* name) {
    if (py::isinstance<py::array_t<double, py::array::c_style>>(obj)) {
        auto arr = py::reinterpret_borrow<py::array_t<double, py::array::c_style>>(obj);
        if (arr.ndim() == 1 && arr.shape(0) == 3) {
            const double* p = arr.data();
            return {p[0], p[1], p[2]};
        }
    }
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

inline Quat py_to_quat(py::handle obj, const char* name) {
    if (py::isinstance<py::array_t<double, py::array::c_style>>(obj)) {
        auto arr = py::reinterpret_borrow<py::array_t<double, py::array::c_style>>(obj);
        if (arr.ndim() == 1 && arr.shape(0) == 4) {
            const double* p = arr.data();
            return {p[0], p[1], p[2], p[3]};
        }
    }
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

inline Mat3 py_to_mat3(py::handle obj, const char* name) {
    if (py::isinstance<py::array_t<double, py::array::c_style>>(obj)) {
        auto arr = py::reinterpret_borrow<py::array_t<double, py::array::c_style>>(obj);
        if (arr.ndim() == 2 && arr.shape(0) == 3 && arr.shape(1) == 3) {
            const double* p = arr.data();
            return {{{p[0], p[1], p[2]}, {p[3], p[4], p[5]}, {p[6], p[7], p[8]}}};
        }
    }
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
    py::object nm = getattr_opt(frame_obj, attr_keys().name);
    if (!nm.is_none()) {
        return nm.cast<std::string>();
    }
    return "NONE";
}

StateVariables py_state_to_cpp(py::handle obj, bool include_frames_and_accel = true) {
    StateVariables s{};
    if (!obj || obj.is_none()) {
        return s;
    }
    const auto& k = attr_keys();
    if (py::object v = getattr_opt(obj, k.position); !v.is_none()) {
        s.position = py_to_vec3(v, "position");
    }
    if (py::object v = getattr_opt(obj, k.velocity); !v.is_none()) {
        s.velocity = py_to_vec3(v, "velocity");
    }
    if (py::object v = getattr_opt(obj, k.attitude); !v.is_none()) {
        s.attitude = py_to_quat(v, "attitude");
    }
    if (py::object v = getattr_opt(obj, k.angular_velocity); !v.is_none()) {
        s.angular_velocity = py_to_vec3(v, "angular_velocity");
    }
    if (include_frames_and_accel) {
        if (py::object v = getattr_opt(obj, k.acceleration); !v.is_none()) {
            s.acceleration = py_to_vec3(v, "acceleration");
        }
        if (py::object v = getattr_opt(obj, k.angular_acceleration); !v.is_none()) {
            s.angular_acceleration = py_to_vec3(v, "angular_acceleration");
        }
        if (py::object v = getattr_opt(obj, k.translational_frame); !v.is_none()) {
            s.translational_frame = frame_name_from_py(v);
        }
        if (py::object v = getattr_opt(obj, k.rotational_frame); !v.is_none()) {
            s.rotational_frame = frame_name_from_py(v);
        }
    }
    return s;
}

NavigationOutput py_nav_to_cpp(py::handle obj) {
    NavigationOutput out{};
    if (!obj || obj.is_none()) {
        return out;
    }
    const auto& k = attr_keys();
    out.spacecraft_state = py_state_to_cpp(getattr_opt(obj, k.spacecraft_state), false);
    out.target_state = py_state_to_cpp(getattr_opt(obj, k.target_state), false);
    if (py::object v = getattr_opt(obj, k.frame); !v.is_none()) {
        out.frame = frame_name_from_py(v);
    }
    return out;
}

GuidanceOutput py_guid_to_cpp(py::handle obj) {
    GuidanceOutput out{};
    if (!obj || obj.is_none()) {
        return out;
    }
    const auto& k = attr_keys();
    out.state = py_state_to_cpp(getattr_opt(obj, k.state), true);
    if (py::object v = getattr_opt(obj, k.frame); !v.is_none()) {
        out.frame = frame_name_from_py(v);
    }
    return out;
}

ControlOutput py_ctrl_to_cpp(py::handle obj) {
    ControlOutput out{};
    if (!obj || obj.is_none()) {
        return out;
    }
    const auto& k = attr_keys();
    if (py::object v = getattr_opt(obj, k.force); !v.is_none()) {
        out.force = py_to_vec3(v, "force");
    }
    if (py::object v = getattr_opt(obj, k.torque); !v.is_none()) {
        out.torque = py_to_vec3(v, "torque");
    }
    if (py::object v = getattr_opt(obj, k.frame); !v.is_none()) {
        out.frame = frame_name_from_py(v);
    }
    return out;
}

SpacecraftSnapshot py_spacecraft_to_snapshot(
    py::handle sc,
    bool include_mass_inertia = true,
    bool include_true_state = true
) {
    SpacecraftSnapshot snap{};
    if (!sc || sc.is_none()) {
        return snap;
    }
    const auto& k = attr_keys();
    if (py::object v = getattr_opt(sc, k.name); !v.is_none()) {
        snap.name = v.cast<std::string>();
    }
    if (include_mass_inertia) {
        if (py::object v = getattr_opt(sc, k.mass); !v.is_none()) {
            snap.mass = v.cast<double>();
        }
        if (py::object v = getattr_opt(sc, k.inertia_tensor); !v.is_none()) {
            snap.inertia_tensor = py_to_mat3(v, "inertia_tensor");
        }
        if (py::object v = getattr_opt(sc, k.inertia_tensor_inv); !v.is_none()) {
            snap.inertia_tensor_inv = py_to_mat3(v, "inertia_tensor_inv");
        }
    }
    if (py::object sd = getattr_opt(sc, k.spacecraft_data); !sd.is_none()) {
        if (py::object v = getattr_opt(sd, k.t); !v.is_none()) {
            snap.t = v.cast<double>();
        }
        if (py::object v = getattr_opt(sd, k.tick); !v.is_none()) {
            snap.tick = v.cast<std::uint64_t>();
        }
        if (include_true_state) {
            if (py::object v = getattr_opt(sd, k.true_state); !v.is_none()) {
                snap.true_state = py_state_to_cpp(v, false);
            }
        }
        if (py::object v = getattr_opt(sd, k.target_name); !v.is_none()) {
            snap.target_name = v.cast<std::string>();
        }
    }
    return snap;
}

// Per-CppMissionManager pointer-identity cache (skips re-converting unchanged Nav/Guid/Ctrl objects)
struct MissionBindingCache {
    py::object last_nav_obj = py::none();
    NavigationOutput last_nav_cpp{};
    py::object last_guid_obj = py::none();
    GuidanceOutput last_guid_cpp{};
    py::object last_ctrl_obj = py::none();
    ControlOutput last_ctrl_cpp{};

    ~MissionBindingCache() {
        if (!Py_IsInitialized()) {
            last_nav_obj.release();
            last_guid_obj.release();
            last_ctrl_obj.release();
        }
    }
};

MissionBindingCache& get_binding_cache(CppMissionManager& mm) {
    auto& slot = mm.binding_cache();
    if (!slot) {
        slot = std::make_shared<MissionBindingCache>();
    }
    return *static_cast<MissionBindingCache*>(slot.get());
}

void fill_transition_context_from_python(
    TransitionContext& ctx,
    MissionBindingCache* cache,
    py::handle sim_data,
    py::handle self_sc,
    const std::string& current_phase_name,
    double phase_entry_time,
    std::uint32_t fields_mask
) {
    const auto& k = attr_keys();
    ctx.current_phase_name = current_phase_name;
    ctx.phase_entry_time = phase_entry_time;

    const bool need_true = has_context_field(fields_mask, ContextField::SELF_TRUE_STATE);
    const bool need_nav = has_context_field(fields_mask, ContextField::SELF_NAVIGATION);
    const bool need_guid = has_context_field(fields_mask, ContextField::SELF_GUIDANCE);
    const bool need_ctrl = has_context_field(fields_mask, ContextField::SELF_CONTROL);
    const bool need_exert = has_context_field(fields_mask, ContextField::SELF_EXERTED);
    const bool need_others = has_context_field(fields_mask, ContextField::OTHER_SPACECRAFTS);
    const bool need_mass = has_context_field(fields_mask, ContextField::MASS_INERTIA);

    py::object effective_self = (self_sc && !self_sc.is_none())
        ? py::reinterpret_borrow<py::object>(self_sc)
        : py::none();

    if (sim_data && !sim_data.is_none()) {
        if (py::object v = getattr_opt(sim_data, k.t); !v.is_none()) {
            ctx.t = v.cast<double>();
        }
        if (py::object v = getattr_opt(sim_data, k.dt_master); !v.is_none()) {
            ctx.dt_master = v.cast<double>();
        }
        if (py::object v = getattr_opt(sim_data, k.tick); !v.is_none()) {
            ctx.tick = v.cast<std::uint64_t>();
        }
        if (py::object v = getattr_opt(sim_data, k.max_sim_time); !v.is_none()) {
            ctx.max_sim_time = v.cast<double>();
        }
        if (effective_self.is_none()) {
            if (py::object scs_obj = getattr_opt(sim_data, k.spacecrafts); !scs_obj.is_none()) {
                py::sequence scs = py::reinterpret_borrow<py::sequence>(scs_obj);
                if (scs.size() == 1) {
                    effective_self = scs[0];
                }
            }
        }
    }

    // Populate self spacecraft telemetry according to fields_mask
    if (!effective_self.is_none()) {
        py::object sd = getattr_opt(effective_self, k.spacecraft_data);
        if (!sd.is_none()) {
            if (py::object v = getattr_opt(sd, k.t); !v.is_none()) {
                ctx.self.snapshot.t = v.cast<double>();
                ctx.t = ctx.self.snapshot.t;
            }
            if (py::object v = getattr_opt(sd, k.tick); !v.is_none()) {
                ctx.self.snapshot.tick = v.cast<std::uint64_t>();
                ctx.tick = ctx.self.snapshot.tick;
            }
            if (need_true || need_others) {
                if (py::object v = getattr_opt(effective_self, k.name); !v.is_none()) {
                    ctx.self.snapshot.name = v.cast<std::string>();
                }
                if (py::object v = getattr_opt(sd, k.target_name); !v.is_none()) {
                    ctx.self.snapshot.target_name = v.cast<std::string>();
                }
            }
            if (need_mass) {
                if (py::object v = getattr_opt(effective_self, k.mass); !v.is_none()) {
                    ctx.self.snapshot.mass = v.cast<double>();
                }
                if (py::object v = getattr_opt(effective_self, k.inertia_tensor); !v.is_none()) {
                    ctx.self.snapshot.inertia_tensor = py_to_mat3(v, "inertia_tensor");
                }
                if (py::object v = getattr_opt(effective_self, k.inertia_tensor_inv); !v.is_none()) {
                    ctx.self.snapshot.inertia_tensor_inv = py_to_mat3(v, "inertia_tensor_inv");
                }
            }
            if (need_true) {
                ctx.self.snapshot.true_state = py_state_to_cpp(getattr_opt(sd, k.true_state), false);
            }
            if (need_nav) {
                py::object nav_obj = getattr_opt(sd, k.navigation_data);
                if (cache && nav_obj.ptr() == cache->last_nav_obj.ptr()) {
                    ctx.self.navigation_data = cache->last_nav_cpp;
                } else {
                    ctx.self.navigation_data = py_nav_to_cpp(nav_obj);
                    if (cache) {
                        cache->last_nav_obj = std::move(nav_obj);
                        cache->last_nav_cpp = ctx.self.navigation_data;
                    }
                }
            }
            if (need_guid) {
                py::object guid_obj = getattr_opt(sd, k.guidance_data);
                if (cache && guid_obj.ptr() == cache->last_guid_obj.ptr()) {
                    ctx.self.guidance_data = cache->last_guid_cpp;
                } else {
                    ctx.self.guidance_data = py_guid_to_cpp(guid_obj);
                    if (cache) {
                        cache->last_guid_obj = std::move(guid_obj);
                        cache->last_guid_cpp = ctx.self.guidance_data;
                    }
                }
            }
            if (need_ctrl) {
                py::object ctrl_obj = getattr_opt(sd, k.control_data);
                if (cache && ctrl_obj.ptr() == cache->last_ctrl_obj.ptr()) {
                    ctx.self.control_data = cache->last_ctrl_cpp;
                } else {
                    ctx.self.control_data = py_ctrl_to_cpp(ctrl_obj);
                    if (cache) {
                        cache->last_ctrl_obj = std::move(ctrl_obj);
                        cache->last_ctrl_cpp = ctx.self.control_data;
                    }
                }
            }
            if (need_exert) {
                py::object ex = getattr_opt(sd, k.exerted_data);
                if (!ex.is_none()) {
                    if (py::object v = getattr_opt(ex, k.force); !v.is_none()) {
                        ctx.self.exerted_force = py_to_vec3(v, "exerted_force");
                    } else {
                        ctx.self.exerted_force = argos::gnc::zero_vec3();
                    }
                    if (py::object v = getattr_opt(ex, k.torque); !v.is_none()) {
                        ctx.self.exerted_torque = py_to_vec3(v, "exerted_torque");
                    } else {
                        ctx.self.exerted_torque = argos::gnc::zero_vec3();
                    }
                } else {
                    ctx.self.exerted_force = argos::gnc::zero_vec3();
                    ctx.self.exerted_torque = argos::gnc::zero_vec3();
                }
            }
        }
    }

    // Populate ctx.spacecrafts only when requested, reusing self.snapshot without duplicate conversion
    ctx.spacecrafts.clear();
    if (need_others && sim_data && !sim_data.is_none()) {
        if (py::object scs_obj = getattr_opt(sim_data, k.spacecrafts); !scs_obj.is_none()) {
            py::sequence scs = py::reinterpret_borrow<py::sequence>(scs_obj);
            ctx.spacecrafts.reserve(scs.size());
            for (py::handle sc : scs) {
                if (!effective_self.is_none() && sc.ptr() == effective_self.ptr()) {
                    ctx.spacecrafts.push_back(ctx.self.snapshot);
                } else {
                    ctx.spacecrafts.push_back(
                        py_spacecraft_to_snapshot(sc, need_mass, true)
                    );
                }
            }
        }
    }

    ctx.time_in_phase = ctx.t - ctx.phase_entry_time;
}

TransitionContext py_transition_context_to_cpp(
    py::handle sim_data,
    py::handle self_sc,
    const std::string& current_phase_name,
    double phase_entry_time,
    std::uint32_t fields_mask = static_cast<std::uint32_t>(ContextField::ALL)
) {
    TransitionContext ctx{};
    fill_transition_context_from_python(
        ctx, nullptr, sim_data, self_sc, current_phase_name, phase_entry_time, fields_mask
    );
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
                        sim_data,
                        self_sc,
                        current_phase_name,
                        phase_entry_time,
                        self.required_context_fields()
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
                auto& ctx = self.scratch_context();
                auto& cache = get_binding_cache(self);
                fill_transition_context_from_python(
                    ctx,
                    &cache,
                    sim_data,
                    self_sc,
                    self.current_phase(),
                    self.phase_entry_time(),
                    self.current_phase_required_fields()
                );
                return self.evaluate_cpp_transitions(ctx);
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
