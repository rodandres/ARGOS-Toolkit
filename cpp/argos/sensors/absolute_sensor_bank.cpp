#include "absolute_sensor_bank.hpp"

#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace py = pybind11;

namespace argos::sensors {

namespace {

constexpr std::array<std::size_t, 6> kStateDims = {3, 3, 3, 4, 3, 3};
constexpr std::array<std::size_t, 6> kStateOffsets = {0, 3, 6, 9, 13, 16};

struct StateAttrKeys {
    PyObject* position = nullptr;
    PyObject* velocity = nullptr;
    PyObject* acceleration = nullptr;
    PyObject* attitude = nullptr;
    PyObject* angular_velocity = nullptr;
    PyObject* angular_acceleration = nullptr;

    PyObject* bias = nullptr;
    PyObject* noise_std = nullptr;
    PyObject* random_walk_std = nullptr;
    PyObject* saturation_limit = nullptr;
    PyObject* quantization_bits = nullptr;

    static const StateAttrKeys& get() {
        static StateAttrKeys keys = []() {
            StateAttrKeys k;
            k.position = PyUnicode_InternFromString("position");
            k.velocity = PyUnicode_InternFromString("velocity");
            k.acceleration = PyUnicode_InternFromString("acceleration");
            k.attitude = PyUnicode_InternFromString("attitude");
            k.angular_velocity = PyUnicode_InternFromString("angular_velocity");
            k.angular_acceleration = PyUnicode_InternFromString("angular_acceleration");

            k.bias = PyUnicode_InternFromString("bias");
            k.noise_std = PyUnicode_InternFromString("noise_std");
            k.random_walk_std = PyUnicode_InternFromString("random_walk_std");
            k.saturation_limit = PyUnicode_InternFromString("saturation_limit");
            k.quantization_bits = PyUnicode_InternFromString("quantization_bits");
            return k;
        }();
        return keys;
    }
};

inline py::object get_attr_checked(PyObject* obj, PyObject* key) {
    PyObject* raw = PyObject_GetAttr(obj, key);
    if (!raw) {
        throw py::error_already_set();
    }
    return py::reinterpret_steal<py::object>(raw);
}

template <std::size_t N>
inline void copy_vec_into(PyObject* obj, double* dst) {
    if (py::array_t<double>::check_(obj)) {
        auto arr = py::reinterpret_borrow<py::array_t<double>>(obj);
        if (arr.ndim() == 1 && arr.shape(0) == static_cast<py::ssize_t>(N)) {
            const py::ssize_t stride = arr.strides(0);
            const double* ptr = arr.data();
            if (stride == static_cast<py::ssize_t>(sizeof(double))) {
                std::memcpy(dst, ptr, N * sizeof(double));
                return;
            }
            const auto* base = reinterpret_cast<const char*>(ptr);
            for (std::size_t i = 0; i < N; ++i) {
                dst[i] = *reinterpret_cast<const double*>(
                    base + static_cast<py::ssize_t>(i) * stride
                );
            }
            return;
        }
    }

    auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(obj);
    if (!arr || arr.ndim() != 1 || arr.shape(0) != static_cast<py::ssize_t>(N)) {
        throw std::invalid_argument(
            "Expected 1D array of length " + std::to_string(N) + "."
        );
    }
    std::memcpy(dst, arr.data(), N * sizeof(double));
}

void read_state_variables(py::handle state_obj, std::array<double, 19>& out) {
    if (!state_obj || state_obj.is_none()) {
        out.fill(0.0);
        out[12] = 1.0;  // quaternion [0, 0, 0, 1]
        return;
    }
    const auto& k = StateAttrKeys::get();
    PyObject* p = state_obj.ptr();
    copy_vec_into<3>(get_attr_checked(p, k.position).ptr(), out.data() + 0);
    copy_vec_into<3>(get_attr_checked(p, k.velocity).ptr(), out.data() + 3);
    copy_vec_into<3>(get_attr_checked(p, k.acceleration).ptr(), out.data() + 6);
    copy_vec_into<4>(get_attr_checked(p, k.attitude).ptr(), out.data() + 9);
    copy_vec_into<3>(get_attr_checked(p, k.angular_velocity).ptr(), out.data() + 13);
    copy_vec_into<3>(get_attr_checked(p, k.angular_acceleration).ptr(), out.data() + 16);
}

std::array<double, 4> parse_scalar_or_vec(py::handle obj, std::size_t dim) {
    std::array<double, 4> out{0.0, 0.0, 0.0, 0.0};
    if (py::isinstance<py::float_>(obj) || py::isinstance<py::int_>(obj)) {
        const double v = obj.cast<double>();
        for (std::size_t i = 0; i < dim; ++i) {
            out[i] = v;
        }
        return out;
    }
    auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(obj);
    if (!arr) {
        throw std::invalid_argument("Expected scalar or numeric array for sensor error parameter.");
    }
    if (arr.ndim() == 0) {
        const double v = *arr.data();
        for (std::size_t i = 0; i < dim; ++i) {
            out[i] = v;
        }
        return out;
    }
    if (arr.ndim() == 1 && arr.shape(0) == 1) {
        const double v = arr.data()[0];
        for (std::size_t i = 0; i < dim; ++i) {
            out[i] = v;
        }
        return out;
    }
    if (arr.ndim() != 1 || arr.shape(0) != static_cast<py::ssize_t>(dim)) {
        throw std::invalid_argument(
            "Sensor error parameter must be scalar or 1D array of length " + std::to_string(dim) + "."
        );
    }
    const double* p = arr.data();
    for (std::size_t i = 0; i < dim; ++i) {
        out[i] = p[i];
    }
    return out;
}

py::array_t<double> make_vec_array(const double* data, std::size_t dim) {
    py::array_t<double> arr(static_cast<py::ssize_t>(dim));
    std::memcpy(arr.mutable_data(), data, dim * sizeof(double));
    return arr;
}

}  // namespace

AbsoluteSensorBank::AbsoluteSensorBank(std::uint64_t seed)
    : rng_(seed) {}

void AbsoluteSensorBank::set_seed(std::uint64_t seed) {
    rng_.seed(seed);
    normal_.reset();
}

std::size_t AbsoluteSensorBank::add_sensor(
    double sample_rate_sec,
    double last_measurement_time,
    const py::sequence& component_configs
) {
    if (component_configs.size() != static_cast<py::ssize_t>(kNumComponents)) {
        throw std::invalid_argument(
            "AbsoluteSensorBank requires exactly 12 component error configs."
        );
    }

    const auto& k = StateAttrKeys::get();
    AbsoluteSensorEntry entry;
    entry.sample_rate_sec = sample_rate_sec;
    entry.last_measurement_time = last_measurement_time;

    for (std::size_t c = 0; c < kNumComponents; ++c) {
        ComponentErrorModel& comp = entry.components[c];
        comp.dim = kStateDims[c % 6];

        py::object cfg_obj = component_configs[static_cast<py::ssize_t>(c)];
        if (cfg_obj.is_none()) {
            continue;
        }
        PyObject* cfg_ptr = cfg_obj.ptr();

        py::object bias_obj = get_attr_checked(cfg_ptr, k.bias);
        if (!bias_obj.is_none()) {
            comp.has_bias = true;
            comp.bias = parse_scalar_or_vec(bias_obj, comp.dim);
        }

        py::object noise_obj = get_attr_checked(cfg_ptr, k.noise_std);
        if (!noise_obj.is_none()) {
            comp.has_noise = true;
            comp.noise_std = parse_scalar_or_vec(noise_obj, comp.dim);
        }

        py::object rw_obj = get_attr_checked(cfg_ptr, k.random_walk_std);
        if (!rw_obj.is_none()) {
            comp.has_random_walk = true;
            comp.rw_std = parse_scalar_or_vec(rw_obj, comp.dim);
            comp.rw_bias.fill(0.0);
        }

        py::object sat_obj = get_attr_checked(cfg_ptr, k.saturation_limit);
        if (!sat_obj.is_none()) {
            comp.has_saturation = true;
            comp.sat_limit = parse_scalar_or_vec(sat_obj, comp.dim);
        }

        py::object qbits_obj = get_attr_checked(cfg_ptr, k.quantization_bits);
        if (!qbits_obj.is_none()) {
            if (!comp.has_saturation) {
                throw std::invalid_argument(
                    "Quantization requires a saturation_limit."
                );
            }
            const int bits = qbits_obj.cast<int>();
            bool any_inf = false;
            for (std::size_t j = 0; j < comp.dim; ++j) {
                if (std::isinf(comp.sat_limit[j])) {
                    any_inf = true;
                    break;
                }
            }
            if (!any_inf) {
                const double denom = std::pow(2.0, static_cast<double>(bits)) - 1.0;
                comp.has_quantization = true;
                for (std::size_t j = 0; j < comp.dim; ++j) {
                    comp.quant_step[j] = (2.0 * comp.sat_limit[j]) / denom;
                }
            }
        }
    }

    const std::size_t idx = sensors_.size();
    sensors_.push_back(std::move(entry));
    return idx;
}

void AbsoluteSensorBank::set_sample_rate_sec(std::size_t index, double sample_rate_sec) {
    if (index >= sensors_.size()) {
        throw std::out_of_range("Sensor index out of range.");
    }
    sensors_[index].sample_rate_sec = sample_rate_sec;
}

void AbsoluteSensorBank::set_last_measurement_time(std::size_t index, double last_measurement_time) {
    if (index >= sensors_.size()) {
        throw std::out_of_range("Sensor index out of range.");
    }
    sensors_[index].last_measurement_time = last_measurement_time;
}

double AbsoluteSensorBank::get_last_measurement_time(std::size_t index) const {
    if (index >= sensors_.size()) {
        throw std::out_of_range("Sensor index out of range.");
    }
    return sensors_[index].last_measurement_time;
}

std::uint64_t AbsoluteSensorBank::get_due_mask(
    std::int64_t tick,
    double dt_master,
    double t_now
) const {
    std::uint64_t mask = 0;
    const std::size_t n = std::min<std::size_t>(sensors_.size(), 64);
    for (std::size_t i = 0; i < n; ++i) {
        const auto& s = sensors_[i];
        const std::int64_t period = static_cast<std::int64_t>(s.sample_rate_sec / dt_master);
        if (period <= 0) {
            throw std::invalid_argument("Invalid sensor sample_rate_sec / dt_master ratio.");
        }
        if ((tick % period) == 0 && (t_now - s.last_measurement_time) >= s.sample_rate_sec) {
            mask |= (std::uint64_t{1} << i);
        }
    }
    return mask;
}

void AbsoluteSensorBank::apply_component_errors(
    ComponentErrorModel& comp,
    double* values,
    double sqrt_dt
) {
    const std::size_t dim = comp.dim;

    if (comp.has_bias) {
        for (std::size_t j = 0; j < dim; ++j) {
            values[j] += comp.bias[j];
        }
    }

    if (comp.has_noise) {
        for (std::size_t j = 0; j < dim; ++j) {
            const double std_j = comp.noise_std[j];
            if (std_j != 0.0) {
                values[j] += std_j * normal_(rng_);
            }
        }
    }

    if (comp.has_random_walk) {
        for (std::size_t j = 0; j < dim; ++j) {
            const double step_std = comp.rw_std[j] * sqrt_dt;
            if (step_std != 0.0) {
                comp.rw_bias[j] += step_std * normal_(rng_);
            }
            values[j] += comp.rw_bias[j];
        }
    }

    if (comp.has_saturation) {
        for (std::size_t j = 0; j < dim; ++j) {
            const double lim = comp.sat_limit[j];
            if (values[j] > lim) {
                values[j] = lim;
            } else if (values[j] < -lim) {
                values[j] = -lim;
            }
        }
    }

    if (comp.has_quantization) {
        for (std::size_t j = 0; j < dim; ++j) {
            const double step = comp.quant_step[j];
            values[j] = std::nearbyint(values[j] / step) * step;
        }
    }
}

py::tuple AbsoluteSensorBank::sample_entry(
    AbsoluteSensorEntry& entry,
    double t_now,
    double sqrt_dt,
    const std::array<double, 19>& sc_vals,
    const std::array<double, 19>& tgt_vals
) {
    std::array<double, 19> sc_out = sc_vals;
    std::array<double, 19> tgt_out = tgt_vals;

    for (std::size_t c = 0; c < 6; ++c) {
        apply_component_errors(
            entry.components[c],
            sc_out.data() + kStateOffsets[c],
            sqrt_dt
        );
    }
    for (std::size_t c = 0; c < 6; ++c) {
        apply_component_errors(
            entry.components[6 + c],
            tgt_out.data() + kStateOffsets[c],
            sqrt_dt
        );
    }

    entry.last_measurement_time = t_now;

    py::tuple sc_tuple = py::make_tuple(
        make_vec_array(sc_out.data() + 0, 3),
        make_vec_array(sc_out.data() + 3, 3),
        make_vec_array(sc_out.data() + 6, 3),
        make_vec_array(sc_out.data() + 9, 4),
        make_vec_array(sc_out.data() + 13, 3),
        make_vec_array(sc_out.data() + 16, 3)
    );

    py::tuple tgt_tuple = py::make_tuple(
        make_vec_array(tgt_out.data() + 0, 3),
        make_vec_array(tgt_out.data() + 3, 3),
        make_vec_array(tgt_out.data() + 6, 3),
        make_vec_array(tgt_out.data() + 9, 4),
        make_vec_array(tgt_out.data() + 13, 3),
        make_vec_array(tgt_out.data() + 16, 3)
    );

    return py::make_tuple(std::move(sc_tuple), std::move(tgt_tuple));
}

py::list AbsoluteSensorBank::sample_due(
    std::uint64_t due_mask,
    double t_now,
    double dt_prop,
    py::handle sc_true_state,
    py::handle target_true_state
) {
    py::list results;
    if (due_mask == 0) {
        return results;
    }

    std::array<double, 19> sc_vals{};
    std::array<double, 19> tgt_vals{};
    read_state_variables(sc_true_state, sc_vals);
    read_state_variables(target_true_state, tgt_vals);

    const double sqrt_dt = dt_prop > 0.0 ? std::sqrt(dt_prop) : 0.0;
    const std::size_t n = std::min<std::size_t>(sensors_.size(), 64);

    for (std::size_t i = 0; i < n; ++i) {
        if ((due_mask & (std::uint64_t{1} << i)) != 0) {
            py::tuple meas = sample_entry(sensors_[i], t_now, sqrt_dt, sc_vals, tgt_vals);
            results.append(py::make_tuple(static_cast<py::ssize_t>(i), std::move(meas)));
        }
    }
    return results;
}

py::tuple AbsoluteSensorBank::sample_single(
    std::size_t index,
    double t_now,
    double dt_prop,
    py::handle sc_true_state,
    py::handle target_true_state
) {
    if (index >= sensors_.size()) {
        throw std::out_of_range("Sensor index out of range.");
    }
    std::array<double, 19> sc_vals{};
    std::array<double, 19> tgt_vals{};
    read_state_variables(sc_true_state, sc_vals);
    read_state_variables(target_true_state, tgt_vals);
    const double sqrt_dt = dt_prop > 0.0 ? std::sqrt(dt_prop) : 0.0;
    return sample_entry(sensors_[index], t_now, sqrt_dt, sc_vals, tgt_vals);
}

void bind_sensors(py::module_& m) {
    py::class_<AbsoluteSensorBank>(m, "AbsoluteSensorBank")
        .def(py::init<std::uint64_t>(), py::arg("seed") = 42)
        .def(
            "add_sensor",
            &AbsoluteSensorBank::add_sensor,
            py::arg("sample_rate_sec"),
            py::arg("last_measurement_time"),
            py::arg("component_configs")
        )
        .def("size", &AbsoluteSensorBank::size)
        .def("set_seed", &AbsoluteSensorBank::set_seed, py::arg("seed"))
        .def("set_sample_rate_sec", &AbsoluteSensorBank::set_sample_rate_sec, py::arg("index"), py::arg("sample_rate_sec"))
        .def("set_last_measurement_time", &AbsoluteSensorBank::set_last_measurement_time, py::arg("index"), py::arg("last_measurement_time"))
        .def("get_last_measurement_time", &AbsoluteSensorBank::get_last_measurement_time, py::arg("index"))
        .def(
            "get_due_mask",
            &AbsoluteSensorBank::get_due_mask,
            py::arg("tick"),
            py::arg("dt_master"),
            py::arg("t_now")
        )
        .def(
            "sample_due",
            &AbsoluteSensorBank::sample_due,
            py::arg("due_mask"),
            py::arg("t_now"),
            py::arg("dt_prop"),
            py::arg("sc_true_state"),
            py::arg("target_true_state") = py::none()
        )
        .def(
            "sample_single",
            &AbsoluteSensorBank::sample_single,
            py::arg("index"),
            py::arg("t_now"),
            py::arg("dt_prop"),
            py::arg("sc_true_state"),
            py::arg("target_true_state") = py::none()
        );
}

}  // namespace argos::sensors
