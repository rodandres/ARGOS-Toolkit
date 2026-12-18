#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "actuators/rcs_bank.hpp"
#include "gnc/gnc_bindings.hpp"
#include "history/history_buffer.hpp"
#include "mission/mission_bindings.hpp"
#include "propagators/propagator.hpp"
#include "sensors/absolute_sensor_bank.hpp"
#include "solvers/rk45.hpp"

#include <array>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;


namespace {


argos::State numpy_to_state(
    const py::array_t<double>& array
)
{
    auto buffer = array.request();

    if (buffer.ndim != 1) {
        throw std::invalid_argument(
            "State must be a one-dimensional NumPy array."
        );
    }

    const auto* data =
        static_cast<const double*>(buffer.ptr);

    return argos::State(
        data,
        data + buffer.shape[0]
    );
}


argos::Vector3 numpy_to_vector3(
    const py::array_t<double>& array
)
{
    auto buffer = array.request();

    if (buffer.ndim != 1 || buffer.shape[0] != 3) {
        throw std::invalid_argument(
            "Vector3 input must be a one-dimensional NumPy array "
            "with exactly 3 elements."
        );
    }

    const py::ssize_t stride = buffer.strides[0];
    if (stride == static_cast<py::ssize_t>(sizeof(double))) {
        const auto* data =
            static_cast<const double*>(buffer.ptr);
        return {
            data[0],
            data[1],
            data[2]
        };
    }

    const auto* base = static_cast<const char*>(buffer.ptr);
    return {
        *reinterpret_cast<const double*>(base),
        *reinterpret_cast<const double*>(base + stride),
        *reinterpret_cast<const double*>(base + 2 * stride)
    };
}

py::array_t<double> vector3_to_numpy(
    const argos::Vector3& vec
)
{
    py::array_t<double> result(3);
    auto* data = result.mutable_data();
    data[0] = vec[0];
    data[1] = vec[1];
    data[2] = vec[2];
    return result;
}

std::size_t to_nonnegative_index(
    py::ssize_t index,
    const char* name
)
{
    if (index < 0) {
        throw std::out_of_range(
            std::string(name) + " out of range: " + std::to_string(index)
        );
    }
    return static_cast<std::size_t>(index);
}

struct Vector3OutputView {
    double* ptr = nullptr;
    py::ssize_t stride = 0;
};

Vector3OutputView validate_writable_vector3(
    py::array_t<double>& array,
    const char* name
)
{
    if (array.ndim() != 1 || array.shape(0) != 3) {
        throw std::invalid_argument(
            std::string(name)
            + " must be a one-dimensional NumPy array with exactly 3 elements."
        );
    }

    if (!array.writeable()) {
        throw std::invalid_argument(
            std::string(name) + " array must be writable."
        );
    }

    if (array.itemsize() != static_cast<py::ssize_t>(sizeof(double))) {
        throw std::invalid_argument(
            std::string(name) + " array must have float64 elements."
        );
    }

    return {
        array.mutable_data(),
        array.strides(0)
    };
}

void write_vector3(
    const Vector3OutputView& view,
    const argos::Vector3& value
) noexcept
{
    if (view.stride == static_cast<py::ssize_t>(sizeof(double))) {
        view.ptr[0] = value[0];
        view.ptr[1] = value[1];
        view.ptr[2] = value[2];
        return;
    }

    auto* base = reinterpret_cast<char*>(view.ptr);
    *reinterpret_cast<double*>(base) = value[0];
    *reinterpret_cast<double*>(base + view.stride) = value[1];
    *reinterpret_cast<double*>(base + 2 * view.stride) = value[2];
}

argos::Vector3 read_vector3_view(
    const Vector3OutputView& view
) noexcept
{
    if (view.stride == static_cast<py::ssize_t>(sizeof(double))) {
        return {view.ptr[0], view.ptr[1], view.ptr[2]};
    }

    const auto* base = reinterpret_cast<const char*>(view.ptr);
    return {
        *reinterpret_cast<const double*>(base),
        *reinterpret_cast<const double*>(base + view.stride),
        *reinterpret_cast<const double*>(base + 2 * view.stride)
    };
}

struct Vector4OutputView {
    double* ptr = nullptr;
    py::ssize_t stride = 0;
};

Vector4OutputView validate_writable_vector4(
    py::array_t<double>& array,
    const char* name
)
{
    if (array.ndim() != 1 || array.shape(0) != 4) {
        throw std::invalid_argument(
            std::string(name)
            + " must be a one-dimensional NumPy array with exactly 4 elements."
        );
    }

    if (!array.writeable()) {
        throw std::invalid_argument(
            std::string(name) + " array must be writable."
        );
    }

    if (array.itemsize() != static_cast<py::ssize_t>(sizeof(double))) {
        throw std::invalid_argument(
            std::string(name) + " array must have float64 elements."
        );
    }

    return {
        array.mutable_data(),
        array.strides(0)
    };
}

argos::Vector4 read_vector4_view(
    const Vector4OutputView& view
) noexcept
{
    if (view.stride == static_cast<py::ssize_t>(sizeof(double))) {
        return {view.ptr[0], view.ptr[1], view.ptr[2], view.ptr[3]};
    }

    const auto* base = reinterpret_cast<const char*>(view.ptr);
    return {
        *reinterpret_cast<const double*>(base),
        *reinterpret_cast<const double*>(base + view.stride),
        *reinterpret_cast<const double*>(base + 2 * view.stride),
        *reinterpret_cast<const double*>(base + 3 * view.stride)
    };
}

void write_vector4(
    const Vector4OutputView& view,
    const argos::Vector4& value
) noexcept
{
    if (view.stride == static_cast<py::ssize_t>(sizeof(double))) {
        view.ptr[0] = value[0];
        view.ptr[1] = value[1];
        view.ptr[2] = value[2];
        view.ptr[3] = value[3];
        return;
    }

    auto* base = reinterpret_cast<char*>(view.ptr);
    *reinterpret_cast<double*>(base) = value[0];
    *reinterpret_cast<double*>(base + view.stride) = value[1];
    *reinterpret_cast<double*>(base + 2 * view.stride) = value[2];
    *reinterpret_cast<double*>(base + 3 * view.stride) = value[3];
}

argos::Vector3 read_vector3_fast(
    const py::array_t<double>& array,
    const char* name
)
{
    if (array.ndim() != 1 || array.shape(0) != 3) {
        throw std::invalid_argument(
            std::string(name)
            + " must be a one-dimensional NumPy array with exactly 3 elements."
        );
    }

    const py::ssize_t stride = array.strides(0);
    const double* ptr = array.data();
    if (stride == static_cast<py::ssize_t>(sizeof(double))) {
        return {ptr[0], ptr[1], ptr[2]};
    }

    const auto* base = reinterpret_cast<const char*>(ptr);
    return {
        *reinterpret_cast<const double*>(base),
        *reinterpret_cast<const double*>(base + stride),
        *reinterpret_cast<const double*>(base + 2 * stride)
    };
}

struct PropAttrKeys {
    PyObject* position = nullptr;
    PyObject* velocity = nullptr;
    PyObject* acceleration = nullptr;
    PyObject* attitude = nullptr;
    PyObject* angular_velocity = nullptr;
    PyObject* angular_acceleration = nullptr;
    PyObject* transform_vector = nullptr;

    static const PropAttrKeys& get() {
        static PropAttrKeys keys = []() {
            PropAttrKeys k;
            k.position = PyUnicode_InternFromString("position");
            k.velocity = PyUnicode_InternFromString("velocity");
            k.acceleration = PyUnicode_InternFromString("acceleration");
            k.attitude = PyUnicode_InternFromString("attitude");
            k.angular_velocity = PyUnicode_InternFromString("angular_velocity");
            k.angular_acceleration = PyUnicode_InternFromString("angular_acceleration");
            k.transform_vector = PyUnicode_InternFromString("transform_vector");
            return k;
        }();
        return keys;
    }
};

inline py::object get_prop_attr(PyObject* obj, PyObject* key) {
    PyObject* raw = PyObject_GetAttr(obj, key);
    if (!raw) {
        throw py::error_already_set();
    }
    return py::reinterpret_steal<py::object>(raw);
}

inline argos::Vector3 read_py_vec3_any(PyObject* obj, const char* name) {
    if (py::array_t<double>::check_(obj)) {
        auto arr = py::reinterpret_borrow<py::array_t<double>>(obj);
        if (arr.ndim() == 1 && arr.shape(0) == 3) {
            const py::ssize_t stride = arr.strides(0);
            const double* ptr = arr.data();
            if (stride == static_cast<py::ssize_t>(sizeof(double))) {
                return {ptr[0], ptr[1], ptr[2]};
            }
            const auto* base = reinterpret_cast<const char*>(ptr);
            return {
                *reinterpret_cast<const double*>(base),
                *reinterpret_cast<const double*>(base + stride),
                *reinterpret_cast<const double*>(base + 2 * stride)
            };
        }
    }
    auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(obj);
    if (!arr || arr.ndim() != 1 || arr.shape(0) != 3) {
        throw std::invalid_argument(std::string(name) + " must be a 1D array of length 3.");
    }
    const double* p = arr.data();
    return {p[0], p[1], p[2]};
}

inline argos::Vector4 read_py_vec4_any(PyObject* obj, const char* name) {
    if (py::array_t<double>::check_(obj)) {
        auto arr = py::reinterpret_borrow<py::array_t<double>>(obj);
        if (arr.ndim() == 1 && arr.shape(0) == 4) {
            const py::ssize_t stride = arr.strides(0);
            const double* ptr = arr.data();
            if (stride == static_cast<py::ssize_t>(sizeof(double))) {
                return {ptr[0], ptr[1], ptr[2], ptr[3]};
            }
            const auto* base = reinterpret_cast<const char*>(ptr);
            return {
                *reinterpret_cast<const double*>(base),
                *reinterpret_cast<const double*>(base + stride),
                *reinterpret_cast<const double*>(base + 2 * stride),
                *reinterpret_cast<const double*>(base + 3 * stride)
            };
        }
    }
    auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(obj);
    if (!arr || arr.ndim() != 1 || arr.shape(0) != 4) {
        throw std::invalid_argument(std::string(name) + " must be a 1D array of length 4.");
    }
    const double* p = arr.data();
    return {p[0], p[1], p[2], p[3]};
}

inline void write_cow_vec3(
    PyObject* parent,
    PyObject* key,
    py::object& current_attr,
    const argos::Vector3& value
) {
    PyObject* ptr_obj = current_attr.ptr();
    if (Py_REFCNT(ptr_obj) == 2 && py::array_t<double>::check_(ptr_obj)) {
        auto arr = py::reinterpret_borrow<py::array_t<double>>(ptr_obj);
        if (
            arr.writeable()
            && arr.ndim() == 1
            && arr.shape(0) == 3
            && arr.strides(0) == static_cast<py::ssize_t>(sizeof(double))
        ) {
            double* dst = arr.mutable_data();
            dst[0] = value[0];
            dst[1] = value[1];
            dst[2] = value[2];
            return;
        }
    }
    py::array_t<double> fresh(3);
    double* dst = fresh.mutable_data();
    dst[0] = value[0];
    dst[1] = value[1];
    dst[2] = value[2];
    if (PyObject_SetAttr(parent, key, fresh.ptr()) != 0) {
        throw py::error_already_set();
    }
}

inline void write_cow_vec4(
    PyObject* parent,
    PyObject* key,
    py::object& current_attr,
    const argos::Vector4& value
) {
    PyObject* ptr_obj = current_attr.ptr();
    if (Py_REFCNT(ptr_obj) == 2 && py::array_t<double>::check_(ptr_obj)) {
        auto arr = py::reinterpret_borrow<py::array_t<double>>(ptr_obj);
        if (
            arr.writeable()
            && arr.ndim() == 1
            && arr.shape(0) == 4
            && arr.strides(0) == static_cast<py::ssize_t>(sizeof(double))
        ) {
            double* dst = arr.mutable_data();
            dst[0] = value[0];
            dst[1] = value[1];
            dst[2] = value[2];
            dst[3] = value[3];
            return;
        }
    }
    py::array_t<double> fresh(4);
    double* dst = fresh.mutable_data();
    dst[0] = value[0];
    dst[1] = value[1];
    dst[2] = value[2];
    dst[3] = value[3];
    if (PyObject_SetAttr(parent, key, fresh.ptr()) != 0) {
        throw py::error_already_set();
    }
}

argos::Matrix3 read_matrix3_fast(
    const py::array_t<double>& array,
    const char* name
)
{
    if (array.ndim() != 2 || array.shape(0) != 3 || array.shape(1) != 3) {
        throw std::invalid_argument(
            std::string(name)
            + " must be a two-dimensional NumPy array with shape (3, 3)."
        );
    }

    const py::ssize_t s0 = array.strides(0);
    const py::ssize_t s1 = array.strides(1);
    const double* ptr = array.data();

    if (
        s1 == static_cast<py::ssize_t>(sizeof(double))
        && s0 == static_cast<py::ssize_t>(3 * sizeof(double))
    ) {
        return {{
            {ptr[0], ptr[1], ptr[2]},
            {ptr[3], ptr[4], ptr[5]},
            {ptr[6], ptr[7], ptr[8]}
        }};
    }

    const auto* base = reinterpret_cast<const char*>(ptr);
    argos::Matrix3 mat{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            mat[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] =
                *reinterpret_cast<const double*>(base + i * s0 + j * s1);
        }
    }
    return mat;
}

argos::Matrix3 numpy_to_matrix3(
    const py::array_t<double>& array
)
{
    auto buffer = array.request();

    if (
        buffer.ndim != 2
        || buffer.shape[0] != 3
        || buffer.shape[1] != 3
    ) {
        throw std::invalid_argument(
            "Matrix3 input must be a two-dimensional NumPy array "
            "with shape (3, 3)."
        );
    }

    const auto* data =
        static_cast<const double*>(buffer.ptr);

    return {{
        {data[0], data[1], data[2]},
        {data[3], data[4], data[5]},
        {data[6], data[7], data[8]}
    }};
}

py::array_t<double> vector_to_numpy(
    const std::vector<double>& values
)
{
    py::array_t<double> result(
        py::array::ShapeContainer{
            static_cast<py::ssize_t>(values.size())
        }
    );

    auto mutable_buffer = result.mutable_unchecked<1>();

    for (py::ssize_t i = 0; i < mutable_buffer.shape(0); ++i) {
        mutable_buffer(i) = values[static_cast<std::size_t>(i)];
    }

    return result;
}


py::array_t<double> state_to_numpy(
    const argos::State& state
)
{
    return vector_to_numpy(state);
}


py::list events_to_python(
    const std::vector<std::vector<double>>& events
)
{
    py::list result;

    for (const auto& event : events) {
        result.append(vector_to_numpy(event));
    }

    return result;
}


py::list state_events_to_python(
    const std::vector<std::vector<std::vector<double>>>& events
)
{
    py::list result;

    for (const auto& event_group : events) {

        py::list group;

        for (const auto& state : event_group) {
            group.append(state_to_numpy(state));
        }

        result.append(group);
    }

    return result;
}


py::array_t<double> history_to_numpy(
    const std::vector<argos::State>& history
)
{
    if (history.empty()) {
        return py::array_t<double>(
            py::array::ShapeContainer{
                static_cast<py::ssize_t>(0),
                static_cast<py::ssize_t>(0)
            }
        );
    }

    const std::size_t n_times =
        history.size();

    const std::size_t n_states =
        history.front().size();

    py::array_t<double> result(
        py::array::ShapeContainer{
            static_cast<py::ssize_t>(n_states),
            static_cast<py::ssize_t>(n_times)
        }
    );

    auto mutable_buffer = result.mutable_unchecked<2>();

    for (std::size_t i = 0; i < n_times; ++i) {

        if (history[i].size() != n_states) {
            throw std::runtime_error(
                "Inconsistent state dimensions in RK45 history."
            );
        }

        for (std::size_t j = 0; j < n_states; ++j) {
            mutable_buffer(
                static_cast<py::ssize_t>(j),
                static_cast<py::ssize_t>(i)
            ) = history[i][j];
        }
    }

    return result;
}


py::dict rk45_result_to_python(
    const argos::RK45Result& result
)
{
    py::dict output;

    // -------------------------------------------------------------------------
    // Time history
    // -------------------------------------------------------------------------

    output["t"] =
        vector_to_numpy(result.t);


    // -------------------------------------------------------------------------
    // State history
    //
    // C++ stores:
    //
    //     y = [state(t0), state(t1), ...]
    //
    // Python scipy-style OdeResult expects:
    //
    //     y.shape == (n_states, n_times)
    // -------------------------------------------------------------------------

    output["y"] =
        history_to_numpy(result.y);


    // -------------------------------------------------------------------------
    // Final state
    // -------------------------------------------------------------------------

    output["state"] =
        state_to_numpy(result.state);


    // -------------------------------------------------------------------------
    // Solver status
    // -------------------------------------------------------------------------

    output["success"] =
        result.success;

    output["status"] =
        result.status;

    output["message"] =
        result.message;


    // -------------------------------------------------------------------------
    // Solver statistics
    // -------------------------------------------------------------------------

    output["nfev"] =
        result.nfev;

    output["njev"] =
        result.njev;

    output["nlu"] =
        result.nlu;


    // -------------------------------------------------------------------------
    // Events
    // -------------------------------------------------------------------------

    output["t_events"] =
        events_to_python(result.t_events);

    output["y_events"] =
        state_events_to_python(result.y_events);


    // -------------------------------------------------------------------------
    // Native RK45 statistics
    // -------------------------------------------------------------------------

    output["accepted_steps"] =
        result.accepted_steps;

    output["rejected_steps"] =
        result.rejected_steps;


    return output;
}


}  // namespace


PYBIND11_MODULE(_cpp, m)
{
    m.doc() =
        "ARGOS native C++ simulation backend";

    m.def(
        "propagate_translational",
        [](
            py::array_t<double> state,
            double t0,
            double tf,
            double mass,
            py::array_t<double> applied_force,
            py::array_t<double> disturbance_force,
            const std::string& dynamics_model,
            const std::string& orbital_model,
            double mu,
            double length_factor,
            double time_factor,
            double h0,
            double h_min,
            double h_max,
            double rtol,
            double atol,
            bool adaptive,
            std::size_t max_iter,
            bool verbose
        )
        {        
            // ------------------------------------------------------------
            // Convert Python types to C++ types
            // ------------------------------------------------------------

            argos::State cpp_state =
                numpy_to_state(state);

            argos::Vector3 cpp_applied_force =
                numpy_to_vector3(applied_force);

            argos::Vector3 cpp_disturbance_force =
                numpy_to_vector3(disturbance_force);

            // ------------------------------------------------------------
            // Configure RK45
            // ------------------------------------------------------------

            argos::RK45Options options;

            options.h0 = h0;
            options.h_min = h_min;
            options.h_max = h_max;
            options.rtol = rtol;
            options.atol = atol;
            options.adaptive = adaptive;
            options.max_iter = max_iter;
            options.verbose = verbose;

            // ------------------------------------------------------------
            // Run C++ translational propagation
            // ------------------------------------------------------------

            const auto result =
                argos::propagate_translational(
                    cpp_state,
                    t0,
                    tf,
                    mass,
                    cpp_applied_force,
                    cpp_disturbance_force,
                    dynamics_model,
                    orbital_model,
                    mu,
                    length_factor,
                    time_factor,
                    options
                );        

            // ------------------------------------------------------------
            // Convert result back to Python
            // ------------------------------------------------------------

            return rk45_result_to_python(result);
        },

        // ------------------------------------------------------------
        // Python argument names
        // ------------------------------------------------------------

        py::arg("state"),
        py::arg("t0"),
        py::arg("tf"),
        py::arg("mass"),
        py::arg("applied_force"),
        py::arg("disturbance_force"),
        py::arg("dynamics_model"),
        py::arg("orbital_model"),
        py::arg("mu"),
        py::arg("length_factor"),
        py::arg("time_factor"),
        py::arg("h0"),
        py::arg("h_min"),
        py::arg("h_max"),
        py::arg("rtol"),
        py::arg("atol"),
        py::arg("adaptive"),
        py::arg("max_iter"),
        py::arg("verbose")
    );    

    m.def(
        "propagate_rotational",
        [](
            py::array_t<double> state,
            double t0,
            double tf,
            py::array_t<double> inertia_matrix,
            py::array_t<double> inverse_inertia_matrix,
            py::array_t<double> applied_torque,
            py::array_t<double> disturbance_torque,
            const std::string& dynamics_model,
            double h0,
            double h_min,
            double h_max,
            double rtol,
            double atol,
            bool adaptive,
            std::size_t max_iter,
            bool verbose
        )
        {
            // ------------------------------------------------------------
            // Convert Python types to C++ types
            // ------------------------------------------------------------

            argos::State cpp_state =
                numpy_to_state(state);

            argos::Matrix3 cpp_inertia_matrix =
                numpy_to_matrix3(inertia_matrix);

            argos::Matrix3 cpp_inverse_inertia_matrix =
                numpy_to_matrix3(inverse_inertia_matrix);

            argos::Vector3 cpp_applied_torque =
                numpy_to_vector3(applied_torque);

            argos::Vector3 cpp_disturbance_torque =
                numpy_to_vector3(disturbance_torque);

            // ------------------------------------------------------------
            // Configure RK45
            // ------------------------------------------------------------

            argos::RK45Options options;

            options.h0 = h0;
            options.h_min = h_min;
            options.h_max = h_max;
            options.rtol = rtol;
            options.atol = atol;
            options.adaptive = adaptive;
            options.max_iter = max_iter;
            options.verbose = verbose;

            // ------------------------------------------------------------
            // Run C++ rotational propagation
            // ------------------------------------------------------------

            const auto result =
                argos::propagate_rotational(
                    cpp_state,
                    t0,
                    tf,
                    cpp_inertia_matrix,
                    cpp_inverse_inertia_matrix,
                    cpp_applied_torque,
                    cpp_disturbance_torque,
                    dynamics_model,
                    options
                );

            // ------------------------------------------------------------
            // Convert result back to Python
            // ------------------------------------------------------------

            return rk45_result_to_python(result);
        },

        // ------------------------------------------------------------
        // Python argument names
        // ------------------------------------------------------------

        py::arg("state"),
        py::arg("t0"),
        py::arg("tf"),
        py::arg("inertia_matrix"),
        py::arg("inverse_inertia_matrix"),
        py::arg("applied_torque"),
        py::arg("disturbance_torque"),
        py::arg("dynamics_model"),
        py::arg("h0"),
        py::arg("h_min"),
        py::arg("h_max"),
        py::arg("rtol"),
        py::arg("atol"),
        py::arg("adaptive"),
        py::arg("max_iter"),
        py::arg("verbose")
    );

    m.def(
        "evaluate_translational_dynamics",
        [](
            py::array_t<double> state,
            double t,
            double mass,
            py::array_t<double> applied_force,
            py::array_t<double> disturbance_force,
            const std::string& dynamics_model,
            const std::string& orbital_model,
            double mu,
            double length_factor,
            double time_factor
        )
        {
            argos::State cpp_state = numpy_to_state(state);
            argos::Vector3 cpp_applied_force =
                numpy_to_vector3(applied_force);
            argos::Vector3 cpp_disturbance_force =
                numpy_to_vector3(disturbance_force);

            argos::State derivative =
                argos::evaluate_translational_dynamics(
                    cpp_state,
                    t,
                    mass,
                    cpp_applied_force,
                    cpp_disturbance_force,
                    dynamics_model,
                    orbital_model,
                    mu,
                    length_factor,
                    time_factor
                );

            return state_to_numpy(derivative);
        },
        py::arg("state"),
        py::arg("t"),
        py::arg("mass"),
        py::arg("applied_force"),
        py::arg("disturbance_force"),
        py::arg("dynamics_model"),
        py::arg("orbital_model"),
        py::arg("mu"),
        py::arg("length_factor"),
        py::arg("time_factor")
    );

    m.def(
        "evaluate_rotational_dynamics",
        [](
            py::array_t<double> state,
            double t,
            py::array_t<double> inertia_matrix,
            py::array_t<double> inverse_inertia_matrix,
            py::array_t<double> applied_torque,
            py::array_t<double> disturbance_torque,
            const std::string& dynamics_model
        )
        {
            argos::State cpp_state =
                numpy_to_state(state);

            argos::Matrix3 cpp_inertia_matrix =
                numpy_to_matrix3(inertia_matrix);

            argos::Matrix3 cpp_inverse_inertia_matrix =
                numpy_to_matrix3(inverse_inertia_matrix);

            argos::Vector3 cpp_applied_torque =
                numpy_to_vector3(applied_torque);

            argos::Vector3 cpp_disturbance_torque =
                numpy_to_vector3(disturbance_torque);

            argos::State derivative =
                argos::evaluate_rotational_dynamics(
                    cpp_state,
                    t,
                    cpp_inertia_matrix,
                    cpp_inverse_inertia_matrix,
                    cpp_applied_torque,
                    cpp_disturbance_torque,
                    dynamics_model
                );

            return state_to_numpy(derivative);
        },

        py::arg("state"),
        py::arg("t"),
        py::arg("inertia_matrix"),
        py::arg("inverse_inertia_matrix"),
        py::arg("applied_torque"),
        py::arg("disturbance_torque"),
        py::arg("dynamics_model")
    );

    py::class_<argos::RCSThrusterBank>(m, "RCSThrusterBank")
        .def(py::init<>())
        .def(
            "add_thruster",
            [](
                argos::RCSThrusterBank& self,
                const py::array_t<double>& nominal_force,
                const py::array_t<double>& nominal_torque,
                int command_mode
            ) {
                return self.add_thruster(
                    numpy_to_vector3(nominal_force),
                    numpy_to_vector3(nominal_torque),
                    command_mode
                );
            },
            py::arg("nominal_force"),
            py::arg("nominal_torque"),
            py::arg("command_mode")
        )
        .def("size", &argos::RCSThrusterBank::size)
        .def(
            "set_command",
            [](
                argos::RCSThrusterBank& self,
                py::ssize_t index,
                double on_time,
                bool command_active
            ) {
                self.set_command(
                    to_nonnegative_index(index, "Thruster index"),
                    on_time,
                    command_active
                );
            },
            py::arg("index"),
            py::arg("on_time"),
            py::arg("command_active")
        )
        .def(
            "set_command_time",
            [](
                argos::RCSThrusterBank& self,
                py::ssize_t index,
                std::optional<double> command_time
            ) {
                self.set_command_time(
                    to_nonnegative_index(index, "Thruster index"),
                    command_time
                );
            },
            py::arg("index"),
            py::arg("command_time")
        )
        .def(
            "get_command_time",
            [](
                const argos::RCSThrusterBank& self,
                py::ssize_t index
            ) {
                return self.get_command_time(
                    to_nonnegative_index(index, "Thruster index")
                );
            },
            py::arg("index")
        )
        .def(
            "set_use_python_faults",
            [](
                argos::RCSThrusterBank& self,
                py::ssize_t index,
                bool use_python
            ) {
                self.set_use_python_faults(
                    to_nonnegative_index(index, "Thruster index"),
                    use_python
                );
            },
            py::arg("index"),
            py::arg("use_python")
        )
        .def(
            "clear_faults",
            [](argos::RCSThrusterBank& self, py::ssize_t index) {
                self.clear_faults(
                    to_nonnegative_index(index, "Thruster index")
                );
            },
            py::arg("index")
        )
        .def(
            "add_complete_loss_fault",
            [](
                argos::RCSThrusterBank& self,
                py::ssize_t index,
                bool active
            ) {
                return self.add_complete_loss_fault(
                    to_nonnegative_index(index, "Thruster index"),
                    active
                );
            },
            py::arg("index"),
            py::arg("active")
        )
        .def(
            "add_partial_loss_fault",
            [](
                argos::RCSThrusterBank& self,
                py::ssize_t index,
                double loss_factor,
                bool active
            ) {
                return self.add_partial_loss_fault(
                    to_nonnegative_index(index, "Thruster index"),
                    loss_factor,
                    active
                );
            },
            py::arg("index"),
            py::arg("loss_factor"),
            py::arg("active")
        )
        .def(
            "add_stuck_fault",
            [](
                argos::RCSThrusterBank& self,
                py::ssize_t index,
                bool stuck_on,
                bool force_stuck,
                bool torque_stuck,
                bool active,
                const std::optional<py::array_t<double>>& last_valid_force,
                const std::optional<py::array_t<double>>& last_valid_torque
            ) {
                const std::size_t idx =
                    to_nonnegative_index(index, "Thruster index");

                std::optional<argos::Vector3> cpp_force;
                if (last_valid_force.has_value()) {
                    cpp_force = numpy_to_vector3(*last_valid_force);
                }

                std::optional<argos::Vector3> cpp_torque;
                if (last_valid_torque.has_value()) {
                    cpp_torque = numpy_to_vector3(*last_valid_torque);
                }

                return self.add_stuck_fault(
                    idx,
                    stuck_on,
                    force_stuck,
                    torque_stuck,
                    active,
                    cpp_force,
                    cpp_torque
                );
            },
            py::arg("index"),
            py::arg("stuck_on"),
            py::arg("force_stuck"),
            py::arg("torque_stuck"),
            py::arg("active"),
            py::arg("last_valid_force") = py::none(),
            py::arg("last_valid_torque") = py::none()
        )
        .def(
            "set_fault_active",
            [](
                argos::RCSThrusterBank& self,
                py::ssize_t index,
                py::ssize_t fault_idx,
                bool active
            ) {
                self.set_fault_active(
                    to_nonnegative_index(index, "Thruster index"),
                    to_nonnegative_index(fault_idx, "Fault index"),
                    active
                );
            },
            py::arg("index"),
            py::arg("fault_idx"),
            py::arg("active")
        )
        .def(
            "update_single",
            [](
                argos::RCSThrusterBank& self,
                py::ssize_t index,
                double local_time
            ) {
                self.update_single(
                    to_nonnegative_index(index, "Thruster index"),
                    local_time
                );
            },
            py::arg("index"),
            py::arg("local_time")
        )
        .def(
            "update_and_sum_into",
            [](
                argos::RCSThrusterBank& self,
                double local_time,
                py::array_t<double> out_force,
                py::array_t<double> out_torque
            ) {
                const Vector3OutputView force_view =
                    validate_writable_vector3(out_force, "out_force");
                const Vector3OutputView torque_view =
                    validate_writable_vector3(out_torque, "out_torque");

                const auto [total_force, total_torque] =
                    self.update_and_sum(local_time);

                write_vector3(force_view, total_force);
                write_vector3(torque_view, total_torque);
            },
            py::arg("local_time"),
            py::arg("out_force").noconvert(),
            py::arg("out_torque").noconvert()
        )
        .def(
            "update_and_sum",
            [](argos::RCSThrusterBank& self, double local_time) {
                const auto [total_force, total_torque] =
                    self.update_and_sum(local_time);
                return py::make_tuple(
                    vector3_to_numpy(total_force),
                    vector3_to_numpy(total_torque)
                );
            },
            py::arg("local_time")
        )
        .def(
            "get_raw_output",
            [](const argos::RCSThrusterBank& self, py::ssize_t index) {
                const auto [raw_force, raw_torque] = self.get_raw_output(
                    to_nonnegative_index(index, "Thruster index")
                );
                return py::make_tuple(
                    vector3_to_numpy(raw_force),
                    vector3_to_numpy(raw_torque)
                );
            },
            py::arg("index")
        )
        .def(
            "get_output",
            [](const argos::RCSThrusterBank& self, py::ssize_t index) {
                const auto [out_force, out_torque] = self.get_output(
                    to_nonnegative_index(index, "Thruster index")
                );
                return py::make_tuple(
                    vector3_to_numpy(out_force),
                    vector3_to_numpy(out_torque)
                );
            },
            py::arg("index")
        )
        .def(
            "get_fault_stuck_state",
            [](
                const argos::RCSThrusterBank& self,
                py::ssize_t index,
                py::ssize_t fault_idx
            ) {
                const auto [force_state, torque_state] =
                    self.get_fault_stuck_state(
                        to_nonnegative_index(index, "Thruster index"),
                        to_nonnegative_index(fault_idx, "Fault index")
                    );

                py::object py_force = force_state.has_value()
                    ? py::object(vector3_to_numpy(*force_state))
                    : py::none();
                py::object py_torque = torque_state.has_value()
                    ? py::object(vector3_to_numpy(*torque_state))
                    : py::none();

                return py::make_tuple(py_force, py_torque);
            },
            py::arg("index"),
            py::arg("fault_idx")
        );

    m.def(
        "step_translational_into",
        [](
            py::array_t<double>& position,
            py::array_t<double>& velocity,
            py::array_t<double>& acceleration,
            double t0,
            double tf,
            double mass,
            const py::array_t<double>& applied_force,
            const py::array_t<double>& disturbance_force,
            int orbital_model_code,
            double mu,
            double length_factor,
            double time_factor,
            double h0,
            double h_min,
            double h_max,
            double rtol,
            double atol,
            bool adaptive,
            std::size_t max_iter
        ) {
            const Vector3OutputView pos_view = validate_writable_vector3(position, "position");
            const Vector3OutputView vel_view = validate_writable_vector3(velocity, "velocity");
            const Vector3OutputView acc_view = validate_writable_vector3(acceleration, "acceleration");

            const argos::Vector3 cpp_pos = read_vector3_view(pos_view);
            const argos::Vector3 cpp_vel = read_vector3_view(vel_view);
            const argos::Vector3 cpp_applied_force = read_vector3_fast(applied_force, "applied_force");
            const argos::Vector3 cpp_disturbance_force = read_vector3_fast(disturbance_force, "disturbance_force");

            argos::RK45Options options;
            options.h0 = h0;
            options.h_min = h_min;
            options.h_max = h_max;
            options.rtol = rtol;
            options.atol = atol;
            options.adaptive = adaptive;
            options.max_iter = max_iter;
            options.verbose = false;

            const auto result = argos::step_translational(
                cpp_pos,
                cpp_vel,
                t0,
                tf,
                mass,
                cpp_applied_force,
                cpp_disturbance_force,
                orbital_model_code,
                mu,
                length_factor,
                time_factor,
                options
            );

            write_vector3(pos_view, result.position);
            write_vector3(vel_view, result.velocity);
            write_vector3(acc_view, result.acceleration);

            return py::make_tuple(
                result.stats.nfev,
                result.stats.accepted_steps,
                result.stats.rejected_steps
            );
        },
        py::arg("position").noconvert(),
        py::arg("velocity").noconvert(),
        py::arg("acceleration").noconvert(),
        py::arg("t0"),
        py::arg("tf"),
        py::arg("mass"),
        py::arg("applied_force"),
        py::arg("disturbance_force"),
        py::arg("orbital_model_code"),
        py::arg("mu"),
        py::arg("length_factor"),
        py::arg("time_factor"),
        py::arg("h0"),
        py::arg("h_min"),
        py::arg("h_max"),
        py::arg("rtol"),
        py::arg("atol"),
        py::arg("adaptive"),
        py::arg("max_iter")
    );

    m.def(
        "step_rotational_into",
        [](
            py::array_t<double>& attitude,
            py::array_t<double>& angular_velocity,
            py::array_t<double>& angular_acceleration,
            double t0,
            double tf,
            const py::array_t<double>& inertia_matrix,
            const py::array_t<double>& inverse_inertia_matrix,
            const py::array_t<double>& applied_torque,
            const py::array_t<double>& disturbance_torque,
            double h0,
            double h_min,
            double h_max,
            double rtol,
            double atol,
            bool adaptive,
            std::size_t max_iter
        ) {
            const Vector4OutputView att_view = validate_writable_vector4(attitude, "attitude");
            const Vector3OutputView omega_view = validate_writable_vector3(angular_velocity, "angular_velocity");
            const Vector3OutputView alpha_view = validate_writable_vector3(angular_acceleration, "angular_acceleration");

            const argos::Vector4 cpp_att = read_vector4_view(att_view);
            const argos::Vector3 cpp_omega = read_vector3_view(omega_view);
            const argos::Matrix3 cpp_I = read_matrix3_fast(inertia_matrix, "inertia_matrix");
            const argos::Matrix3 cpp_I_inv = read_matrix3_fast(inverse_inertia_matrix, "inverse_inertia_matrix");
            const argos::Vector3 cpp_applied_torque = read_vector3_fast(applied_torque, "applied_torque");
            const argos::Vector3 cpp_disturbance_torque = read_vector3_fast(disturbance_torque, "disturbance_torque");

            argos::RK45Options options;
            options.h0 = h0;
            options.h_min = h_min;
            options.h_max = h_max;
            options.rtol = rtol;
            options.atol = atol;
            options.adaptive = adaptive;
            options.max_iter = max_iter;
            options.verbose = false;

            const auto result = argos::step_rotational(
                cpp_att,
                cpp_omega,
                t0,
                tf,
                cpp_I,
                cpp_I_inv,
                cpp_applied_torque,
                cpp_disturbance_torque,
                options
            );

            write_vector4(att_view, result.attitude);
            write_vector3(omega_view, result.angular_velocity);
            write_vector3(alpha_view, result.angular_acceleration);

            return py::make_tuple(
                result.stats.nfev,
                result.stats.accepted_steps,
                result.stats.rejected_steps
            );
        },
        py::arg("attitude").noconvert(),
        py::arg("angular_velocity").noconvert(),
        py::arg("angular_acceleration").noconvert(),
        py::arg("t0"),
        py::arg("tf"),
        py::arg("inertia_matrix"),
        py::arg("inverse_inertia_matrix"),
        py::arg("applied_torque"),
        py::arg("disturbance_torque"),
        py::arg("h0"),
        py::arg("h_min"),
        py::arg("h_max"),
        py::arg("rtol"),
        py::arg("atol"),
        py::arg("adaptive"),
        py::arg("max_iter")
    );

    m.def(
        "step_translational_state",
        [](
            py::handle true_state,
            double t0,
            double tf,
            double mass,
            py::handle exerted_force,
            bool same_frame,
            py::handle transforms_manager,
            py::handle source_frame,
            py::handle target_frame,
            const py::array_t<double>& disturbance_force,
            int orbital_model_code,
            double mu,
            double length_factor,
            double time_factor,
            double h0,
            double h_min,
            double h_max,
            double rtol,
            double atol,
            bool adaptive,
            std::size_t max_iter,
            bool return_stats
        ) -> py::object {
            const auto& k = PropAttrKeys::get();
            PyObject* ts_ptr = true_state.ptr();

            argos::Vector3 cpp_applied_force = read_py_vec3_any(exerted_force.ptr(), "exerted_force");
            if (
                !same_frame
                && (cpp_applied_force[0] != 0.0 || cpp_applied_force[1] != 0.0 || cpp_applied_force[2] != 0.0)
            ) {
                py::object transformed = transforms_manager.attr("transform_vector")(
                    exerted_force,
                    py::arg("source_frame") = source_frame,
                    py::arg("target_frame") = target_frame
                );
                cpp_applied_force = read_py_vec3_any(transformed.ptr(), "exerted_force_transformed");
            }

            const argos::Vector3 cpp_disturbance_force =
                read_vector3_fast(disturbance_force, "disturbance_force");

            py::object pos_obj = get_prop_attr(ts_ptr, k.position);
            py::object vel_obj = get_prop_attr(ts_ptr, k.velocity);
            py::object acc_obj = get_prop_attr(ts_ptr, k.acceleration);

            const argos::Vector3 cpp_pos = read_py_vec3_any(pos_obj.ptr(), "position");
            const argos::Vector3 cpp_vel = read_py_vec3_any(vel_obj.ptr(), "velocity");

            argos::RK45Options options;
            options.h0 = h0;
            options.h_min = h_min;
            options.h_max = h_max;
            options.rtol = rtol;
            options.atol = atol;
            options.adaptive = adaptive;
            options.max_iter = max_iter;
            options.verbose = false;

            const auto result = argos::step_translational(
                cpp_pos,
                cpp_vel,
                t0,
                tf,
                mass,
                cpp_applied_force,
                cpp_disturbance_force,
                orbital_model_code,
                mu,
                length_factor,
                time_factor,
                options
            );

            write_cow_vec3(ts_ptr, k.position, pos_obj, result.position);
            write_cow_vec3(ts_ptr, k.velocity, vel_obj, result.velocity);
            write_cow_vec3(ts_ptr, k.acceleration, acc_obj, result.acceleration);

            if (return_stats) {
                return py::make_tuple(
                    result.stats.nfev,
                    result.stats.accepted_steps,
                    result.stats.rejected_steps
                );
            }
            return py::none();
        }
    );

    m.def(
        "step_rotational_state",
        [](
            py::handle true_state,
            double t0,
            double tf,
            const py::array_t<double>& inertia_matrix,
            const py::array_t<double>& inverse_inertia_matrix,
            py::handle exerted_torque,
            bool same_frame,
            py::handle transforms_manager,
            py::handle source_frame,
            py::handle target_frame,
            const py::array_t<double>& disturbance_torque,
            double h0,
            double h_min,
            double h_max,
            double rtol,
            double atol,
            bool adaptive,
            std::size_t max_iter,
            bool return_stats
        ) -> py::object {
            const auto& k = PropAttrKeys::get();
            PyObject* ts_ptr = true_state.ptr();

            argos::Vector3 cpp_applied_torque = read_py_vec3_any(exerted_torque.ptr(), "exerted_torque");
            if (
                !same_frame
                && (cpp_applied_torque[0] != 0.0 || cpp_applied_torque[1] != 0.0 || cpp_applied_torque[2] != 0.0)
            ) {
                py::object transformed = transforms_manager.attr("transform_vector")(
                    exerted_torque,
                    py::arg("source_frame") = source_frame,
                    py::arg("target_frame") = target_frame
                );
                cpp_applied_torque = read_py_vec3_any(transformed.ptr(), "exerted_torque_transformed");
            }

            const argos::Matrix3 cpp_I = read_matrix3_fast(inertia_matrix, "inertia_matrix");
            const argos::Matrix3 cpp_I_inv = read_matrix3_fast(inverse_inertia_matrix, "inverse_inertia_matrix");
            const argos::Vector3 cpp_disturbance_torque =
                read_vector3_fast(disturbance_torque, "disturbance_torque");

            py::object att_obj = get_prop_attr(ts_ptr, k.attitude);
            py::object omega_obj = get_prop_attr(ts_ptr, k.angular_velocity);
            py::object alpha_obj = get_prop_attr(ts_ptr, k.angular_acceleration);

            const argos::Vector4 cpp_att = read_py_vec4_any(att_obj.ptr(), "attitude");
            const argos::Vector3 cpp_omega = read_py_vec3_any(omega_obj.ptr(), "angular_velocity");

            argos::RK45Options options;
            options.h0 = h0;
            options.h_min = h_min;
            options.h_max = h_max;
            options.rtol = rtol;
            options.atol = atol;
            options.adaptive = adaptive;
            options.max_iter = max_iter;
            options.verbose = false;

            const auto result = argos::step_rotational(
                cpp_att,
                cpp_omega,
                t0,
                tf,
                cpp_I,
                cpp_I_inv,
                cpp_applied_torque,
                cpp_disturbance_torque,
                options
            );

            write_cow_vec4(ts_ptr, k.attitude, att_obj, result.attitude);
            write_cow_vec3(ts_ptr, k.angular_velocity, omega_obj, result.angular_velocity);
            write_cow_vec3(ts_ptr, k.angular_acceleration, alpha_obj, result.angular_acceleration);

            if (return_stats) {
                return py::make_tuple(
                    result.stats.nfev,
                    result.stats.accepted_steps,
                    result.stats.rejected_steps
                );
            }
            return py::none();
        }
    );

    argos::gnc::bind_gnc(m);
    argos::history::bind_history(m);
    argos::mission::bind_mission(m);
    argos::sensors::bind_sensors(m);
}