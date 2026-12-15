#include "history_buffer.hpp"

#include <pybind11/stl.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace py = pybind11;

namespace argos::history {

namespace {

struct AttrKeys {
    PyObject* t = nullptr;
    PyObject* tick = nullptr;
    PyObject* true_state = nullptr;
    PyObject* navigation_data = nullptr;
    PyObject* spacecraft_state = nullptr;
    PyObject* target_state = nullptr;
    PyObject* guidance_data = nullptr;
    PyObject* state = nullptr;
    PyObject* control_data = nullptr;
    PyObject* exerted_data = nullptr;

    PyObject* position = nullptr;
    PyObject* velocity = nullptr;
    PyObject* acceleration = nullptr;
    PyObject* attitude = nullptr;
    PyObject* angular_velocity = nullptr;
    PyObject* angular_acceleration = nullptr;
    PyObject* translational_frame = nullptr;
    PyObject* rotational_frame = nullptr;

    PyObject* force = nullptr;
    PyObject* torque = nullptr;
    PyObject* frame = nullptr;
    PyObject* name = nullptr;

    static const AttrKeys& get() {
        static AttrKeys keys = []() {
            AttrKeys k;
            k.t = PyUnicode_InternFromString("t");
            k.tick = PyUnicode_InternFromString("tick");
            k.true_state = PyUnicode_InternFromString("true_state");
            k.navigation_data = PyUnicode_InternFromString("navigation_data");
            k.spacecraft_state = PyUnicode_InternFromString("spacecraft_state");
            k.target_state = PyUnicode_InternFromString("target_state");
            k.guidance_data = PyUnicode_InternFromString("guidance_data");
            k.state = PyUnicode_InternFromString("state");
            k.control_data = PyUnicode_InternFromString("control_data");
            k.exerted_data = PyUnicode_InternFromString("exerted_data");

            k.position = PyUnicode_InternFromString("position");
            k.velocity = PyUnicode_InternFromString("velocity");
            k.acceleration = PyUnicode_InternFromString("acceleration");
            k.attitude = PyUnicode_InternFromString("attitude");
            k.angular_velocity = PyUnicode_InternFromString("angular_velocity");
            k.angular_acceleration = PyUnicode_InternFromString("angular_acceleration");
            k.translational_frame = PyUnicode_InternFromString("translational_frame");
            k.rotational_frame = PyUnicode_InternFromString("rotational_frame");

            k.force = PyUnicode_InternFromString("force");
            k.torque = PyUnicode_InternFromString("torque");
            k.frame = PyUnicode_InternFromString("frame");
            k.name = PyUnicode_InternFromString("name");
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
                dst[i] = *reinterpret_cast<const double*>(base + static_cast<py::ssize_t>(i) * stride);
            }
            return;
        }
    }

    auto arr = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(obj);
    if (!arr || arr.ndim() != 1 || arr.shape(0) != static_cast<py::ssize_t>(N)) {
        throw std::invalid_argument(
            "Expected a 1D array of length " + std::to_string(N) + "."
        );
    }
    std::memcpy(dst, arr.data(), N * sizeof(double));
}

template <std::size_t N>
inline void copy_attr_vec(PyObject* parent, PyObject* key, double* dst) {
    py::object attr = get_attr_checked(parent, key);
    copy_vec_into<N>(attr.ptr(), dst);
}

template <std::size_t N>
inline void replicate_vec_from_row0(std::vector<double>& buf, std::size_t count) {
    if (count <= 1) {
        return;
    }
    const double* src = buf.data();
    double* dst = buf.data() + N;
    for (std::size_t r = 1; r < count; ++r, dst += N) {
        std::memcpy(dst, src, N * sizeof(double));
    }
}

}  // namespace

HistoryChunkBuffer::HistoryChunkBuffer(std::size_t chunk_size)
    : chunk_size_(chunk_size),
      t_(chunk_size, 0.0),
      tick_(chunk_size, 0),
      true_position_(chunk_size * 3, 0.0),
      true_velocity_(chunk_size * 3, 0.0),
      true_acceleration_(chunk_size * 3, 0.0),
      true_attitude_(chunk_size * 4, 0.0),
      true_angular_velocity_(chunk_size * 3, 0.0),
      true_angular_acceleration_(chunk_size * 3, 0.0),
      est_sc_position_(chunk_size * 3, 0.0),
      est_sc_velocity_(chunk_size * 3, 0.0),
      est_sc_acceleration_(chunk_size * 3, 0.0),
      est_sc_attitude_(chunk_size * 4, 0.0),
      est_sc_angular_velocity_(chunk_size * 3, 0.0),
      est_sc_angular_acceleration_(chunk_size * 3, 0.0),
      est_tgt_position_(chunk_size * 3, 0.0),
      est_tgt_velocity_(chunk_size * 3, 0.0),
      est_tgt_acceleration_(chunk_size * 3, 0.0),
      est_tgt_attitude_(chunk_size * 4, 0.0),
      est_tgt_angular_velocity_(chunk_size * 3, 0.0),
      est_tgt_angular_acceleration_(chunk_size * 3, 0.0),
      guid_position_(chunk_size * 3, 0.0),
      guid_velocity_(chunk_size * 3, 0.0),
      guid_acceleration_(chunk_size * 3, 0.0),
      guid_attitude_(chunk_size * 4, 0.0),
      guid_angular_velocity_(chunk_size * 3, 0.0),
      guid_angular_acceleration_(chunk_size * 3, 0.0),
      ctrl_force_(chunk_size * 3, 0.0),
      ctrl_torque_(chunk_size * 3, 0.0),
      exerted_force_(chunk_size * 3, 0.0),
      exerted_torque_(chunk_size * 3, 0.0)
{
    for (auto& col : frame_ids_) {
        col.assign(chunk_size, 0);
    }
    frame_names_.push_back("");
    frame_name_to_id_.emplace("", 0);
}

HistoryChunkBuffer::~HistoryChunkBuffer() {
    clear_frame_ptr_cache();
}

void HistoryChunkBuffer::clear_frame_ptr_cache() {
    if (Py_IsInitialized()) {
        for (auto& entry : frame_ptr_cache_) {
            Py_XDECREF(entry.first);
        }
    }
    frame_ptr_cache_.clear();
}

void HistoryChunkBuffer::reset() {
    std::fill(t_.begin(), t_.end(), 0.0);
    std::fill(tick_.begin(), tick_.end(), 0);

    std::fill(true_position_.begin(), true_position_.end(), 0.0);
    std::fill(true_velocity_.begin(), true_velocity_.end(), 0.0);
    std::fill(true_acceleration_.begin(), true_acceleration_.end(), 0.0);
    std::fill(true_attitude_.begin(), true_attitude_.end(), 0.0);
    std::fill(true_angular_velocity_.begin(), true_angular_velocity_.end(), 0.0);
    std::fill(true_angular_acceleration_.begin(), true_angular_acceleration_.end(), 0.0);

    std::fill(est_sc_position_.begin(), est_sc_position_.end(), 0.0);
    std::fill(est_sc_velocity_.begin(), est_sc_velocity_.end(), 0.0);
    std::fill(est_sc_acceleration_.begin(), est_sc_acceleration_.end(), 0.0);
    std::fill(est_sc_attitude_.begin(), est_sc_attitude_.end(), 0.0);
    std::fill(est_sc_angular_velocity_.begin(), est_sc_angular_velocity_.end(), 0.0);
    std::fill(est_sc_angular_acceleration_.begin(), est_sc_angular_acceleration_.end(), 0.0);

    std::fill(est_tgt_position_.begin(), est_tgt_position_.end(), 0.0);
    std::fill(est_tgt_velocity_.begin(), est_tgt_velocity_.end(), 0.0);
    std::fill(est_tgt_acceleration_.begin(), est_tgt_acceleration_.end(), 0.0);
    std::fill(est_tgt_attitude_.begin(), est_tgt_attitude_.end(), 0.0);
    std::fill(est_tgt_angular_velocity_.begin(), est_tgt_angular_velocity_.end(), 0.0);
    std::fill(est_tgt_angular_acceleration_.begin(), est_tgt_angular_acceleration_.end(), 0.0);

    std::fill(guid_position_.begin(), guid_position_.end(), 0.0);
    std::fill(guid_velocity_.begin(), guid_velocity_.end(), 0.0);
    std::fill(guid_acceleration_.begin(), guid_acceleration_.end(), 0.0);
    std::fill(guid_attitude_.begin(), guid_attitude_.end(), 0.0);
    std::fill(guid_angular_velocity_.begin(), guid_angular_velocity_.end(), 0.0);
    std::fill(guid_angular_acceleration_.begin(), guid_angular_acceleration_.end(), 0.0);

    std::fill(ctrl_force_.begin(), ctrl_force_.end(), 0.0);
    std::fill(ctrl_torque_.begin(), ctrl_torque_.end(), 0.0);

    std::fill(exerted_force_.begin(), exerted_force_.end(), 0.0);
    std::fill(exerted_torque_.begin(), exerted_torque_.end(), 0.0);

    for (auto& col : frame_ids_) {
        std::fill(col.begin(), col.end(), 0);
    }
    clear_frame_ptr_cache();
}

std::int32_t HistoryChunkBuffer::intern_frame(PyObject* frame_obj) {
    if (!frame_obj || frame_obj == Py_None) {
        return 0;
    }

    for (const auto& entry : frame_ptr_cache_) {
        if (entry.first == frame_obj) {
            return entry.second;
        }
    }

    std::string name_str;
    if (PyUnicode_Check(frame_obj)) {
        Py_ssize_t len = 0;
        const char* utf8 = PyUnicode_AsUTF8AndSize(frame_obj, &len);
        if (!utf8) {
            throw py::error_already_set();
        }
        name_str.assign(utf8, static_cast<std::size_t>(len));
    } else {
        const auto& keys = AttrKeys::get();
        py::object name_attr = get_attr_checked(frame_obj, keys.name);
        Py_ssize_t len = 0;
        const char* utf8 = PyUnicode_AsUTF8AndSize(name_attr.ptr(), &len);
        if (!utf8) {
            throw py::error_already_set();
        }
        name_str.assign(utf8, static_cast<std::size_t>(len));
    }

    std::int32_t id = 0;
    auto it = frame_name_to_id_.find(name_str);
    if (it != frame_name_to_id_.end()) {
        id = it->second;
    } else {
        id = static_cast<std::int32_t>(frame_names_.size());
        frame_names_.push_back(name_str);
        frame_name_to_id_.emplace(std::move(name_str), id);
    }

    if (frame_ptr_cache_.size() < 64) {
        Py_INCREF(frame_obj);
        frame_ptr_cache_.emplace_back(frame_obj, id);
    }
    return id;
}

void HistoryChunkBuffer::record_true_state(std::size_t row, py::handle data) {
    if (row >= chunk_size_) {
        throw std::out_of_range("HistoryChunkBuffer row index out of range.");
    }

    const auto& k = AttrKeys::get();
    PyObject* data_ptr = data.ptr();

    py::object t_obj = get_attr_checked(data_ptr, k.t);
    const double t_val = PyFloat_AsDouble(t_obj.ptr());
    if (t_val == -1.0 && PyErr_Occurred()) {
        throw py::error_already_set();
    }
    t_[row] = t_val;

    py::object tick_obj = get_attr_checked(data_ptr, k.tick);
    const long long tick_val = PyLong_AsLongLong(tick_obj.ptr());
    if (tick_val == -1 && PyErr_Occurred()) {
        throw py::error_already_set();
    }
    tick_[row] = static_cast<std::int64_t>(tick_val);

    py::object ts = get_attr_checked(data_ptr, k.true_state);
    PyObject* ts_ptr = ts.ptr();

    const std::size_t r3 = row * 3;
    const std::size_t r4 = row * 4;

    copy_attr_vec<3>(ts_ptr, k.position, true_position_.data() + r3);
    copy_attr_vec<3>(ts_ptr, k.velocity, true_velocity_.data() + r3);
    copy_attr_vec<3>(ts_ptr, k.acceleration, true_acceleration_.data() + r3);
    copy_attr_vec<4>(ts_ptr, k.attitude, true_attitude_.data() + r4);
    copy_attr_vec<3>(ts_ptr, k.angular_velocity, true_angular_velocity_.data() + r3);
    copy_attr_vec<3>(ts_ptr, k.angular_acceleration, true_angular_acceleration_.data() + r3);

    py::object tf = get_attr_checked(ts_ptr, k.translational_frame);
    py::object rf = get_attr_checked(ts_ptr, k.rotational_frame);
    frame_ids_[kTrueTransFrame][row] = intern_frame(tf.ptr());
    frame_ids_[kTrueRotFrame][row] = intern_frame(rf.ptr());
}

void HistoryChunkBuffer::record_rest_of_data(std::size_t row, py::handle data) {
    if (row >= chunk_size_) {
        throw std::out_of_range("HistoryChunkBuffer row index out of range.");
    }

    const auto& k = AttrKeys::get();
    PyObject* data_ptr = data.ptr();

    const std::size_t r3 = row * 3;
    const std::size_t r4 = row * 4;

    // Navigation data
    py::object nav = get_attr_checked(data_ptr, k.navigation_data);
    {
        py::object sc_st = get_attr_checked(nav.ptr(), k.spacecraft_state);
        PyObject* p = sc_st.ptr();
        copy_attr_vec<3>(p, k.position, est_sc_position_.data() + r3);
        copy_attr_vec<3>(p, k.velocity, est_sc_velocity_.data() + r3);
        copy_attr_vec<3>(p, k.acceleration, est_sc_acceleration_.data() + r3);
        copy_attr_vec<4>(p, k.attitude, est_sc_attitude_.data() + r4);
        copy_attr_vec<3>(p, k.angular_velocity, est_sc_angular_velocity_.data() + r3);
        copy_attr_vec<3>(p, k.angular_acceleration, est_sc_angular_acceleration_.data() + r3);
        py::object tf = get_attr_checked(p, k.translational_frame);
        py::object rf = get_attr_checked(p, k.rotational_frame);
        frame_ids_[kEstScTransFrame][row] = intern_frame(tf.ptr());
        frame_ids_[kEstScRotFrame][row] = intern_frame(rf.ptr());
    }
    {
        py::object tgt_st = get_attr_checked(nav.ptr(), k.target_state);
        PyObject* p = tgt_st.ptr();
        copy_attr_vec<3>(p, k.position, est_tgt_position_.data() + r3);
        copy_attr_vec<3>(p, k.velocity, est_tgt_velocity_.data() + r3);
        copy_attr_vec<3>(p, k.acceleration, est_tgt_acceleration_.data() + r3);
        copy_attr_vec<4>(p, k.attitude, est_tgt_attitude_.data() + r4);
        copy_attr_vec<3>(p, k.angular_velocity, est_tgt_angular_velocity_.data() + r3);
        copy_attr_vec<3>(p, k.angular_acceleration, est_tgt_angular_acceleration_.data() + r3);
        py::object tf = get_attr_checked(p, k.translational_frame);
        py::object rf = get_attr_checked(p, k.rotational_frame);
        frame_ids_[kEstTgtTransFrame][row] = intern_frame(tf.ptr());
        frame_ids_[kEstTgtRotFrame][row] = intern_frame(rf.ptr());
    }

    // Guidance data
    {
        py::object guid = get_attr_checked(data_ptr, k.guidance_data);
        py::object gs = get_attr_checked(guid.ptr(), k.state);
        PyObject* p = gs.ptr();
        copy_attr_vec<3>(p, k.position, guid_position_.data() + r3);
        copy_attr_vec<3>(p, k.velocity, guid_velocity_.data() + r3);
        copy_attr_vec<3>(p, k.acceleration, guid_acceleration_.data() + r3);
        copy_attr_vec<4>(p, k.attitude, guid_attitude_.data() + r4);
        copy_attr_vec<3>(p, k.angular_velocity, guid_angular_velocity_.data() + r3);
        copy_attr_vec<3>(p, k.angular_acceleration, guid_angular_acceleration_.data() + r3);
        py::object tf = get_attr_checked(p, k.translational_frame);
        py::object rf = get_attr_checked(p, k.rotational_frame);
        frame_ids_[kGuidTransFrame][row] = intern_frame(tf.ptr());
        frame_ids_[kGuidRotFrame][row] = intern_frame(rf.ptr());
    }

    // Control data
    {
        py::object ctrl = get_attr_checked(data_ptr, k.control_data);
        PyObject* p = ctrl.ptr();
        copy_attr_vec<3>(p, k.force, ctrl_force_.data() + r3);
        copy_attr_vec<3>(p, k.torque, ctrl_torque_.data() + r3);
        py::object fr = get_attr_checked(p, k.frame);
        frame_ids_[kCtrlFrame][row] = intern_frame(fr.ptr());
    }

    // Exerted data
    {
        py::object ex = get_attr_checked(data_ptr, k.exerted_data);
        PyObject* p = ex.ptr();
        copy_attr_vec<3>(p, k.force, exerted_force_.data() + r3);
        copy_attr_vec<3>(p, k.torque, exerted_torque_.data() + r3);
        py::object fr = get_attr_checked(p, k.frame);
        frame_ids_[kExertedFrame][row] = intern_frame(fr.ptr());
    }
}

void HistoryChunkBuffer::record_all(std::size_t row, py::handle data) {
    record_true_state(row, data);
    record_rest_of_data(row, data);
}

void HistoryChunkBuffer::replicate_rest_from_row0(std::size_t count) {
    if (count > chunk_size_) {
        throw std::out_of_range("replicate_rest_from_row0 count exceeds chunk_size.");
    }
    if (count <= 1) {
        return;
    }

    replicate_vec_from_row0<3>(est_sc_position_, count);
    replicate_vec_from_row0<3>(est_sc_velocity_, count);
    replicate_vec_from_row0<3>(est_sc_acceleration_, count);
    replicate_vec_from_row0<4>(est_sc_attitude_, count);
    replicate_vec_from_row0<3>(est_sc_angular_velocity_, count);
    replicate_vec_from_row0<3>(est_sc_angular_acceleration_, count);

    replicate_vec_from_row0<3>(est_tgt_position_, count);
    replicate_vec_from_row0<3>(est_tgt_velocity_, count);
    replicate_vec_from_row0<3>(est_tgt_acceleration_, count);
    replicate_vec_from_row0<4>(est_tgt_attitude_, count);
    replicate_vec_from_row0<3>(est_tgt_angular_velocity_, count);
    replicate_vec_from_row0<3>(est_tgt_angular_acceleration_, count);

    replicate_vec_from_row0<3>(guid_position_, count);
    replicate_vec_from_row0<3>(guid_velocity_, count);
    replicate_vec_from_row0<3>(guid_acceleration_, count);
    replicate_vec_from_row0<4>(guid_attitude_, count);
    replicate_vec_from_row0<3>(guid_angular_velocity_, count);
    replicate_vec_from_row0<3>(guid_angular_acceleration_, count);

    replicate_vec_from_row0<3>(ctrl_force_, count);
    replicate_vec_from_row0<3>(ctrl_torque_, count);

    replicate_vec_from_row0<3>(exerted_force_, count);
    replicate_vec_from_row0<3>(exerted_torque_, count);

    for (std::size_t col = kEstScTransFrame; col < kNumFrameCols; ++col) {
        const std::int32_t v = frame_ids_[col][0];
        std::fill(frame_ids_[col].begin() + 1, frame_ids_[col].begin() + static_cast<std::ptrdiff_t>(count), v);
    }
}

std::string HistoryChunkBuffer::get_frame_name(std::size_t col, std::size_t row) const {
    if (col >= kNumFrameCols || row >= chunk_size_) {
        throw std::out_of_range("Frame column or row index out of range.");
    }
    const std::int32_t id = frame_ids_[col][row];
    if (id < 0 || static_cast<std::size_t>(id) >= frame_names_.size()) {
        return "";
    }
    return frame_names_[static_cast<std::size_t>(id)];
}

namespace {

template <typename T>
py::array_t<T> view_1d(T* ptr, std::size_t n, py::handle owner) {
    return py::array_t<T>(
        py::array::ShapeContainer{static_cast<py::ssize_t>(n)},
        py::array::StridesContainer{static_cast<py::ssize_t>(sizeof(T))},
        ptr,
        owner
    );
}

py::array_t<double> view_2d(double* ptr, std::size_t n, std::size_t cols, py::handle owner) {
    return py::array_t<double>(
        py::array::ShapeContainer{
            static_cast<py::ssize_t>(n),
            static_cast<py::ssize_t>(cols)
        },
        py::array::StridesContainer{
            static_cast<py::ssize_t>(cols * sizeof(double)),
            static_cast<py::ssize_t>(sizeof(double))
        },
        ptr,
        owner
    );
}

}  // namespace

void bind_history(py::module_& m) {
    py::class_<HistoryChunkBuffer>(m, "HistoryChunkBuffer")
        .def(py::init<std::size_t>(), py::arg("chunk_size"))
        .def("chunk_size", &HistoryChunkBuffer::chunk_size)
        .def("reset", &HistoryChunkBuffer::reset)
        .def("record_true_state", &HistoryChunkBuffer::record_true_state, py::arg("row"), py::arg("data"))
        .def("record_rest_of_data", &HistoryChunkBuffer::record_rest_of_data, py::arg("row"), py::arg("data"))
        .def("record_all", &HistoryChunkBuffer::record_all, py::arg("row"), py::arg("data"))
        .def("replicate_rest_from_row0", &HistoryChunkBuffer::replicate_rest_from_row0, py::arg("count"))
        .def("get_frame_name", &HistoryChunkBuffer::get_frame_name, py::arg("col"), py::arg("row"))
        .def("frame_names", &HistoryChunkBuffer::frame_names)
        .def(
            "views",
            [](py::object self_obj) {
                auto& self = self_obj.cast<HistoryChunkBuffer&>();
                const std::size_t n = self.chunk_size();
                py::dict d;
                d["t"] = view_1d(self.t_ptr(), n, self_obj);
                d["tick"] = view_1d(self.tick_ptr(), n, self_obj);

                d["true_position"] = view_2d(self.true_position_ptr(), n, 3, self_obj);
                d["true_velocity"] = view_2d(self.true_velocity_ptr(), n, 3, self_obj);
                d["true_acceleration"] = view_2d(self.true_acceleration_ptr(), n, 3, self_obj);
                d["true_attitude"] = view_2d(self.true_attitude_ptr(), n, 4, self_obj);
                d["true_angular_velocity"] = view_2d(self.true_angular_velocity_ptr(), n, 3, self_obj);
                d["true_angular_acceleration"] = view_2d(self.true_angular_acceleration_ptr(), n, 3, self_obj);

                d["estimated_sc_position"] = view_2d(self.est_sc_position_ptr(), n, 3, self_obj);
                d["estimated_sc_velocity"] = view_2d(self.est_sc_velocity_ptr(), n, 3, self_obj);
                d["estimated_sc_acceleration"] = view_2d(self.est_sc_acceleration_ptr(), n, 3, self_obj);
                d["estimated_sc_attitude"] = view_2d(self.est_sc_attitude_ptr(), n, 4, self_obj);
                d["estimated_sc_angular_velocity"] = view_2d(self.est_sc_angular_velocity_ptr(), n, 3, self_obj);
                d["estimated_sc_angular_acceleration"] = view_2d(self.est_sc_angular_acceleration_ptr(), n, 3, self_obj);

                d["estimated_target_position"] = view_2d(self.est_tgt_position_ptr(), n, 3, self_obj);
                d["estimated_target_velocity"] = view_2d(self.est_tgt_velocity_ptr(), n, 3, self_obj);
                d["estimated_target_acceleration"] = view_2d(self.est_tgt_acceleration_ptr(), n, 3, self_obj);
                d["estimated_target_attitude"] = view_2d(self.est_tgt_attitude_ptr(), n, 4, self_obj);
                d["estimated_target_angular_velocity"] = view_2d(self.est_tgt_angular_velocity_ptr(), n, 3, self_obj);
                d["estimated_target_angular_acceleration"] = view_2d(self.est_tgt_angular_acceleration_ptr(), n, 3, self_obj);

                d["guidance_position"] = view_2d(self.guid_position_ptr(), n, 3, self_obj);
                d["guidance_velocity"] = view_2d(self.guid_velocity_ptr(), n, 3, self_obj);
                d["guidance_acceleration"] = view_2d(self.guid_acceleration_ptr(), n, 3, self_obj);
                d["guidance_attitude"] = view_2d(self.guid_attitude_ptr(), n, 4, self_obj);
                d["guidance_angular_velocity"] = view_2d(self.guid_angular_velocity_ptr(), n, 3, self_obj);
                d["guidance_angular_acceleration"] = view_2d(self.guid_angular_acceleration_ptr(), n, 3, self_obj);

                d["control_force"] = view_2d(self.ctrl_force_ptr(), n, 3, self_obj);
                d["control_torque"] = view_2d(self.ctrl_torque_ptr(), n, 3, self_obj);

                d["current_force_exerted"] = view_2d(self.exerted_force_ptr(), n, 3, self_obj);
                d["current_torque_exerted"] = view_2d(self.exerted_torque_ptr(), n, 3, self_obj);

                py::list frame_views;
                for (std::size_t col = 0; col < kNumFrameCols; ++col) {
                    frame_views.append(view_1d(self.frame_col_ptr(col), n, self_obj));
                }
                d["frame_ids"] = frame_views;
                return d;
            }
        );
}

}  // namespace argos::history
