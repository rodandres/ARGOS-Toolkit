#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace argos::history {

constexpr std::size_t kNumFrameCols = 10;

enum FrameCol : std::size_t {
    kTrueTransFrame = 0,
    kTrueRotFrame = 1,
    kEstScTransFrame = 2,
    kEstScRotFrame = 3,
    kEstTgtTransFrame = 4,
    kEstTgtRotFrame = 5,
    kGuidTransFrame = 6,
    kGuidRotFrame = 7,
    kCtrlFrame = 8,
    kExertedFrame = 9,
};

class HistoryChunkBuffer {
public:
    explicit HistoryChunkBuffer(std::size_t chunk_size);
    ~HistoryChunkBuffer();

    HistoryChunkBuffer(const HistoryChunkBuffer&) = delete;
    HistoryChunkBuffer& operator=(const HistoryChunkBuffer&) = delete;

    std::size_t chunk_size() const noexcept { return chunk_size_; }

    void reset();

    // Record true state (t, tick, position..angular_acceleration, true frames) at `row`.
    void record_true_state(std::size_t row, pybind11::handle data);

    // Record rest of data (nav, guidance, control, exerted) at `row`.
    void record_rest_of_data(std::size_t row, pybind11::handle data);

    // Record both true state and rest of data at `row`.
    void record_all(std::size_t row, pybind11::handle data);

    // Replicate row 0 of rest-of-data fields into rows [1, count).
    void replicate_rest_from_row0(std::size_t count);

    // Frame lookup helpers.
    std::string get_frame_name(std::size_t col, std::size_t row) const;
    const std::vector<std::string>& frame_names() const noexcept { return frame_names_; }

    // Raw pointers for zero-copy NumPy views.
    double* t_ptr() noexcept { return t_.data(); }
    std::int64_t* tick_ptr() noexcept { return tick_.data(); }

    double* true_position_ptr() noexcept { return true_position_.data(); }
    double* true_velocity_ptr() noexcept { return true_velocity_.data(); }
    double* true_acceleration_ptr() noexcept { return true_acceleration_.data(); }
    double* true_attitude_ptr() noexcept { return true_attitude_.data(); }
    double* true_angular_velocity_ptr() noexcept { return true_angular_velocity_.data(); }
    double* true_angular_acceleration_ptr() noexcept { return true_angular_acceleration_.data(); }

    double* est_sc_position_ptr() noexcept { return est_sc_position_.data(); }
    double* est_sc_velocity_ptr() noexcept { return est_sc_velocity_.data(); }
    double* est_sc_acceleration_ptr() noexcept { return est_sc_acceleration_.data(); }
    double* est_sc_attitude_ptr() noexcept { return est_sc_attitude_.data(); }
    double* est_sc_angular_velocity_ptr() noexcept { return est_sc_angular_velocity_.data(); }
    double* est_sc_angular_acceleration_ptr() noexcept { return est_sc_angular_acceleration_.data(); }

    double* est_tgt_position_ptr() noexcept { return est_tgt_position_.data(); }
    double* est_tgt_velocity_ptr() noexcept { return est_tgt_velocity_.data(); }
    double* est_tgt_acceleration_ptr() noexcept { return est_tgt_acceleration_.data(); }
    double* est_tgt_attitude_ptr() noexcept { return est_tgt_attitude_.data(); }
    double* est_tgt_angular_velocity_ptr() noexcept { return est_tgt_angular_velocity_.data(); }
    double* est_tgt_angular_acceleration_ptr() noexcept { return est_tgt_angular_acceleration_.data(); }

    double* guid_position_ptr() noexcept { return guid_position_.data(); }
    double* guid_velocity_ptr() noexcept { return guid_velocity_.data(); }
    double* guid_acceleration_ptr() noexcept { return guid_acceleration_.data(); }
    double* guid_attitude_ptr() noexcept { return guid_attitude_.data(); }
    double* guid_angular_velocity_ptr() noexcept { return guid_angular_velocity_.data(); }
    double* guid_angular_acceleration_ptr() noexcept { return guid_angular_acceleration_.data(); }

    double* ctrl_force_ptr() noexcept { return ctrl_force_.data(); }
    double* ctrl_torque_ptr() noexcept { return ctrl_torque_.data(); }

    double* exerted_force_ptr() noexcept { return exerted_force_.data(); }
    double* exerted_torque_ptr() noexcept { return exerted_torque_.data(); }

    std::int32_t* frame_col_ptr(std::size_t col) noexcept { return frame_ids_[col].data(); }

private:
    std::int32_t intern_frame(PyObject* frame_obj);
    void clear_frame_ptr_cache();

    std::size_t chunk_size_ = 0;

    std::vector<double> t_;
    std::vector<std::int64_t> tick_;

    std::vector<double> true_position_;
    std::vector<double> true_velocity_;
    std::vector<double> true_acceleration_;
    std::vector<double> true_attitude_;
    std::vector<double> true_angular_velocity_;
    std::vector<double> true_angular_acceleration_;

    std::vector<double> est_sc_position_;
    std::vector<double> est_sc_velocity_;
    std::vector<double> est_sc_acceleration_;
    std::vector<double> est_sc_attitude_;
    std::vector<double> est_sc_angular_velocity_;
    std::vector<double> est_sc_angular_acceleration_;

    std::vector<double> est_tgt_position_;
    std::vector<double> est_tgt_velocity_;
    std::vector<double> est_tgt_acceleration_;
    std::vector<double> est_tgt_attitude_;
    std::vector<double> est_tgt_angular_velocity_;
    std::vector<double> est_tgt_angular_acceleration_;

    std::vector<double> guid_position_;
    std::vector<double> guid_velocity_;
    std::vector<double> guid_acceleration_;
    std::vector<double> guid_attitude_;
    std::vector<double> guid_angular_velocity_;
    std::vector<double> guid_angular_acceleration_;

    std::vector<double> ctrl_force_;
    std::vector<double> ctrl_torque_;

    std::vector<double> exerted_force_;
    std::vector<double> exerted_torque_;

    std::array<std::vector<std::int32_t>, kNumFrameCols> frame_ids_;
    std::vector<std::string> frame_names_;
    std::unordered_map<std::string, std::int32_t> frame_name_to_id_;
    std::vector<std::pair<PyObject*, std::int32_t>> frame_ptr_cache_;
};

void bind_history(pybind11::module_& m);

}  // namespace argos::history
