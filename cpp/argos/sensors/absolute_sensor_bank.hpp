#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace argos::sensors {

constexpr std::size_t kNumComponents = 12;

struct ComponentErrorModel {
    std::size_t dim = 3;

    bool has_bias = false;
    std::array<double, 4> bias{0.0, 0.0, 0.0, 0.0};

    bool has_noise = false;
    std::array<double, 4> noise_std{0.0, 0.0, 0.0, 0.0};

    bool has_random_walk = false;
    std::array<double, 4> rw_std{0.0, 0.0, 0.0, 0.0};
    std::array<double, 4> rw_bias{0.0, 0.0, 0.0, 0.0};

    bool has_saturation = false;
    std::array<double, 4> sat_limit{0.0, 0.0, 0.0, 0.0};

    bool has_quantization = false;
    std::array<double, 4> quant_step{0.0, 0.0, 0.0, 0.0};
};

struct AbsoluteSensorEntry {
    double sample_rate_sec = 0.01;
    double last_measurement_time = -0.01;
    std::array<ComponentErrorModel, kNumComponents> components;
};

class AbsoluteSensorBank {
public:
    explicit AbsoluteSensorBank(std::uint64_t seed = 42);

    std::size_t add_sensor(
        double sample_rate_sec,
        double last_measurement_time,
        const pybind11::sequence& component_configs
    );

    std::size_t size() const noexcept { return sensors_.size(); }

    void set_seed(std::uint64_t seed);
    void set_sample_rate_sec(std::size_t index, double sample_rate_sec);
    void set_last_measurement_time(std::size_t index, double last_measurement_time);
    double get_last_measurement_time(std::size_t index) const;

    // Returns bitmask (uint64_t) of sensors due at (tick, dt_master, t_now).
    // Supports up to 64 sensors in the fast bitmask path.
    std::uint64_t get_due_mask(
        std::int64_t tick,
        double dt_master,
        double t_now
    ) const;

    // Sample all sensors specified in `due_mask` using `sc_true_state` and
    // `target_true_state` (may be None if no target is configured).
    // Returns a list of (sensor_index, measurement_tuple) pairs.
    pybind11::list sample_due(
        std::uint64_t due_mask,
        double t_now,
        double dt_prop,
        pybind11::handle sc_true_state,
        pybind11::handle target_true_state
    );

    // Sample a single sensor (used for direct unit tests / standalone calls).
    pybind11::tuple sample_single(
        std::size_t index,
        double t_now,
        double dt_prop,
        pybind11::handle sc_true_state,
        pybind11::handle target_true_state
    );

private:
    void apply_component_errors(
        ComponentErrorModel& comp,
        double* values,
        double sqrt_dt
    );

    pybind11::tuple sample_entry(
        AbsoluteSensorEntry& entry,
        double t_now,
        double sqrt_dt,
        const std::array<double, 19>& sc_vals,
        const std::array<double, 19>& tgt_vals
    );

    std::vector<AbsoluteSensorEntry> sensors_;
    std::mt19937_64 rng_;
    std::normal_distribution<double> normal_{0.0, 1.0};
};

void bind_sensors(pybind11::module_& m);

}  // namespace argos::sensors
