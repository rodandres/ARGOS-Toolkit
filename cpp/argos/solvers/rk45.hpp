#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace argos {

using State = std::vector<double>;

using DynamicsFunction =
    std::function<void(
        double t,
        const State& state,
        State& derivative
    )>;


/**
 * Configuration options for the RK45 solver.
 */
struct RK45Options {

    double h0 = 0.1;

    double h_min = 1e-6;

    double h_max = 1.0;

    double rtol = 1e-6;

    double atol = 1e-9;

    bool adaptive = true;

    std::size_t max_iter = 100000;

    bool verbose = false;
};


/**
 * Result returned by the RK45 solver.
 *
 * The structure contains the information required to construct
 * an OdeResult-compatible object on the Python side.
 */
struct RK45Result {

    // Integration history
    std::vector<double> t;

    std::vector<State> y;

    // Final state
    State state;

    // Solver status
    bool success = false;

    int status = 0;

    std::string message;

    // Integration statistics
    std::size_t nfev = 0;

    std::size_t njev = 0;

    std::size_t nlu = 0;

    // Event information
    std::vector<std::vector<double>> t_events;

    std::vector<std::vector<State>> y_events;

    // Step statistics
    std::size_t accepted_steps = 0;

    std::size_t rejected_steps = 0;
};


/**
 * Lightweight step statistics for fixed-size stack integration.
 */
struct RK45StepStats {
    bool success = false;
    std::size_t nfev = 0;
    std::size_t accepted_steps = 0;
    std::size_t rejected_steps = 0;
};


/**
 * Integrate an ordinary differential equation using the
 * Runge-Kutta-Fehlberg 4(5) method.
 *
 * The solver itself is completely agnostic to the physical model.
 * The DynamicsFunction provided by the caller is evaluated directly
 * in C++ during every RK stage.
 */
RK45Result integrate_rk45(
    const DynamicsFunction& dynamics,
    double t0,
    double tf,
    const State& initial_state,
    const RK45Options& options
);


/**
 * Zero-allocation fixed-size RKF45 integrator.
 *
 * Updates ``state`` in-place from ``t0`` to ``tf`` without recording
 * intermediate history or allocating heap memory. Uses the exact same
 * RKF45 Butcher tableau and adaptive step-size control as ``integrate_rk45``.
 */
template <std::size_t N, typename DynamicsFn>
RK45StepStats integrate_rk45_fixed(
    DynamicsFn&& dynamics,
    double t0,
    double tf,
    std::array<double, N>& state,
    const RK45Options& options
)
{
    static_assert(N > 0, "RK45 state dimension must be greater than zero.");

    if (tf < t0) {
        throw std::invalid_argument(
            "RK45 currently requires tf >= t0."
        );
    }

    if (options.h0 <= 0.0) {
        throw std::invalid_argument(
            "RK45 h0 must be greater than zero."
        );
    }

    if (options.h_min <= 0.0) {
        throw std::invalid_argument(
            "RK45 h_min must be greater than zero."
        );
    }

    if (options.h_max < options.h_min) {
        throw std::invalid_argument(
            "RK45 requires h_max >= h_min."
        );
    }

    if (options.rtol < 0.0 || options.atol < 0.0) {
        throw std::invalid_argument(
            "RK45 tolerances must be non-negative."
        );
    }

    if (options.max_iter == 0) {
        throw std::invalid_argument(
            "RK45 max_iter must be greater than zero."
        );
    }

    constexpr double SAFETY = 0.9;
    constexpr double INV_P = -1.0 / 5.0;

    constexpr double C[6] = {
        0.0,
        1.0 / 4.0,
        3.0 / 8.0,
        12.0 / 13.0,
        1.0,
        1.0 / 2.0
    };

    constexpr double A[6][5] = {
        {0.0, 0.0, 0.0, 0.0, 0.0},
        {1.0 / 4.0, 0.0, 0.0, 0.0, 0.0},
        {3.0 / 32.0, 9.0 / 32.0, 0.0, 0.0, 0.0},
        {1932.0 / 2197.0, -7200.0 / 2197.0, 7296.0 / 2197.0, 0.0, 0.0},
        {439.0 / 216.0, -8.0, 3680.0 / 513.0, -845.0 / 4104.0, 0.0},
        {-8.0 / 27.0, 2.0, -3544.0 / 2565.0, 1859.0 / 4104.0, -11.0 / 40.0}
    };

    constexpr double B[6] = {
        25.0 / 216.0,
        0.0,
        1408.0 / 2565.0,
        2197.0 / 4104.0,
        -1.0 / 5.0,
        0.0
    };

    constexpr double B_STAR[6] = {
        16.0 / 135.0,
        0.0,
        6656.0 / 12825.0,
        28561.0 / 56430.0,
        -9.0 / 50.0,
        2.0 / 55.0
    };

    auto clamp_val = [](double v, double lo, double hi) noexcept {
        return std::max(lo, std::min(v, hi));
    };

    RK45StepStats stats;

    if (t0 == tf) {
        stats.success = true;
        return stats;
    }

    double t = t0;
    double h = clamp_val(options.h0, options.h_min, options.h_max);

    std::array<std::array<double, N>, 6> k{};
    std::array<double, N> stage_state{};
    std::array<double, N> y4{};
    std::array<double, N> y5{};

    std::size_t iter_count = 0;

    while (t < tf && iter_count < options.max_iter) {
        if (t + h > tf) {
            h = tf - t;
        }

        // Stage 1
        dynamics(t, state, k[0]);
        ++stats.nfev;

        // Remaining stages
        for (int i = 1; i < 6; ++i) {
            stage_state = state;
            for (int j = 0; j < i; ++j) {
                const double ha = h * A[i][j];
                for (std::size_t idx = 0; idx < N; ++idx) {
                    stage_state[idx] += ha * k[j][idx];
                }
            }
            dynamics(t + C[i] * h, stage_state, k[i]);
            ++stats.nfev;
        }

        // Fourth- and fifth-order solutions
        for (std::size_t idx = 0; idx < N; ++idx) {
            double inc4 = 0.0;
            double inc5 = 0.0;
            for (int i = 0; i < 6; ++i) {
                inc4 += B[i] * k[i][idx];
                inc5 += B_STAR[i] * k[i][idx];
            }
            y4[idx] = state[idx] + h * inc4;
            y5[idx] = state[idx] + h * inc5;
        }

        if (!options.adaptive) {
            state = y5;
            t += h;
            ++stats.accepted_steps;
            h = clamp_val(options.h0, options.h_min, options.h_max);
            ++iter_count;
            continue;
        }

        // Adaptive error estimation
        double error_sum = 0.0;
        for (std::size_t idx = 0; idx < N; ++idx) {
            const double scale =
                options.atol
                + options.rtol
                * std::max(std::abs(state[idx]), std::abs(y5[idx]));
            if (scale == 0.0) {
                continue;
            }
            const double normalized_error = (y5[idx] - y4[idx]) / scale;
            error_sum += normalized_error * normalized_error;
        }

        const double error = std::sqrt(error_sum / static_cast<double>(N));

        if (error <= 1.0) {
            state = y5;
            t += h;
            ++stats.accepted_steps;

            double factor = (error == 0.0)
                ? 2.0
                : SAFETY * std::pow(error, INV_P);
            factor = clamp_val(factor, 0.2, 5.0);
            h *= factor;
        } else {
            ++stats.rejected_steps;

            double factor = SAFETY * std::pow(error, INV_P);
            factor = clamp_val(factor, 0.1, 0.5);
            h = std::max(h * factor, options.h_min);

            if (h <= options.h_min && error > 1.0) {
                stats.success = false;
                return stats;
            }
        }

        h = clamp_val(h, options.h_min, options.h_max);
        ++iter_count;
    }

    stats.success = (t >= tf);
    return stats;
}

}  // namespace argos