#pragma once

#include "../solvers/rk45.hpp"

#include <array>
#include <string>

namespace argos {

using Vector3 = std::array<double, 3>;
using Vector4 = std::array<double, 4>;
using Matrix3 = std::array<std::array<double, 3>, 3>;

struct TranslationalStepResult {
    Vector3 position;
    Vector3 velocity;
    Vector3 acceleration;
    RK45StepStats stats;
};

struct RotationalStepResult {
    Vector4 attitude;
    Vector3 angular_velocity;
    Vector3 angular_acceleration;
    RK45StepStats stats;
};

/**
 * Propagate translational spacecraft dynamics using the
 * native C++ RK45 solver.
 *
 * The propagator is responsible for connecting the physical
 * configuration to the generic RK45 solver.
 *
 * The RK45 solver itself remains agnostic to the physical model.
 */
RK45Result propagate_translational(
    const State& initial_state,

    double t0,
    double tf,

    double mass,

    const Vector3& applied_force,
    const Vector3& disturbance_force,

    const std::string& dynamics_model,
    const std::string& orbital_model,

    double mu,
    double length_factor,
    double time_factor,

    const RK45Options& options
);

State evaluate_translational_dynamics(
    const State& state,
    double t,
    double mass,
    const Vector3& applied_force,
    const Vector3& disturbance_force,
    const std::string& dynamics_model,
    const std::string& orbital_model,
    double mu,
    double length_factor,
    double time_factor
);

/**
 * Propagate rotational spacecraft dynamics using the
 * native C++ RK45 solver.
 *
 * The propagator connects the rotational physical model
 * to the generic RK45 solver.
 */
RK45Result propagate_rotational(
    const State& initial_state,

    double t0,
    double tf,

    const Matrix3& inertia_matrix,
    const Matrix3& inverse_inertia_matrix,

    const Vector3& applied_torque,
    const Vector3& disturbance_torque,

    const std::string& dynamics_model,

    const RK45Options& options
);


State evaluate_rotational_dynamics(
    const State& state,
    double t,

    const Matrix3& inertia_matrix,
    const Matrix3& inverse_inertia_matrix,

    const Vector3& applied_torque,
    const Vector3& disturbance_torque,

    const std::string& dynamics_model
);

/**
 * Fast zero-allocation single-interval translational stepper.
 * Integrates [r, v] from t0 to tf and evaluates final acceleration at tf.
 */
TranslationalStepResult step_translational(
    const Vector3& position,
    const Vector3& velocity,
    double t0,
    double tf,
    double mass,
    const Vector3& applied_force,
    const Vector3& disturbance_force,
    int orbital_model_code,
    double mu,
    double length_factor,
    double time_factor,
    const RK45Options& options
);

/**
 * Fast zero-allocation single-interval rotational stepper.
 * Integrates [q, omega] from t0 to tf, normalizes q, and evaluates
 * final angular acceleration at tf.
 */
RotationalStepResult step_rotational(
    const Vector4& attitude,
    const Vector3& angular_velocity,
    double t0,
    double tf,
    const Matrix3& inertia_matrix,
    const Matrix3& inverse_inertia_matrix,
    const Vector3& applied_torque,
    const Vector3& disturbance_torque,
    const RK45Options& options
);

}  // namespace argos