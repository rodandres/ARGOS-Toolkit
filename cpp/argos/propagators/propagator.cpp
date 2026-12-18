#include "propagator.hpp"

#include "dynamic_models.hpp"
#include "dynamics_factory.hpp"

#include <cmath>
#include <stdexcept>

namespace argos {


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
)
{
    // -------------------------------------------------------------------------
    // Resolve the physical dynamics.
    //
    // The factory creates a native C++ DynamicsFunction. After this point,
    // the RK45 solver never needs to cross the Python/C++ boundary.
    // -------------------------------------------------------------------------

    DynamicsFunction dynamics =
        make_translational_dynamics(
            dynamics_model,

            mass,
            applied_force,
            disturbance_force,

            orbital_model,

            mu,
            length_factor,
            time_factor
        );


    // -------------------------------------------------------------------------
    // Integrate using the generic C++ RK45 solver.
    // -------------------------------------------------------------------------

    return integrate_rk45(
        dynamics,

        t0,
        tf,

        initial_state,

        options
    );
}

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
)
{
    DynamicsFunction dynamics =
        make_translational_dynamics(
            dynamics_model,
            mass,
            applied_force,
            disturbance_force,
            orbital_model,
            mu,
            length_factor,
            time_factor
        );

    State derivative;

    dynamics(
        t,
        state,
        derivative
    );

    return derivative;
}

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
)
{
    // -------------------------------------------------------------------------
    // Resolve the physical dynamics.
    //
    // The factory creates a native C++ DynamicsFunction. After this point,
    // the RK45 solver never needs to cross the Python/C++ boundary.
    // -------------------------------------------------------------------------

    DynamicsFunction dynamics =
        make_rotational_dynamics(
            dynamics_model,

            inertia_matrix,
            inverse_inertia_matrix,

            applied_torque,
            disturbance_torque
        );


    // -------------------------------------------------------------------------
    // Integrate using the generic C++ RK45 solver.
    // -------------------------------------------------------------------------

    return integrate_rk45(
        dynamics,

        t0,
        tf,

        initial_state,

        options
    );
}


State evaluate_rotational_dynamics(
    const State& state,
    double t,

    const Matrix3& inertia_matrix,
    const Matrix3& inverse_inertia_matrix,

    const Vector3& applied_torque,
    const Vector3& disturbance_torque,

    const std::string& dynamics_model
)
{
    DynamicsFunction dynamics =
        make_rotational_dynamics(
            dynamics_model,

            inertia_matrix,
            inverse_inertia_matrix,

            applied_torque,
            disturbance_torque
        );

    State derivative;

    dynamics(
        t,
        state,
        derivative
    );

    return derivative;
}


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
)
{
    OrbitalModel orbital_model;
    switch (orbital_model_code) {
        case 0:
            orbital_model = OrbitalModel::NONE;
            break;
        case 1:
            orbital_model = OrbitalModel::REL2BP;
            break;
        case 2:
            orbital_model = OrbitalModel::CR3BP;
            break;
        default:
            throw std::invalid_argument(
                "Unsupported orbital_model_code: " + std::to_string(orbital_model_code)
            );
    }

    Vector3 external_acceleration = {0.0, 0.0, 0.0};
    if (mass > 0.0) {
        const double inv_mass = 1.0 / mass;
        external_acceleration = {
            (applied_force[0] + disturbance_force[0]) * inv_mass,
            (applied_force[1] + disturbance_force[1]) * inv_mass,
            (applied_force[2] + disturbance_force[2]) * inv_mass
        };
    }

    State6 state = {
        position[0], position[1], position[2],
        velocity[0], velocity[1], velocity[2]
    };

    auto dynamics = [&](double t, const State6& s, State6& deriv) {
        newton_fixed(
            t,
            s,
            external_acceleration,
            orbital_model,
            mu,
            length_factor,
            time_factor,
            deriv
        );
    };

    const RK45StepStats stats = integrate_rk45_fixed<6>(
        dynamics,
        t0,
        tf,
        state,
        options
    );

    State6 final_deriv{};
    dynamics(tf, state, final_deriv);

    return {
        {state[0], state[1], state[2]},
        {state[3], state[4], state[5]},
        {final_deriv[3], final_deriv[4], final_deriv[5]},
        stats
    };
}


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
)
{
    const Vector3 total_torque = {
        applied_torque[0] + disturbance_torque[0],
        applied_torque[1] + disturbance_torque[1],
        applied_torque[2] + disturbance_torque[2]
    };

    State7 state = {
        attitude[0], attitude[1], attitude[2], attitude[3],
        angular_velocity[0], angular_velocity[1], angular_velocity[2]
    };

    auto dynamics = [&](double t, const State7& s, State7& deriv) {
        quaternion_dynamics_fixed(
            t,
            s,
            inertia_matrix,
            inverse_inertia_matrix,
            total_torque,
            deriv
        );
    };

    const RK45StepStats stats = integrate_rk45_fixed<7>(
        dynamics,
        t0,
        tf,
        state,
        options
    );

    // Normalize final attitude quaternion
    const double q_norm = std::sqrt(
        state[0] * state[0]
        + state[1] * state[1]
        + state[2] * state[2]
        + state[3] * state[3]
    );
    if (q_norm > 0.0) {
        const double inv_q = 1.0 / q_norm;
        state[0] *= inv_q;
        state[1] *= inv_q;
        state[2] *= inv_q;
        state[3] *= inv_q;
    }

    State7 final_deriv{};
    dynamics(tf, state, final_deriv);

    return {
        {state[0], state[1], state[2], state[3]},
        {state[4], state[5], state[6]},
        {final_deriv[4], final_deriv[5], final_deriv[6]},
        stats
    };
}

}  // namespace argos