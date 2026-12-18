<span class="argos-kicker">USER GUIDE <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">HOW ARGOS WORKS</span></span>

# How ARGOS Works

Before building complex missions, it helps to understand how ARGOS organizes a simulation, what happens on each time step, and a few important conventions to keep in mind.

---

## The Building Blocks of a Simulation

While ARGOS's built-in models currently focus on astrodynamics and spacecraft GNC, its core 6-DOF architecture is modular and designed to extend naturally to GNC experimentation in other aerospace domains. When you build a scenario, you assemble five main pieces:

1. **Environment (`EnvironmentBase` / `ClassicalEnvironment`)**: Provides the shared physical environment and external disturbances for all vehicles in the scenario.
2. **Vehicle (`Spacecraft` via `sim.add_spacecraft(...)`)**: Represents an individual simulated vehicle with its mass, inertia tensor, initial 6-DOF state, sensors, actuators, mission manager, and optional fault events. You can add as many vehicles as you need.
3. **Mission Phases (`MissionPhase`)**: Defines *what the vehicle is doing* during a segment of the mission, including which propagators are active, which GNC laws are running, and how fast each one updates.
4. **Mission Manager (`MissionManager`)**: Switches smoothly between `MissionPhase`s when transition conditions are met (such as elapsed time, relative distance, velocity, or custom logic) and executes scheduled `ImpulsiveManeuver` events.
5. **Simulation (`Simulation`)**: Coordinates the clock across all vehicles, runs the simulation loop, and saves telemetry cleanly to disk so you can plot and analyze results afterward.

---

## What Happens on Every Simulation Step

Even when you have multiple spacecraft running at different step sizes, `Simulation.simulate()` always advances whichever spacecraft is earliest in simulation time. On each tick for that spacecraft, ARGOS runs the following sequence:

```mermaid
flowchart TD
    S1["1. Check Mission Phase Transitions"] --> S2["2. Update Active Fault Events"]
    S2 --> S3["3. Apply Due Impulsive Burns"]
    S3 --> S4["4. Run GNC Loop (When Due)"]
    S4 --> S5["5. Propagate Orbit &amp; Attitude"]
    S5 --> S6["6. Record Telemetry &amp; Advance Clock"]
```

Inside **Step 4 (the GNC Loop)**, each stage runs only when its own update period (`dt_nav`, `dt_guid`, `dt_control`) is due:

1. **Sensors** sample the spacecraft's motion at their configured `sample_rate_freq` (Hz), applying any noise models or active sensor faults.
2. **Navigation** estimates the spacecraft (and target) state from the sensor readings.
3. **Guidance** computes the desired reference trajectory or attitude.
4. **Controller** calculates the required force and/or torque to track the reference.
5. **Control Allocator** distributes that force/torque across your actuators.
6. **Actuators** compute the actual physical force and torque produced (including PWM pulsing, deadbands, and any actuator faults) in the spacecraft body frame.

---

## Important Things to Keep in Mind

Keeping these conventions in mind will save you time and prevent subtle bugs:

### 1. Strict SI Units Everywhere

!!! warning "Always Use SI Units in Simulations"
    Every quantity you pass to `Simulation`, `Spacecraft`, propagators, sensors, actuators, and controllers must be in **SI units**:
    - Distance / Position: **meters (`m`)**
    - Time: **seconds (`s`)**
    - Mass: **kilograms (`kg`)**
    - Angles / Angular rates: **radians (`rad`)**, **radians per second (`rad/s`)**
    - Force / Torque: **Newtons (`N`)**, **Newton-meters (`N·m`)**

    The only exception is the standalone **[Cislunar Astrodynamics](cislunar_astrodynamics.md)** module, which uses canonical normalized CR3BP units. Always multiply by `LENGTH_FACTOR` and `TIME_FACTOR_SEC` before passing a CR3BP orbit into `Simulation`.

### 2. Quaternions Are Scalar-Last

All attitude quaternions in ARGOS follow the **scalar-last** convention:

$$\mathbf{q} = [q_x,\; q_y,\; q_z,\; q_w]$$

The identity quaternion (zero rotation) is `[0, 0, 0, 1]`. This matches `scipy.spatial.transform.Rotation` and ARGOS's built-in helper functions in `argos.math` (`quaternion_from_euler`, `quaternion_to_DCM`, `DCM_to_quaternion`).

### 3. Choose Compatible Update Rates (`dt`)

Inside a `MissionPhase`, you can run dynamics propagation faster than control, and control faster than guidance, just like real flight software:

```python
phase = MissionPhase(
    name="Attitude Control",
    navigation=nav,
    guidance=guid,
    controller=ctrl,
    allocator=alloc,
    rotational_model=rot_prop,
    dt_propagation=0.01,  # 100 Hz dynamics
    dt_nav=0.1,           #  10 Hz navigation
    dt_control=0.1,       #  10 Hz control
    dt_guid=1.0,          #   1 Hz guidance
)
```

!!! tip "Multi-Rate Rules of Thumb"
    - Make `dt_nav`, `dt_control`, and `dt_guid` **clean integer multiples** of `dt_propagation`.
    - Set your sensor `sample_rate_freq` (in Hz) to at least `1 / dt_nav` so navigation always receives fresh measurements.

### 4. Reference Frames

State variables, control outputs, and actuator forces carry explicit reference frames (`BODY_frame`, `ENU_inertial_frame`, `CR3BP_frame`). Actuators always apply forces and torques in `BODY_frame`, and ARGOS automatically rotates them into the propagation frame as the spacecraft turns.
