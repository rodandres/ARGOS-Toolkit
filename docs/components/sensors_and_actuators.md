<span class="argos-kicker">BUILT-IN COMPONENTS <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">SENSORS &amp; ACTUATORS</span></span>

# Sensors & Actuators

Sensors measure the spacecraft's motion at a chosen sampling frequency (in Hz), and actuators turn controller commands into physical forces and torques in the spacecraft body frame.

---

## Actuators

### `RCSThruster`

`RCSThruster` models a Reaction Control System thruster with realistic **Pulse-Width Modulation (PWM)** or **bang-bang** firing logic, minimum impulse bit (`minimum_on_time`), activation deadband (`activation_threshold`), and optional fault injection.

- **Full 3D placement**: specify `position` (lever arm from CG in meters) and `direction` (unit vector) so ARGOS computes torque automatically as $\boldsymbol{\tau} = \mathbf{r} \times \mathbf{F}$.
- **Preliminary design mode**: if you only want pure attitude torque without modeling exact thruster geometry, set `nominal_thrust=0.0` and `override_torque_value=<N·m>`.

```python
import numpy as np
from argos.actuators.RCS import RCSThruster

# Pure-torque RCS thruster (useful for early attitude-control design)
rcs_x_pos = RCSThruster(
    name="RCS_X_pos",
    nominal_thrust=0.0,
    direction=np.array([1.0, 0.0, 0.0]),
    override_torque_value=300.0,   # N*m
    modulation_window=0.1,         # PWM window [s]
    minimum_on_time=0.01,          # Minimum firing pulse [s]
    activation_threshold=0.0,
)

# Full 6-DOF RCS thruster mounted 1.5 m from CG
rcs_6dof = RCSThruster(
    name="RCS_Aft_PosY",
    nominal_thrust=22.0,           # N
    position=np.array([-1.5, 0.0, 0.0]),
    direction=np.array([0.0, 1.0, 0.0]),
    modulation_window=0.1,
    minimum_on_time=0.01,
)
```

!!! tip "Automatic C++ Acceleration"
    When a spacecraft uses `RCSThruster` instances, ARGOS automatically batches them inside a compiled C++ thruster bank, you get C++ speed with zero extra configuration.

---

## Sensors

### `AbsoluteSensor`

Returns the spacecraft's true state (position, velocity, acceleration, attitude, angular velocity, angular acceleration) and, when `target_name` is set on the spacecraft, the target's state as well. Ideal for testing guidance and control laws before adding realistic sensor noise.

```python
from argos.sensors.generic_sensor import AbsoluteSensor

# Sample at 100 Hz
abs_sensor = AbsoluteSensor(sample_rate_freq=100.0, name="AbsSensor", verbose=False)
```

### Individual Absolute Sensors

If your navigation filter only needs specific channels (or different rates per channel), `argos.sensors.absolute_sensors` provides dedicated single-quantity sensors:

- `AbsolutePositionSensor`
- `AbsoluteVelocitySensor`
- `AbsoluteAccelerationSensor`
- `AbsoluteAttitudeSensor`
- `AbsoluteAngularVelocitySensor`
- `AbsoluteAngularAccelerationSensor`

### Inertial Sensors (`Accelerometer` & `Gyroscope`)

Model realistic IMU measurements expressed in the sensor's mounting frame, accounting for mounting offset (`position`), mounting orientation (`rotation_quat`), lever-arm tangential/centripetal accelerations, and composable error models:

```python
import numpy as np
from argos.sensors.error_models import Bias, WhiteNoise
from argos.sensors.inertial_sensors import Accelerometer, Gyroscope

accel = Accelerometer(
    sample_rate_freq=100.0,
    position=np.array([0.2, 0.0, 0.0]),
    error_models=[Bias(bias=np.array([1e-4, -1e-4, 2e-4])), WhiteNoise(noise_std=5e-4)],
    name="IMU_Accel",
)

gyro = Gyroscope(
    sample_rate_freq=100.0,
    error_models=[WhiteNoise(noise_std=1e-5)],
    name="IMU_Gyro",
)
```

### Generic Noisy Sensors & Error Models

- **`GaussianStdSensor`** & **`GaussianCovarianceSensor`** (`argos.sensors.generic_sensor`): base helpers for adding uncorrelated or correlated Gaussian measurement noise.
- **Composable Error Models** (`argos.sensors.error_models`): stack any combination on a sensor:
  - `Bias`, constant offset
  - `WhiteNoise`, zero-mean Gaussian noise
  - `RandomWalk`, drifting bias over time
  - `Saturation`, hard measurement clamping
  - `Quantization`, finite bit-depth ADC rounding
