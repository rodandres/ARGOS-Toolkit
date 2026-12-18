<span class="argos-kicker">BUILT-IN COMPONENTS <span class="argos-kicker-sep">&middot;</span> <span class="argos-kicker-sub">READY-TO-USE MODELS</span></span>

# Built-in Components

ARGOS ships with a growing collection of ready-to-use dynamics, hardware, GNC, and mission components so you can assemble realistic 6-DOF simulations without writing everything from scratch.

The current release focuses on astrodynamics and spacecraft GNC (orbital, Newtonian, rigid-body attitude, IMU, and RCS models), while every subsystem is built on extensible base classes (`EnvironmentBase`, `TranslationalPropagatorBase`, `RotationalPropagatorBase`, `SensorBase`, `ActuatorBase`, and GNC bases) designed to grow and support GNC experimentation across other aerospace domains.

<div class="argos-card-grid">
  <div class="argos-card">
    <span class="argos-kicker">DYNAMICS</span>
    <h3>Environment &amp; Propagators</h3>
    <p>Orbital models (Two-Body, CR3BP, Newtonian), rigid-body quaternion rotation, and RK45 solvers.</p>
    <a href="environment_and_propagators/">Explore Dynamics →</a>
  </div>
  <div class="argos-card">
    <span class="argos-kicker">HARDWARE</span>
    <h3>Sensors &amp; Actuators</h3>
    <p>PWM / bang-bang RCS thrusters, IMUs (Accelerometer &amp; Gyroscope), absolute sensors, and noise models.</p>
    <a href="sensors_and_actuators/">Explore Hardware →</a>
  </div>
  <div class="argos-card">
    <span class="argos-kicker">GNC</span>
    <h3>Navigation, Guidance &amp; Control</h3>
    <p>Ideal navigation, constant guidance, PD attitude &amp; 6-DOF controllers, RCS allocators, and custom wrappers.</p>
    <a href="gnc_laws/">Explore GNC Laws →</a>
  </div>
  <div class="argos-card">
    <span class="argos-kicker">OPERATIONS</span>
    <h3>Transitions, Maneuvers &amp; Faults</h3>
    <p>Time/range/velocity phase triggers, impulsive delta-v burns, and actuator/sensor failure modes.</p>
    <a href="missions_and_faults/">Explore Operations →</a>
  </div>
</div>

---

## Quick Reference Catalog

| Category | Built-in Classes | Where to Import |
|---|---|---|
| **Environment** | `ClassicalEnvironment` | `argos.environments.environments` |
| **Propagators** | `NativeTranslationalPropagator`, `NativeRotationalPropagator` | `argos.propagators.native_propagator` |
| **Actuators** | `RCSThruster` | `argos.actuators.RCS` |
| **Sensors** | `AbsoluteSensor`, `Accelerometer`, `Gyroscope`, `AbsolutePositionSensor`, `AbsoluteVelocitySensor`, `AbsoluteAttitudeSensor`, `AbsoluteAngularVelocitySensor`, `GaussianStdSensor`, `GaussianCovarianceSensor` | `argos.sensors.*` |
| **Error Models** | `Bias`, `WhiteNoise`, `RandomWalk`, `Saturation`, `Quantization` | `argos.sensors.error_models` |
| **Navigation** | `IdealNavigation`, `CustomNavigation`, `NavigationPlaceholder` | `argos.navigation.basic_laws` |
| **Guidance** | `ConstantReferenceGuidance`, `CustomGuidanceLaw`, `GuidancePlaceholder` | `argos.guidance.basic_laws` |
| **Controllers** | `PDAttitudeController`, `PDController`, `CustomController`, `ControllerPlaceholder` | `argos.controllers.*` |
| **Allocators** | `BasicRCSAllocator`, `MultiRCSAllocator`, `CustomControlAllocator`, `ControlAllocatorPlaceholder` | `argos.controllers.basic_laws` |
| **Transitions** | `TimeTransition`, `PhaseDurationTransition`, `RelativeDistanceTransition`, `RelativeVelocityTransition`, `AllOfTransition`, `AnyOfTransition` | `argos.core.transitions` |
| **Maneuvers** | `ImpulsiveManeuver` | `argos.maneuvers.impulsive_maneuver` |
| **Fault Modes** | `RCSThrusterCompleteLoss`, `RCSThrusterPartialLoss`, `RCSThrusterStuck`, `SensorStuck`, `AbsoluteSensorCompleteLoss`, `AbsoluteSensorIncreasedNoise`, `AbsoluteSensorDelayedMeasurement`, `AbsoluteSensorStuckMeasurement`, `AbsoluteSensorIntermittentLoss` | `argos.faults.*` |
