import numpy as np

from argos.general_tools import _as_3d_array, get_state_at
from argos.sensors.error_models import Bias, Quantization, RandomWalk, Saturation, WhiteNoise
from argos.sensors.sensor_base import SensorBase
from argos.general.dataclasses import AbsoluteSensorErrorModelConfig
from argos.sensors.absolute_sensors import (AbsolutePositionSensor,
                                            AbsoluteVelocitySensor,
                                            AbsoluteAccelerationSensor,
                                            AbsoluteAttitudeSensor,
                                            AbsoluteAngularVelocitySensor,
                                            AbsoluteAngularAccelerationSensor
                                        )

class GaussianStdSensor(SensorBase):
    """
    Sensor model with independent Gaussian measurement noise.

    Each measurement component is corrupted by zero-mean Gaussian noise
    with the configured standard deviation.

    Parameters
    ----------
    noise_standard_deviation : float
        Standard deviation of the measurement noise.
    random_seed : int, optional
        Random seed used to initialize NumPy's random generator before
        generating each measurement.
    """
    def __init__(
        self,
        noise_standard_deviation: float,
        random_seed: int | None = None,        
    ):
        self.noise_standard_deviation = noise_standard_deviation
        self.random_seed = random_seed
        self.type = "TBD - GAUSSIAN_STD_SENSOR"  # Placeholder for sensor type, to be defined in subclasses

    def measure(self, true_state: np.ndarray) -> np.ndarray:
        """
        Generate a noisy measurement from a true state.

        Parameters
        ----------
        true_state : np.ndarray
            True state vector or measurement quantity.

        Returns
        -------
        np.ndarray
            Measurement corrupted by independent Gaussian noise.
        """

        # ==========================================================
        # Random generator initialization
        # ==========================================================

        if self.random_seed is not None:
            np.random.seed(
                self.random_seed
            )

        # ==========================================================
        # Gaussian measurement noise
        # ==========================================================

        measurement_noise = np.random.normal(
            loc=0.0,
            scale=self.noise_standard_deviation,
            size=true_state.shape,
        )

        return true_state + measurement_noise

    def get_ideal_measurement(self) -> np.ndarray:
        """
        Compute the ideal measurement for the sensor.

        Raises
        ------
        NotImplementedError
            Always raised because this generic sensor model does not define a
            specific ideal measurement.
        """
        # This method should be implemented in subclasses to return the ideal measurement based on the spacecraft and simulation data.
        raise NotImplementedError("Subclasses must implement this method.")

class GaussianCovarianceSensor(SensorBase):
    """
    Sensor model with correlated Gaussian measurement noise.

    Measurement noise is generated from a multivariate normal distribution
    defined by the configured covariance matrix.

    Parameters
    ----------
    noise_covariance : np.ndarray
        Covariance matrix of the measurement noise.
    random_seed : int, optional
        Random seed used to initialize NumPy's random generator before
        generating each measurement.
    """
    def __init__(
        self,
        noise_covariance: np.ndarray,
        random_seed: int | None = None,
    ):
        self.noise_covariance = noise_covariance
        self.random_seed = random_seed
        self.type = "TBD - GAUSSIAN_COV_SENSOR"  # Placeholder for sensor type, to be defined in subclasses

    def measure(self, true_state: np.ndarray) -> np.ndarray:
        """
        Generate a measurement corrupted by correlated Gaussian noise.

        Parameters
        ----------
        true_state : np.ndarray
            True state vector or measurement quantity.

        Returns
        -------
        np.ndarray
            Measurement corrupted by multivariate Gaussian noise.
        """
        # ==========================================================
        # Random generator initialization
        # ==========================================================

        if self.random_seed is not None:
            np.random.seed(
                self.random_seed
            )

        # ==========================================================
        # Correlated Gaussian measurement noise
        # ==========================================================

        measurement_noise = np.random.multivariate_normal(
            mean=np.zeros(
                len(true_state)
            ),
            cov=self.noise_covariance,
        )

        return true_state + measurement_noise
       
    def get_ideal_measurement(self) -> np.ndarray:
        """
        Get the ideal sensor measurement without any noise or errors.

        Parameters
        ----------
        spacecraft_data : SpacecraftData
            The current state of the spacecraft.
        simulation_data : SimulationData
            The current state of the simulation.

        Returns
        -------
        np.ndarray
            Ideal sensor measurement.
        """
        # This method should be implemented in subclasses to return the ideal measurement based on the spacecraft and simulation data.
        raise NotImplementedError("Subclasses must implement this method.")


class AbsoluteSensor(SensorBase):
    """
    Ideal absolute sensor providing spacecraft and target state data.

    The sensor returns the true state of the spacecraft and, when a target
    spacecraft is configured, the target state retrieved from the simulation
    history.
    
    Parameters
    ----------
    sample_rate_freq : float
        Sensor sampling frequency [Hz].
    name : str, optional
        Sensor identifier.
    verbose : bool, optional
        If True, print sensor information during initialization.
    """
    def __init__(self,
                 sample_rate_freq: float,
                 error_model_configuration:AbsoluteSensorErrorModelConfig  = AbsoluteSensorErrorModelConfig(),
                 name: str = None,
                 verbose=False,
                 use_cpp: bool = True,
                 random_seed: int | None = None):

        self._cpp_bank = None
        self._cpp_index = -1
        self.use_cpp = bool(use_cpp)
        self.random_seed = random_seed

        super().__init__(
            type="AbsoluteSensor",
            position=np.zeros(3),
            rotation=np.zeros(3),
            sample_rate_freq= sample_rate_freq,
            error_models=(),
            name=name,
            verbose=verbose
        )

        self.error_model_config = error_model_configuration

        config = self.error_model_config

        error_models = {}

        component_mapping = {
            "SC Position": config.sc_position_error_model_config,
            "SC Velocity": config.sc_velocity_error_model_config,
            "SC Acceleration": config.sc_acceleration_error_model_config,
            "SC Attitude": config.sc_attitude_error_model_config,
            "SC Angular Velocity": config.sc_angular_velocity_error_model_config,
            "SC Angular Acceleration": config.sc_angular_acceleration_error_model_config,

            "Target Position": config.target_position_error_model_config,
            "Target Velocity": config.target_velocity_error_model_config,
            "Target Acceleration": config.target_acceleration_error_model_config,
            "Target Attitude": config.target_attitude_error_model_config,
            "Target Angular Velocity": config.target_angular_velocity_error_model_config,
            "Target Angular Acceleration": config.target_angular_acceleration_error_model_config,
        }

        for component_name, model_config in component_mapping.items():

            models = []

            if model_config.bias is not None:
                models.append(Bias(model_config.bias))

            if model_config.noise_std is not None:
                models.append(WhiteNoise(model_config.noise_std))

            if model_config.random_walk_std is not None:
                models.append(RandomWalk(model_config.random_walk_std))

            if model_config.saturation_limit is not None:
                models.append(Saturation(model_config.saturation_limit))

            if model_config.quantization_bits is not None:
                if model_config.saturation_limit is None:
                    raise ValueError(
                        f"Quantization for '{component_name}' requires "
                        "a saturation_limit."
                    )

                models.append(
                    Quantization(
                        model_config.saturation_limit,
                        model_config.quantization_bits
                    )
                )

            if models:
                error_models[component_name] = models

        self.error_models = error_models

    @property
    def sample_rate_sec(self) -> float:
        return self._sample_rate_sec

    @sample_rate_sec.setter
    def sample_rate_sec(self, value: float) -> None:
        self._sample_rate_sec = value
        bank = getattr(self, "_cpp_bank", None)
        if bank is not None and self._cpp_index >= 0:
            bank.set_sample_rate_sec(self._cpp_index, float(value))

    @property
    def last_measurement_time(self) -> float:
        return self._last_measurement_time

    @last_measurement_time.setter
    def last_measurement_time(self, value: float) -> None:
        self._last_measurement_time = value
        bank = getattr(self, "_cpp_bank", None)
        if bank is not None and self._cpp_index >= 0:
            bank.set_last_measurement_time(self._cpp_index, float(value))

    def _component_error_configs(self) -> tuple:
        cfg = self.error_model_config
        return (
            cfg.sc_position_error_model_config,
            cfg.sc_velocity_error_model_config,
            cfg.sc_acceleration_error_model_config,
            cfg.sc_attitude_error_model_config,
            cfg.sc_angular_velocity_error_model_config,
            cfg.sc_angular_acceleration_error_model_config,
            cfg.target_position_error_model_config,
            cfg.target_velocity_error_model_config,
            cfg.target_acceleration_error_model_config,
            cfg.target_attitude_error_model_config,
            cfg.target_angular_velocity_error_model_config,
            cfg.target_angular_acceleration_error_model_config,
        )

    def _attach_cpp_bank(self, bank, index: int) -> None:
        self._cpp_bank = bank
        self._cpp_index = index

    def _detach_cpp_bank(self) -> None:
        self._cpp_bank = None
        self._cpp_index = -1
    

    def get_ideal_measurement(self) -> tuple:
        """
        Generate the ideal absolute measurement.

        The returned measurement contains the current spacecraft true state
        followed by the state of the configured target spacecraft. If no target
        is configured, a zero/default reference state is returned.        

        Returns
        -------
        tuple
            Tuple containing the spacecraft state data and the reference
            spacecraft state data. Each state is represented by position,
            velocity, acceleration, attitude, angular velocity, and angular
            acceleration.
        """
        

        parent_spacecraft_data_to_return = (
            self.spacecraft_data.true_state.position.copy(),
            self.spacecraft_data.true_state.velocity.copy(),
            self.spacecraft_data.true_state.acceleration.copy(),
            self.spacecraft_data.true_state.attitude.copy(),
            self.spacecraft_data.true_state.angular_velocity.copy(),
            self.spacecraft_data.true_state.angular_acceleration.copy(),
        )
         

        reference_spacecraft_data_to_return = None
        self.reference_spacecraft_name = self.spacecraft_data.target_name

        if self.reference_spacecraft_name is not None:            

            reference_state = get_state_at(history= self.simulation_data.simulation_history, spacecraft_name=self.reference_spacecraft_name, t=self.spacecraft_data.t)
            reference_spacecraft_data_to_return = (
                reference_state.position.copy(),
                reference_state.velocity.copy(),
                reference_state.acceleration.copy(),
                reference_state.attitude.copy(),
                reference_state.angular_velocity.copy(),
                reference_state.angular_acceleration.copy(),
            )        

        else:
            reference_spacecraft_data_to_return = (            
                np.zeros(3),
                np.zeros(3),
                np.zeros(3),
                np.array([0, 0, 0, 1]),
                np.zeros(3),
                np.zeros(3)
            )
                       
        return parent_spacecraft_data_to_return, reference_spacecraft_data_to_return

    def apply_error_models(self, measurement: tuple) -> tuple:
        """
        Apply configured error models to spacecraft and target measurements.

        Parameters
        ----------
        measurement : tuple
            Tuple containing spacecraft and target states. Each state contains:
            position, velocity, acceleration, attitude, angular velocity,
            and angular acceleration.

        Returns
        -------
        tuple
            Processed measurement preserving the original structure.
        """

        component_mapping = {
            (0, 0): "SC Position",
            (0, 1): "SC Velocity",
            (0, 2): "SC Acceleration",
            (0, 3): "SC Attitude",
            (0, 4): "SC Angular Velocity",
            (0, 5): "SC Angular Acceleration",

            (1, 0): "Target Position",
            (1, 1): "Target Velocity",
            (1, 2): "Target Acceleration",
            (1, 3): "Target Attitude",
            (1, 4): "Target Angular Velocity",
            (1, 5): "Target Angular Acceleration",
        }

        # Convert structure to mutable lists
        measurement = [
            list(measurement[0]),
            list(measurement[1])
        ]

        dt = self.spacecraft_data.current_propagation_dt

        for (sc_index, component_index), component_name in component_mapping.items():

            models = self.error_models.get(component_name)

            if models is None:
                continue

            component_measurement = measurement[sc_index][component_index]

            for error_model in models:                
                component_measurement = error_model.apply(
                    component_measurement,    
                )

            measurement[sc_index][component_index] = component_measurement

        # Reconstruct original structure
        return (
            tuple(measurement[0]),
            tuple(measurement[1])
        )