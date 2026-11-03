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
                 verbose=False):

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
        
        sc_pos_sensor = AbsolutePositionSensor(name= self.name + "_Position",
                                               sample_rate_freq=1/self.sample_rate_sec,
                                               error_model_configuration=self.error_model_config.sc_position_error_model_config,
                                               verbose=self.verbose)
        sc_vel_sensor = AbsoluteVelocitySensor(name= self.name + "_Velocity",
                                               sample_rate_freq=1/self.sample_rate_sec,
                                               error_model_configuration=self.error_model_config.sc_velocity_error_model_config,
                                               verbose=self.verbose)
        sc_acc_sensor = AbsoluteAccelerationSensor(name= self.name + "_Acceleration",
                                                   sample_rate_freq=1/self.sample_rate_sec,
                                                   error_model_configuration=self.error_model_config.sc_acceleration_error_model_config,
                                                   verbose=self.verbose)
        sc_att_sensor = AbsoluteAttitudeSensor(name= self.name + "_Attitude",
                                               sample_rate_freq=1/self.sample_rate_sec,
                                               error_model_configuration=self.error_model_config.sc_attitude_error_model_config,
                                               verbose=self.verbose)
        sc_ang_vel_sensor = AbsoluteAngularVelocitySensor(name= self.name + "_Angular_Velocity",
                                                          sample_rate_freq=1/self.sample_rate_sec,
                                                          error_model_configuration=self.error_model_config.sc_angular_velocity_error_model_config,
                                                          verbose=self.verbose)
        sc_ang_acc_sensor = AbsoluteAngularAccelerationSensor(name= self.name + "_Angular_Acceleration",
                                                              sample_rate_freq=1/self.sample_rate_sec,
                                                              error_model_configuration=self.error_model_config.sc_angular_acceleration_error_model_config,
                                                              verbose=self.verbose)

        sensors_dict = {
            "SC Position": sc_pos_sensor,
            "SC Velocity": sc_vel_sensor,
            "SC Acceleration": sc_acc_sensor,
            "SC Attitude": sc_att_sensor,
            "SC Angular Velocity": sc_ang_vel_sensor,
            "SC Angular Acceleration": sc_ang_acc_sensor
        }

        self.sensors_dict = sensors_dict

        self.target_sensors_created = False
        self.parameters_initialized = False

    def _init_sensors_parameters(self):
        for sensor in self.sensors_dict.values():
            sensor.parent_spacecraft = self.parent_spacecraft
            sensor.spacecraft_data = self.spacecraft_data
            sensor.spacecraft_transform_manager = self.spacecraft_transform_manager
            sensor.simulation_data = self.simulation_data

        self.parameters_initialized = True

    def _create_and_add_target_sensors(self):
        if self.reference_spacecraft_name is not None:
            target_pos_sensor = AbsolutePositionSensor(name= self.name + "_Target_Position",
                                                    sample_rate_freq=1/self.sample_rate_sec,
                                                    error_model_configuration=self.error_model_config.target_position_error_model_config,
                                                    target_name=self.reference_spacecraft_name,
                                                    verbose=self.verbose)
            target_vel_sensor = AbsoluteVelocitySensor(name= self.name + "_Target_Velocity",
                                                    sample_rate_freq=1/self.sample_rate_sec,
                                                    error_model_configuration=self.error_model_config.target_velocity_error_model_config,
                                                    target_name=self.reference_spacecraft_name,
                                                    verbose=self.verbose)
            target_acc_sensor = AbsoluteAccelerationSensor(name= self.name + "_Target_Acceleration",
                                                    sample_rate_freq=1/self.sample_rate_sec,
                                                    error_model_configuration=self.error_model_config.target_acceleration_error_model_config,
                                                    target_name=self.reference_spacecraft_name,
                                                    verbose=self.verbose)
            target_att_sensor = AbsoluteAttitudeSensor(name= self.name + "_Target_Attitude",
                                                    sample_rate_freq=1/self.sample_rate_sec,
                                                    error_model_configuration=self.error_model_config.target_attitude_error_model_config,
                                                    target_name=self.reference_spacecraft_name,
                                                    verbose=self.verbose)
            target_ang_vel_sensor = AbsoluteAngularVelocitySensor(name= self.name + "_Target_Angular_Velocity",
                                                    sample_rate_freq=1/self.sample_rate_sec,
                                                    error_model_configuration=self.error_model_config.target_angular_velocity_error_model_config,
                                                    target_name=self.reference_spacecraft_name,
                                                    verbose=self.verbose)
            target_ang_acc_sensor = AbsoluteAngularAccelerationSensor(name= self.name + "_Target_Angular_Acceleration",
                                                    sample_rate_freq=1/self.sample_rate_sec,
                                                    error_model_configuration=self.error_model_config.target_angular_acceleration_error_model_config,
                                                    target_name=self.reference_spacecraft_name,
                                                    verbose=self.verbose)
            

        if self.reference_spacecraft_name is not None: 
            self.sensors_dict["Target Position"] = target_pos_sensor
            self.sensors_dict["Target Velocity"] = target_vel_sensor
            self.sensors_dict["Target Acceleration"] = target_acc_sensor
            self.sensors_dict["Target Attitude"] = target_att_sensor
            self.sensors_dict["Target Angular Velocity"] = target_ang_vel_sensor
            self.sensors_dict["Target Angular Acceleration"] = target_ang_acc_sensor                        

        self.target_sensors_created = True
        self._init_sensors_parameters()
    
    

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

        if not self.parameters_initialized:
            self._init_sensors_parameters()

        parent_spacecraft_data_to_return = (            
            self.sensors_dict["SC Position"].get_ideal_measurement(),
            self.sensors_dict["SC Velocity"].get_ideal_measurement(),
            self.sensors_dict["SC Acceleration"].get_ideal_measurement(),
            self.sensors_dict["SC Attitude"].get_ideal_measurement(),
            self.sensors_dict["SC Angular Velocity"].get_ideal_measurement(),
            self.sensors_dict["SC Angular Acceleration"].get_ideal_measurement()            
        )

        reference_spacecraft_data_to_return = None
        self.reference_spacecraft_name = self.spacecraft_data.target_name

        if self.reference_spacecraft_name is not None:
            if not self.target_sensors_created:
                self._create_and_add_target_sensors()

            reference_spacecraft_data_to_return = (            
                self.sensors_dict["Target Position"].get_ideal_measurement(),
                self.sensors_dict["Target Velocity"].get_ideal_measurement(),
                self.sensors_dict["Target Acceleration"].get_ideal_measurement(),
                self.sensors_dict["Target Attitude"].get_ideal_measurement(),
                self.sensors_dict["Target Angular Velocity"].get_ideal_measurement(),
                self.sensors_dict["Target Angular Acceleration"].get_ideal_measurement()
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
    