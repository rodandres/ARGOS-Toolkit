import numpy as np
from argos.sensors.sensor_base import SensorBase
from argos.general.dataclasses import SensorErrorModelConfig
from argos.general_tools import _as_3d_array, get_state_at
from argos.sensors.error_models import Bias, Quantization, RandomWalk, Saturation, WhiteNoise



class AbsolutePositionSensor(SensorBase):

    def __init__(self,
                 sample_rate_freq,                 
                 name: str = None,
                 error_model_configuration: SensorErrorModelConfig = SensorErrorModelConfig(),
                 target_name: str = None,
                 verbose=False):

        
        self.target_name = target_name

        error_models = []

        if error_model_configuration is not None:
            bias = error_model_configuration.bias
            noise_std = error_model_configuration.noise_std
            random_walk_std = error_model_configuration.random_walk_std
            saturation_limit = error_model_configuration.saturation_limit
            quantization_bits = error_model_configuration.quantization_bits
            
            if bias is not None:
                error_models.append(Bias(_as_3d_array(bias, "bias")))
            if noise_std is not None:
                error_models.append(WhiteNoise(_as_3d_array(noise_std, "noise_std")))
            if random_walk_std is not None:
                error_models.append(RandomWalk(_as_3d_array(random_walk_std, "random_walk_std")))
            if saturation_limit is not None:
                error_models.append(Saturation(_as_3d_array(saturation_limit, "saturation_limit")))
            if quantization_bits is not None:
                error_models.append(Quantization(_as_3d_array(saturation_limit, "saturation_limit"), quantization_bits))

        super().__init__(
            type="AbsolutePositionSensor",
            position=np.zeros(3),
            rotation=np.zeros(3),
            sample_rate_freq= sample_rate_freq,
            error_models=error_models,
            name=name,
            verbose=verbose
        )

    def get_ideal_measurement(self) -> np.ndarray:
        """
        Generate the ideal absolute position measurement.

        Returns
        -------
        np.ndarray
            Ideal absolute position measurement.
        """
        if self.target_name is not None:
            reference_state = get_state_at(
                            history=self.simulation_data.simulation_history,
                            spacecraft_name=self.target_name,
                            t=self.spacecraft_data.t
                        )
            return reference_state.position.copy()
        else:
            return self.spacecraft_data.true_state.position.copy()

class AbsoluteVelocitySensor(SensorBase):

    def __init__(self,
                 sample_rate_freq,                 
                 name: str = None,
                 error_model_configuration: SensorErrorModelConfig = SensorErrorModelConfig(),
                 target_name: str = None,
                 verbose=False):

        self.target_name = target_name

        error_models = []

        if error_model_configuration is not None:
            bias = error_model_configuration.bias
            noise_std = error_model_configuration.noise_std
            random_walk_std = error_model_configuration.random_walk_std
            saturation_limit = error_model_configuration.saturation_limit
            quantization_bits = error_model_configuration.quantization_bits

            if bias is not None:
                error_models.append(Bias(_as_3d_array(bias, "bias")))
            if noise_std is not None:
                error_models.append(WhiteNoise(_as_3d_array(noise_std, "noise_std")))
            if random_walk_std is not None:
                error_models.append(RandomWalk(_as_3d_array(random_walk_std, "random_walk_std")))
            if saturation_limit is not None:
                error_models.append(Saturation(_as_3d_array(saturation_limit, "saturation_limit")))
            if quantization_bits is not None:
                error_models.append(Quantization(_as_3d_array(saturation_limit, "saturation_limit"), quantization_bits))

        super().__init__(
            type="AbsoluteVelocitySensor",
            position=np.zeros(3),
            rotation=np.zeros(3),
            sample_rate_freq= sample_rate_freq,
            error_models=error_models,
            name=name,
            verbose=verbose
        )

    def get_ideal_measurement(self) -> np.ndarray:
        """
        Generate the ideal absolute velocity measurement.

        Returns
        -------
        np.ndarray
            Ideal absolute velocity measurement.
        """
        if self.target_name is not None:
            reference_state = get_state_at(
                            history=self.simulation_data.simulation_history,
                            spacecraft_name=self.target_name,
                            t=self.spacecraft_data.t
                        )
            return reference_state.velocity.copy()
        else:
            return self.spacecraft_data.true_state.velocity.copy()

class AbsoluteAccelerationSensor(SensorBase):
    
    def __init__(self,
                 sample_rate_freq,                 
                 name: str = None,
                 error_model_configuration: SensorErrorModelConfig = SensorErrorModelConfig(),
                 target_name: str = None,
                 verbose=False):

        
        self.target_name = target_name

        error_models = []

        if error_model_configuration is not None:
            bias = error_model_configuration.bias
            noise_std = error_model_configuration.noise_std
            random_walk_std = error_model_configuration.random_walk_std
            saturation_limit = error_model_configuration.saturation_limit
            quantization_bits = error_model_configuration.quantization_bits

            if bias is not None:
                error_models.append(Bias(_as_3d_array(bias, "bias")))
            if noise_std is not None:
                error_models.append(WhiteNoise(_as_3d_array(noise_std, "noise_std")))
            if random_walk_std is not None:
                error_models.append(RandomWalk(_as_3d_array(random_walk_std, "random_walk_std")))
            if saturation_limit is not None:
                error_models.append(Saturation(_as_3d_array(saturation_limit, "saturation_limit")))
            if quantization_bits is not None:
                error_models.append(Quantization(_as_3d_array(saturation_limit, "saturation_limit"), quantization_bits))

        super().__init__(
            type="AbsoluteAccelerationSensor",
            position=np.zeros(3),
            rotation=np.zeros(3),
            sample_rate_freq= sample_rate_freq,
            error_models=error_models,
            name=name,
            verbose=verbose
        )

    def get_ideal_measurement(self) -> np.ndarray:
        """
        Generate the ideal absolute acceleration measurement.

        Returns
        -------
        np.ndarray
            Ideal absolute acceleration measurement.
        """
        if self.target_name is not None:
            reference_state = get_state_at(
                            history=self.simulation_data.simulation_history,
                            spacecraft_name=self.target_name,
                            t=self.spacecraft_data.t
                        )
            return reference_state.acceleration.copy()
        else:
            return self.spacecraft_data.true_state.acceleration.copy()

class AbsoluteAttitudeSensor(SensorBase):

    def __init__(self,
                 sample_rate_freq,                 
                 name: str = None,
                 error_model_configuration: SensorErrorModelConfig = SensorErrorModelConfig(),
                 target_name: str = None,
                 verbose=False):

        
        self.target_name = target_name

        error_models = []

        if error_model_configuration is not None:
            bias = error_model_configuration.bias
            noise_std = error_model_configuration.noise_std
            random_walk_std = error_model_configuration.random_walk_std
            saturation_limit = error_model_configuration.saturation_limit
            quantization_bits = error_model_configuration.quantization_bits
            
            if bias is not None:
                error_models.append(Bias(_as_3d_array(bias, "bias")))
            if noise_std is not None:
                error_models.append(WhiteNoise(_as_3d_array(noise_std, "noise_std")))
            if random_walk_std is not None:
                error_models.append(RandomWalk(_as_3d_array(random_walk_std, "random_walk_std")))
            if saturation_limit is not None:
                error_models.append(Saturation(_as_3d_array(saturation_limit, "saturation_limit")))
            if quantization_bits is not None:
                error_models.append(Quantization(_as_3d_array(saturation_limit, "saturation_limit"), quantization_bits))

        super().__init__(
            type="AbsoluteAttitudeSensor",
            position=np.zeros(3),
            rotation=np.zeros(3),
            sample_rate_freq= sample_rate_freq,
            error_models=error_models,
            name=name,
            verbose=verbose
        )

    def get_ideal_measurement(self) -> np.ndarray:
        """
        Generate the ideal absolute attitude measurement.

        Returns
        -------
        np.ndarray
            Ideal absolute attitude measurement.
        """

        if self.target_name is not None:
            reference_state = get_state_at(
                            history=self.simulation_data.simulation_history,
                            spacecraft_name=self.target_name,
                            t=self.spacecraft_data.t
                        )
            return reference_state.attitude.copy()
        else:
            return self.spacecraft_data.true_state.attitude.copy()

class AbsoluteAngularVelocitySensor(SensorBase):

    def __init__(self,
                 sample_rate_freq,                 
                 name: str = None,
                 error_model_configuration: SensorErrorModelConfig = SensorErrorModelConfig(),
                 target_name: str = None,
                 verbose=False):

        
        self.target_name = target_name

        error_models = []

        if error_model_configuration is not None:
            bias = error_model_configuration.bias
            noise_std = error_model_configuration.noise_std
            random_walk_std = error_model_configuration.random_walk_std
            saturation_limit = error_model_configuration.saturation_limit
            quantization_bits = error_model_configuration.quantization_bits
            
            if bias is not None:
                error_models.append(Bias(_as_3d_array(bias, "bias")))
            if noise_std is not None:
                error_models.append(WhiteNoise(_as_3d_array(noise_std, "noise_std")))
            if random_walk_std is not None:
                error_models.append(RandomWalk(_as_3d_array(random_walk_std, "random_walk_std")))
            if saturation_limit is not None:
                error_models.append(Saturation(_as_3d_array(saturation_limit, "saturation_limit")))
            if quantization_bits is not None:
                error_models.append(Quantization(_as_3d_array(saturation_limit, "saturation_limit"), quantization_bits))

        super().__init__(
            type="AbsoluteAngularVelocitySensor",
            position=np.zeros(3),
            rotation=np.zeros(3),
            sample_rate_freq= sample_rate_freq,
            error_models=error_models,
            name=name,
            verbose=verbose
        )

    def get_ideal_measurement(self) -> np.ndarray:
        """
        Generate the ideal absolute angular velocity measurement.

        Returns
        -------
        np.ndarray
            Ideal absolute angular velocity measurement.
        """
        if self.target_name is not None:
            reference_state = get_state_at(
                history=self.simulation_data.simulation_history,
                spacecraft_name=self.target_name,
                t=self.spacecraft_data.t
            )
            return reference_state.angular_velocity.copy()
        else:
            return self.spacecraft_data.true_state.angular_velocity.copy()

class AbsoluteAngularAccelerationSensor(SensorBase):
    
    def __init__(self,
                 sample_rate_freq,                 
                 name: str = None,
                 error_model_configuration: SensorErrorModelConfig = SensorErrorModelConfig(),                 
                 target_name: str = None,
                 verbose=False):

        
        self.target_name = target_name

        error_models = []

        if error_model_configuration is not None:
            bias = error_model_configuration.bias
            noise_std = error_model_configuration.noise_std
            random_walk_std = error_model_configuration.random_walk_std
            saturation_limit = error_model_configuration.saturation_limit
            quantization_bits = error_model_configuration.quantization_bits
            
            if bias is not None:
                error_models.append(Bias(_as_3d_array(bias, "bias")))
            if noise_std is not None:
                error_models.append(WhiteNoise(_as_3d_array(noise_std, "noise_std")))
            if random_walk_std is not None:
                error_models.append(RandomWalk(_as_3d_array(random_walk_std, "random_walk_std")))
            if saturation_limit is not None:
                error_models.append(Saturation(_as_3d_array(saturation_limit, "saturation_limit")))
            if quantization_bits is not None:
                error_models.append(Quantization(_as_3d_array(saturation_limit, "saturation_limit"), quantization_bits))


        super().__init__(
            type="AbsoluteAngularAccelerationSensor",
            position=np.zeros(3),
            rotation=np.zeros(3),
            sample_rate_freq= sample_rate_freq,
            error_models=error_models,
            name=name,
            verbose=verbose
        )

    def get_ideal_measurement(self) -> np.ndarray:
        """
        Generate the ideal absolute angular acceleration measurement.

        Returns
        -------
        np.ndarray
            Ideal absolute angular acceleration measurement.
        """
        if self.target_name is not None:
            reference_state = get_state_at(
                history=self.simulation_data.simulation_history,
                spacecraft_name=self.target_name,
                t=self.spacecraft_data.t
            )
            return reference_state.angular_acceleration.copy()
        else:
            return self.spacecraft_data.true_state.angular_acceleration.copy()