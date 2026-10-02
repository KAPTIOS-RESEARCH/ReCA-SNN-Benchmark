from typing import Union, Tuple, Optional
from enum import Enum
from dataclasses import dataclass, field

class DimensionType(Enum):
    TWO_D = "2d"
    THREE_D = "3d"

class ConvType(Enum):
    STANDARD = "standard"
    DEPTHWISE = "depthwise_separable"
    AXIAL_DW = "axial_dw"

class NormType(Enum):
    BATCH = "batch"
    GROUP = "group"
    INSTANCE = "instance"
    LAYER = "layer"
    NONE = "none"

class PoolType(Enum):
    MAX = "max_pooling"
    AVG = "avg_pooling"
    ADAPTIVE_AVG = "adaptive_avg_pooling"
    
class NetworkType(Enum):
    STANDARD = "ann"
    SPIKING = "snn"

class SNNReadout(Enum):
    #: Mean of the backbone's per-timestep output over T
    RATE = "rate"
    #: Final state of a non-spiking integrator (LIFNode, v_threshold=inf)
    MEMBRANE = "membrane"

@dataclass
class SNNConfig:
    n_steps: int = 2
    readout: Union[SNNReadout, str] = SNNReadout.RATE
    mpp_std: float = 0.0
    channel_as_time: bool = False

    def __post_init__(self):
        if isinstance(self.readout, str):
            try:
                self.readout = SNNReadout(self.readout)
            except ValueError:
                valid_values = [e.value for e in SNNReadout]
                raise ValueError(
                    f"Invalid value '{self.readout}' for readout. Must be one of {valid_values}"
                )

@dataclass
class ModelConfig:
    in_channels: int
    out_channels: int
    input_shape: Tuple[int, ...]
    architecture: str
    dimensions: Union[DimensionType, str]
    conv_type: Union[ConvType, str]
    norm_type: Union[NormType, str]
    pool_type: Union[PoolType, str]
    network_type: Union[NetworkType, str]
    activation_params: dict = field(default_factory=dict)
    model_params: dict = field(default_factory=dict)
    snn_config: SNNConfig = field(default_factory=SNNConfig)
    checkpoint_path: Optional[str] = None
    
    def __post_init__(self):
        if isinstance(self.snn_config, dict):
            self.snn_config = SNNConfig(**self.snn_config)

        if self.input_shape is not None and len(self.input_shape) >= 2:
            if self.input_shape[1] != self.in_channels:
                self.input_shape = (
                    self.input_shape[0],
                    self.in_channels,
                    *self.input_shape[2:],
                )

        conversions = {
            'dimensions': DimensionType,
            'conv_type': ConvType,
            'norm_type': NormType,
            'pool_type': PoolType,
            'network_type': NetworkType
        }
        for field_name, enum_class in conversions.items():
            value = getattr(self, field_name)
            if isinstance(value, str):
                try:
                    setattr(self, field_name, enum_class(value))
                except ValueError:
                    valid_values = [e.value for e in enum_class]
                    raise ValueError(
                        f"Invalid value '{value}' for {field_name}. "
                        f"Must be one of {valid_values}"
                    )

        if self.input_shape is not None:
            spatial_dims = 3 if self.dimensions == DimensionType.THREE_D else 2
            if len(self.input_shape) != spatial_dims + 2:
                raise ValueError(
                    f"input_shape {tuple(self.input_shape)} has {len(self.input_shape) - 2} spatial "
                    f"dims but dimensions='{self.dimensions.value}' expects {spatial_dims}; "
                    "set `dimensions` to match the dataset (e.g. 3d for the MedMNIST *3D subsets)."
                )