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
    #: Mean of the backbone's per-timestep output over T -- cheap, but the
    #: backbone's final layer is a plain conv (not a neuron), so this is an
    #: average of independent instantaneous values with no memory across T.
    RATE = "rate"
    #: Final state of a non-spiking integrator (LIFNode, v_threshold=inf) fed
    #: the backbone's per-timestep output -- a leaky running integral across
    #: T, i.e. an actual membrane potential, for regression targets.
    MEMBRANE = "membrane"

@dataclass
class SNNConfig:
    #: Number of times the (repeated, static) input is replayed through the
    #: network. Ignored when `channel_as_time` is set -- there, T comes from
    #: the input's own shape instead of this count.
    n_steps: int = 2
    readout: Union[SNNReadout, str] = SNNReadout.RATE
    #: Std of Gaussian noise added to every LIFNode's membrane potential on
    #: each training-time forward, right after reset -- a training-time
    #: regularizer / neuromorphic-hardware-noise simulation. 0 disables it.
    mpp_std: float = 0.0
    #: Derive the timestep axis from the input itself instead of repeating a
    #: static image `n_steps` times: the depth axis for a 5-D volume
    #: [B, C, D, H, W], or the channel axis for a multi-channel 4-D image
    #: [B, C, H, W] (e.g. RGB). Each step is fed one depth slice or one
    #: channel plane, and per-step outputs are re-stacked along that same
    #: axis -- see `SpikingWrapper._forward_channel_as_time`. Incompatible
    #: with `readout=membrane`, which would collapse that axis instead.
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

        # `input_shape` spells the channel count out at index 1 (it drives
        # example_input_array and the ONNX export), but that width is a property
        # of the dataset, not something worth hand-maintaining: `in_channels` is
        # linked from the datamodule, and a cohort filter that drops an empty PTV
        # legitimately changes it. Take the linked value as authoritative and
        # correct the shape rather than demanding the two be edited in step --
        # only the spatial dims are the config's to choose.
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