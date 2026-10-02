import torch.nn
from src.models.config import NetworkType, ModelConfig

class LayerProvider:
    @staticmethod
    def get_backend_class(config: ModelConfig, name: str):
        if config.network_type == NetworkType.SPIKING:
            from spikingjelly.activation_based import layer
            # Layers spikingjelly does not wrap (e.g. InstanceNorm2d) are
            # stateless per timestep, so the plain torch module is correct in
            # the single-step mode SpikingWrapper drives.
            return getattr(layer, name, None) or getattr(torch.nn, name)
        return getattr(torch.nn, name)
