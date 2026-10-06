from src.models.config import ModelConfig, NetworkType
from src.models.registry import build_from_cfg
from src.models.architectures import *
from src.models.wrapper import SpikingWrapper
from src.models.architectures.base import BaseModel

def _wrap_if_spiking(backbone, config: ModelConfig) -> object:
    if (
        config.network_type == NetworkType.SPIKING
        and not getattr(backbone, "manages_spiking_dynamics", False)
    ):
        return SpikingWrapper(backbone, config)
    return backbone

def build_model(config: ModelConfig):
    backbone = build_from_cfg(
        config.architecture,
        BACKBONE_REGISTRY,
        config=config,
        **config.model_params
    )
    
    if config.checkpoint_path and isinstance(backbone, BaseModel):
        backbone._build()
    
    return _wrap_if_spiking(backbone, config)

def build_task(config: ModelConfig, task: str, **task_kwargs):
    from src.tasks import TASK_REGISTRY
    return TASK_REGISTRY.get(task)(model_config=config, **task_kwargs)
