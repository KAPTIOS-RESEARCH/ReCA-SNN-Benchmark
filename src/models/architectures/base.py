import torch, logging
import torch.nn as nn
from pathlib import Path
from typing import Optional

class BaseModel(nn.Module):
    """
    Base class for all PyTorch models.
    Handles checkpoint loading/saving and pretrained weight management.
    """
    def __init__(self, checkpoint_path: Optional[str] = None):
        super().__init__()
        self.checkpoint_path = checkpoint_path
        
    def _build(self):
        if self.checkpoint_path is not None:
            self.load_checkpoint(self.checkpoint_path)

    def load_checkpoint(
        self,
        path: str,
        map_location: Optional[str] = None,
        strict: bool = True,
        key_prefix: Optional[str] = None,
    ) -> None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        checkpoint = torch.load(path, map_location=map_location or "cpu", weights_only=False)
        state_dict = checkpoint.get("state_dict", checkpoint)

        # Filter out non-model keys (like criterion parameters)
        model_keys = set(self.state_dict().keys())
        filtered_state_dict = {}
        
        for k, v in state_dict.items():
            # Only keep keys that could match model parameters after stripping prefix
            possible_key = k
            if k.startswith("model."):
                possible_key = k[6:]  # Remove "model." prefix
            
            if possible_key in model_keys:
                filtered_state_dict[k] = v
        
        state_dict = filtered_state_dict
        logging.info(f"[{self.__class__.__name__}] Filtered to {len(state_dict)} model parameters")

        prefix = key_prefix 

        if prefix is None:
            model_keys = set(self.state_dict().keys())
            ckpt_keys  = set(state_dict.keys())

            if not model_keys & ckpt_keys:
                sample   = next(iter(ckpt_keys))
                candidate = sample.split(".")[0] + "."
                if all(k.startswith(candidate) for k in ckpt_keys):
                    prefix = candidate

        if prefix:
            state_dict = {
                k[len(prefix):]: v
                for k, v in state_dict.items()
                if k.startswith(prefix)
            }
            logging.info(f"[{self.__class__.__name__}] Stripped prefix '{prefix}' from checkpoint keys")

        missing, unexpected = self.load_state_dict(state_dict, strict=strict)

        if missing:
            logging.info(f"[{self.__class__.__name__}] Missing keys:    {missing}")
        if unexpected:
            logging.info(f"[{self.__class__.__name__}] Unexpected keys: {unexpected}")

        logging.info(f"[{self.__class__.__name__}] Loaded checkpoint from '{path}'")

    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze(self) -> None:
        for p in self.parameters():
            p.requires_grad = True

def init_weights(module: nn.Module) -> None:
    """Standard CNN/ViT initialisation, applied with `model.apply(init_weights)`.

    Kaiming-normal (fan-out) convs, unit/zero norms, truncated-normal linears.
    spikingjelly layers subclass their torch counterparts, so this covers SNNs too.
    """
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.modules.batchnorm._NormBase, nn.GroupNorm, nn.LayerNorm)):
        if module.weight is not None:
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
