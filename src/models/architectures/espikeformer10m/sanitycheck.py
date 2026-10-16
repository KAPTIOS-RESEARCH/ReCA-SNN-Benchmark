
import torch
#from net import ESpikeFormer10M
from src.models.architectures.espikeformer10m.net import ESpikeFormer10M
import torch
from dataclasses import dataclass

from src.models.architectures.base import BaseModel
from src.models.config import ModelConfig
from src.models.architectures import BACKBONE_REGISTRY



@dataclass
class TestModelConfig:
    checkpoint_path: str | None = None
    input_shape: tuple[int, int, int] = (3, 224, 224)
    in_channels: int = 3
    out_channels: int = 11  # Example: 11-class MedMNIST dataset


def main():
    config = TestModelConfig()

    model = ESpikeFormer10M(
        config=config,
        image_size=224,
        timesteps=4,
        preserve_rgb_input=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params / 1e6:.3f} M")

    # Small batch for the sanity check
    x = torch.randn(2, 3, 224, 224, device=device)

    model.eval()
    with torch.no_grad():
        logits = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", logits.shape)

    assert logits.shape == (2, config.out_channels)
    print("Forward pass: OK")


if __name__ == "__main__":
    main()
