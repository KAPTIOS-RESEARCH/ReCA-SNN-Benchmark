
from dataclasses import dataclass

import torch


from src.models.architectures.Espikeformer5M.net import ESpikeFormer5M



@dataclass
class TestModelConfig:
    checkpoint_path: str | None = None
    input_shape: tuple[int, int, int] = (3, 224, 224)
    in_channels: int = 3
    out_channels: int = 11


def main():
    config = TestModelConfig()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = ESpikeFormer5M(
        config=config,
        image_size=224,
        timesteps=4,
        preserve_rgb_input=True,
    ).to(device)

    n_params = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Parameters: {n_params / 1e6:.3f} M")

    x = torch.randn(
        2, 3, 224, 224,
        device=device,
    )

    model.eval()

    with torch.no_grad():
        logits = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", logits.shape)

    assert logits.shape == (2, 11)

    print("Forward pass: OK")


if __name__ == "__main__":
    main()
