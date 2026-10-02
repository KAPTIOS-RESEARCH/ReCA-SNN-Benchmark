from torch import nn
from src.models.architectures.base import BaseModel, init_weights
from src.models.layers import BLOCK_REGISTRY, POOL_REGISTRY
from src.models.layers.blocks.standard import _make_divisible
from src.models.layers.utils import LayerProvider
from src.models.config import ModelConfig
from src.models.architectures import BACKBONE_REGISTRY

#: Per variant (Mehta & Rastegari, arXiv:2110.02178, Table 4 / ml-cvnets):
#: `channels` are the outputs of layers 1-5, `dims` the transformer width of
#: the MobileViT blocks in layers 3-5 (FFN = 2 x dim), `expand` the MV2
#: expansion ratio, `last` the 1x1 conv before pooling, `dropout` the
#: transformer dropout.
_VARIANTS = {
    "xxs": dict(channels=(16, 24, 48, 64, 80), dims=(64, 80, 96), expand=2, last=320, dropout=0.05),
    "xs": dict(channels=(32, 48, 64, 80, 96), dims=(96, 120, 144), expand=4, last=384, dropout=0.1),
    "s": dict(channels=(32, 64, 96, 128, 160), dims=(144, 192, 240), expand=4, last=640, dropout=0.1),
}
#: Transformer layers in the MobileViT blocks of layers 3-5.
_TRANSFORMER_DEPTHS = (2, 4, 3)


@BACKBONE_REGISTRY.register("mobilevit")
class MobileViT(BaseModel):
    """MobileViT (Mehta & Rastegari, 2022), `variant` "xxs", "xs" or "s".

    MV2 inverted residuals interleaved with MobileViT blocks that model
    global context with a transformer over unfolded patches. In SNN mode the
    convs/FFNs spike (LIF) while the attention softmax stays real-valued.
    `small_input` makes the stem stride 1 instead of 2 for small images.
    """

    def __init__(
        self,
        config: ModelConfig,
        variant: str = "s",
        patch_size: int = 2,
        num_heads: int = 4,
        classifier_dropout: float = 0.1,
        small_input: bool = False,
    ):
        super().__init__(config.checkpoint_path)
        if variant not in _VARIANTS:
            raise ValueError(f"Unknown MobileViT variant '{variant}', expected one of {list(_VARIANTS)}")
        spec = _VARIANTS[variant]
        conv_norm_act = BLOCK_REGISTRY.get("conv_norm_act")

        def mv2(in_c, out_c, stride):
            return BLOCK_REGISTRY.get("inverted_residual")(
                config, in_c, _make_divisible(round(in_c * spec["expand"])), out_c, 3, stride,
                activation="auto_silu",
            )

        c1, c2, *vit_channels = spec["channels"]
        layers = [
            conv_norm_act(config, config.in_channels, 16, kernel_size=3,
                          stride=1 if small_input else 2, activation_layer="auto_silu"),
            # layer 1
            mv2(16, c1, 1),
            # layer 2
            mv2(c1, c2, 2), mv2(c2, c2, 1), mv2(c2, c2, 1),
        ]
        # layers 3-5: downsampling MV2 then a MobileViT block
        in_c = c2
        for out_c, dim, depth in zip(vit_channels, spec["dims"], _TRANSFORMER_DEPTHS):
            layers += [
                mv2(in_c, out_c, 2),
                BLOCK_REGISTRY.get("mobilevit_block")(
                    config, out_c, dim, 2 * dim, n_layers=depth, num_heads=num_heads,
                    patch_size=patch_size, dropout=spec["dropout"],
                ),
            ]
            in_c = out_c
        layers.append(conv_norm_act(config, in_c, spec["last"], kernel_size=1, activation_layer="auto_silu"))
        self.features = nn.Sequential(*layers)

        self.classifier = nn.Sequential(
            POOL_REGISTRY.get("adaptive_avg_pooling")(config, 1),
            LayerProvider.get_backend_class(config, "Flatten")(1),
            LayerProvider.get_backend_class(config, "Dropout")(classifier_dropout),
            LayerProvider.get_backend_class(config, "Linear")(spec["last"], config.out_channels),
        )
        self.apply(init_weights)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)
