from torch import nn

from spikingjelly.activation_based import neuron, functional as sj_functional

class MultiStepLIFNode(neuron.LIFNode):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, step_mode="m")

from src.models.architectures.base import BaseModel
from src.models.config import ModelConfig
from src.models.wrapper import HAS_CUPY
from src.models.architectures import BACKBONE_REGISTRY


class SpikingMLP(nn.Module):
    """Spiking MLP block. Input: [T, B, C, H, W]."""

    def __init__(self, dim, mlp_ratio=4.0, lif_tau=2.0, lif_backend="torch"):
        super().__init__()
        hidden_dim = int(dim * mlp_ratio)

        self.fc1_lif = MultiStepLIFNode(
            tau=lif_tau, detach_reset=True, backend=lif_backend
        )
        self.fc1_conv = nn.Conv2d(dim, hidden_dim, kernel_size=1)
        self.fc1_bn = nn.BatchNorm2d(hidden_dim)

        self.fc2_lif = MultiStepLIFNode(
            tau=lif_tau, detach_reset=True, backend=lif_backend
        )
        self.fc2_conv = nn.Conv2d(hidden_dim, dim, kernel_size=1)
        self.fc2_bn = nn.BatchNorm2d(dim)

        self.dim = dim
        self.hidden_dim = hidden_dim

    def forward(self, x):
        T, B, _, H, W = x.shape

        x = self.fc1_lif(x)
        x = self.fc1_conv(x.flatten(0, 1))
        x = self.fc1_bn(x)
        x = x.reshape(T, B, self.hidden_dim, H, W).contiguous()

        x = self.fc2_lif(x)
        x = self.fc2_conv(x.flatten(0, 1))
        x = self.fc2_bn(x)
        x = x.reshape(T, B, self.dim, H, W).contiguous()

        return x


class SpikingSelfAttention(nn.Module):
    """Spike-driven self-attention used in Spikingformer."""

    def __init__(self, dim, num_heads=8, lif_tau=2.0, lif_backend="torch"):
        super().__init__()

        if dim % num_heads != 0:
            raise ValueError(
                f"embed_dim={dim} must be divisible by num_heads={num_heads}."
            )

        self.dim = dim
        self.num_heads = num_heads
        self.scale = 0.125  # fixed value used in the official implementation

        self.input_lif = MultiStepLIFNode(
            tau=lif_tau, detach_reset=True, backend=lif_backend
        )

        self.q_conv = nn.Conv1d(dim, dim, kernel_size=1, bias=False)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = MultiStepLIFNode(
            tau=lif_tau, detach_reset=True, backend=lif_backend
        )

        self.k_conv = nn.Conv1d(dim, dim, kernel_size=1, bias=False)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = MultiStepLIFNode(
            tau=lif_tau, detach_reset=True, backend=lif_backend
        )

        self.v_conv = nn.Conv1d(dim, dim, kernel_size=1, bias=False)
        self.v_bn = nn.BatchNorm1d(dim)
        self.v_lif = MultiStepLIFNode(
            tau=lif_tau, detach_reset=True, backend=lif_backend
        )

        self.attn_lif = MultiStepLIFNode(
            tau=lif_tau,
            v_threshold=0.5,
            detach_reset=True,
            backend=lif_backend,
        )

        self.proj_conv = nn.Conv1d(dim, dim, kernel_size=1)
        self.proj_bn = nn.BatchNorm1d(dim)

    def _make_qkv(self, x, conv, bn, lif, T, B, C, N):
        x = conv(x)
        x = bn(x)
        x = x.reshape(T, B, C, N).contiguous()
        x = lif(x)

        return (
            x.transpose(-1, -2)
            .reshape(T, B, N, self.num_heads, C // self.num_heads)
            .permute(0, 1, 3, 2, 4)
            .contiguous()
        )

    def forward(self, x):
        T, B, C, H, W = x.shape

        x = self.input_lif(x)
        x = x.flatten(3)  # [T, B, C, H, W] -> [T, B, C, N]

        T, B, C, N = x.shape
        x_qkv = x.flatten(0, 1)  # [T*B, C, N]

        q = self._make_qkv(
            x_qkv, self.q_conv, self.q_bn, self.q_lif, T, B, C, N
        )
        k = self._make_qkv(
            x_qkv, self.k_conv, self.k_bn, self.k_lif, T, B, C, N
        )
        v = self._make_qkv(
            x_qkv, self.v_conv, self.v_bn, self.v_lif, T, B, C, N
        )

        # Spike-driven attention: Q(K^T V), without softmax
        x = k.transpose(-2, -1) @ v
        x = (q @ x) * self.scale

        x = x.transpose(3, 4).reshape(T, B, C, N).contiguous()
        x = self.attn_lif(x)

        x = self.proj_conv(x.flatten(0, 1))
        x = self.proj_bn(x)
        x = x.reshape(T, B, C, H, W).contiguous()

        return x


class SpikingTransformerBlock(nn.Module):
    """One Spikingformer transformer block."""

    def __init__(
        self,
        dim,
        num_heads=8,
        mlp_ratio=4.0,
        lif_tau=2.0,
        lif_backend="torch",
    ):
        super().__init__()

        # Present in the official implementation but not used in forward().
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.attn = SpikingSelfAttention(
            dim, num_heads=num_heads, lif_tau=lif_tau, lif_backend=lif_backend
        )
        self.mlp = SpikingMLP(
            dim, mlp_ratio=mlp_ratio, lif_tau=lif_tau, lif_backend=lif_backend
        )

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x


class SpikingTokenizer(nn.Module):
    """
    Image tokenizer used by Spikingformer.

    224 -> 112 -> 56 -> 28 -> 14
    """

    def __init__(
        self,
        in_channels=3,
        embed_dim=384,
        lif_tau=2.0,
        lif_backend="torch",
    ):
        super().__init__()

        c1 = embed_dim // 8
        c2 = embed_dim // 4
        c3 = embed_dim // 2
        c4 = embed_dim

        self.proj_conv = nn.Conv2d(
            in_channels, c1, kernel_size=3, padding=1, bias=False
        )
        self.proj_bn = nn.BatchNorm2d(c1)

        self.proj1_lif = MultiStepLIFNode(
            tau=lif_tau, detach_reset=True, backend=lif_backend
        )
        self.pool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.proj1_conv = nn.Conv2d(
            c1, c2, kernel_size=3, padding=1, bias=False
        )
        self.proj1_bn = nn.BatchNorm2d(c2)

        self.proj2_lif = MultiStepLIFNode(
            tau=lif_tau, detach_reset=True, backend=lif_backend
        )
        self.pool2 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.proj2_conv = nn.Conv2d(
            c2, c3, kernel_size=3, padding=1, bias=False
        )
        self.proj2_bn = nn.BatchNorm2d(c3)

        self.proj3_lif = MultiStepLIFNode(
            tau=lif_tau, detach_reset=True, backend=lif_backend
        )
        self.pool3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.proj3_conv = nn.Conv2d(
            c3, c4, kernel_size=3, padding=1, bias=False
        )
        self.proj3_bn = nn.BatchNorm2d(c4)

        self.proj4_lif = MultiStepLIFNode(
            tau=lif_tau, detach_reset=True, backend=lif_backend
        )
        self.pool4 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.proj4_conv = nn.Conv2d(
            c4, c4, kernel_size=3, padding=1, bias=False
        )
        self.proj4_bn = nn.BatchNorm2d(c4)

    @staticmethod
    def _reshape_time(x, T, B):
        _, C, H, W = x.shape
        return x.reshape(T, B, C, H, W).contiguous()

    def forward(self, x):
        T, B = x.shape[:2]

        x = self.proj_conv(x.flatten(0, 1))
        x = self.proj_bn(x)
        x = self._reshape_time(x, T, B)

        x = self.proj1_lif(x)
        x = self.pool1(x.flatten(0, 1))
        x = self.proj1_conv(x)
        x = self.proj1_bn(x)
        x = self._reshape_time(x, T, B)

        x = self.proj2_lif(x)
        x = self.pool2(x.flatten(0, 1))
        x = self.proj2_conv(x)
        x = self.proj2_bn(x)
        x = self._reshape_time(x, T, B)

        x = self.proj3_lif(x)
        x = self.pool3(x.flatten(0, 1))
        x = self.proj3_conv(x)
        x = self.proj3_bn(x)
        x = self._reshape_time(x, T, B)

        x = self.proj4_lif(x)
        x = self.pool4(x.flatten(0, 1))
        x = self.proj4_conv(x)
        x = self.proj4_bn(x)
        x = self._reshape_time(x, T, B)

        return x


@BACKBONE_REGISTRY.register("spikingformer")
@BACKBONE_REGISTRY.register("spikingformer8_384")
@BACKBONE_REGISTRY.register("spikingformer_8_384")
class Spikingformer(BaseModel):
    """Spikingformer-8-384 for 224x224 static images."""

    manages_spiking_dynamics = True

    def __init__(
        self,
        config: ModelConfig,
        depth=8,
        embed_dim=384,
        num_heads=8,
        mlp_ratio=4.0,
        timesteps=4,
        image_size=None,
        lif_tau=2.0,
        lif_backend="auto",
        preserve_rgb_input=True,
    ):
        super().__init__(config.checkpoint_path)

        if depth != 8:
            raise ValueError("Spikingformer-8-384 requires depth=8.")
        if embed_dim != 384:
            raise ValueError("Spikingformer-8-384 requires embed_dim=384.")
        if num_heads != 8:
            raise ValueError("Spikingformer-8-384 requires num_heads=8.")
        if timesteps != 4:
            raise ValueError("Published Spikingformer-8-384 uses T=4.")
        
        self.image_size = (
            config.input_shape[-1] if image_size is None else image_size
        )

        if self.image_size != 224:
             import logging
             logging.warning(
                 f"Spikingformer-8-384 was designed for 224x224 inputs, but is being "
                 f"used with {self.image_size}x{self.image_size}. This is allowed, but "
                 f"note that the number of tokens will change."
             )
        
        if self.image_size < 16:
            raise ValueError("Spikingformer requires an image_size of at least 16 due to its 4 pooling stages.")

        self.depth = depth
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.timesteps = timesteps
        self.image_size = self.image_size
        self.preserve_rgb_input = preserve_rgb_input
        self._lif_backend = lif_backend
        self._backend_set = False

        init_backend = "torch" if lif_backend == "auto" else lif_backend

        stem_in_channels = 3 if preserve_rgb_input else config.in_channels

        self.tokenizer = SpikingTokenizer(
            in_channels=stem_in_channels,
            embed_dim=embed_dim,
            lif_tau=lif_tau,
            lif_backend=init_backend,
        )

        self.blocks = nn.ModuleList([
            SpikingTransformerBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                lif_tau=lif_tau,
                lif_backend=init_backend,
            )
            for _ in range(depth)
        ])

        self.classifier = nn.Linear(embed_dim, config.out_channels)
        self.apply(self._init_spikingformer_weights)

    @staticmethod
    def _init_spikingformer_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

        elif isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)

    def forward_features(self, x):
        x = self.tokenizer(x)

        for block in self.blocks:
            x = block(x)

        return x.flatten(3).mean(3)

    def forward(self, x):
        if not self._backend_set:
            if self._lif_backend == "auto":
                backend = "cupy" if x.device.type == "cuda" and HAS_CUPY else "torch"
            else:
                backend = self._lif_backend
            sj_functional.set_backend(self, backend)
            self._backend_set = True

        sj_functional.reset_net(self)

        if x.ndim != 4:
            raise ValueError("Spikingformer expects input shape [B, C, H, W].")

        if x.shape[-2:] != (self.image_size, self.image_size):
            import logging
            logging.warning(
                f"Input shape {tuple(x.shape[-2:])} does not match configured "
                f"image_size {self.image_size}. Dynamically adjusting tokens."
            )

        if self.preserve_rgb_input:
            if x.shape[1] == 1:
                x = x.repeat(1, 3, 1, 1)
            elif x.shape[1] != 3:
                raise ValueError(
                    "With preserve_rgb_input=True, input must have 1 or 3 channels."
                )

        # Repeat the static image over the four SNN timesteps.
        x = x.unsqueeze(0).repeat(self.timesteps, 1, 1, 1, 1)

        x = self.forward_features(x)
        x = x.mean(0)  # temporal average

        return self.classifier(x)

    def reset_state(self):
        sj_functional.reset_net(self)