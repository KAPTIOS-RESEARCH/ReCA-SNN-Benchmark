import torch.nn as nn
import torch.nn.functional as F
from src.models.config import ModelConfig
from src.models.layers import BLOCK_REGISTRY, ACT_REGISTRY
from src.models.layers.utils import LayerProvider


class MultiHeadSelfAttention(nn.Module):
    """Self-attention over [B, N, C] tokens. Projections come from the backend
    `Linear`; the softmax attention itself stays real-valued in SNN mode."""

    def __init__(self, config: ModelConfig, dim, num_heads, attn_dropout=0.0, dropout=0.0):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        linear_cls = LayerProvider.get_backend_class(config, "Linear")
        self.num_heads = num_heads
        self.attn_dropout = attn_dropout
        self.qkv = linear_cls(dim, 3 * dim)
        self.proj = linear_cls(dim, dim)
        self.proj_dropout = LayerProvider.get_backend_class(config, "Dropout")(dropout)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_dropout if self.training else 0.0,
        )
        return self.proj_dropout(self.proj(x.transpose(1, 2).reshape(B, N, C)))


@BLOCK_REGISTRY.register("transformer_encoder")
class TransformerEncoderLayer(nn.Module):
    """Pre-norm encoder layer: x + MHSA(LN(x)), then x + FFN(LN(x))."""

    def __init__(
        self,
        config: ModelConfig,
        dim,
        ffn_dim,
        num_heads,
        dropout=0.0,
        attn_dropout=0.0,
        ffn_dropout=0.0,
        activation="auto_silu",
    ):
        super().__init__()
        norm_cls = LayerProvider.get_backend_class(config, "LayerNorm")
        linear_cls = LayerProvider.get_backend_class(config, "Linear")
        dropout_cls = LayerProvider.get_backend_class(config, "Dropout")

        self.norm1 = norm_cls(dim)
        self.attn = MultiHeadSelfAttention(config, dim, num_heads, attn_dropout, dropout)
        self.norm2 = norm_cls(dim)
        self.ffn = nn.Sequential(
            linear_cls(dim, ffn_dim),
            ACT_REGISTRY.get(activation)(config, **config.activation_params),
            dropout_cls(ffn_dropout),
            linear_cls(ffn_dim, dim),
            dropout_cls(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))
