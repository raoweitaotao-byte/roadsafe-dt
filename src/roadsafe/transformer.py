"""时空 Transformer 风险预测模型。

结构（与《Attention Is All You Need》一致的最小可用实现）：

    输入 (B, T, 8)
      -> 线性投影到 d_model
      -> 正弦位置编码
      -> N 层 TransformerEncoder（多头自注意力 + 前馈网络 + 残差 + LayerNorm）
      -> 取最后一个时刻的表示
      -> 两层 MLP 输出风险 logit

默认参数下约 6 万参数，CPU 上数十秒即可训练完成，
适合作为本科毕业设计/考研复试的可复现基线。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class RiskTransformer(nn.Module):
    def __init__(
        self,
        in_dim: int = 8,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        max_len: int = 128,
        nbr_dim: int = 6,
        use_interaction: bool = True,
    ) -> None:
        super().__init__()
        self.use_interaction = use_interaction
        self.nbr_dim = nbr_dim
        self.nhead = nhead
        self.num_layers = num_layers
        self.input_proj = nn.Linear(in_dim, d_model)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len=max_len)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(d_model)

        # 交互图：对 K 个邻居做一次跨车注意力（Graph-Attention 的轻量实现）
        if use_interaction:
            self.nbr_proj = nn.Linear(nbr_dim, d_model)
            self.cross = nn.MultiheadAttention(
                d_model, nhead, dropout=dropout, batch_first=True
            )
            self.inter_norm = nn.LayerNorm(d_model)

        self.head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        xn: torch.Tensor | None = None,
        xn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.pos(self.input_proj(x))
        h = self.encoder(h)
        focal = self.norm(h[:, -1, :])

        if self.use_interaction and xn is not None:
            nb = self.nbr_proj(xn)
            if xn_mask is None:
                xn_mask = torch.ones(nb.shape[:2], device=nb.device)
            valid = xn_mask.sum(dim=1) > 0
            key_padding = xn_mask < 0.5
            # 全部邻居被 mask 时，MultiheadAttention 会产生 NaN，
            # 因此临时放开每个样本的第一个位置，再在输出端按 valid 门控。
            if bool((~valid).any()):
                key_padding = key_padding.clone()
                key_padding[~valid, 0] = False
            pooled, _ = self.cross(
                focal.unsqueeze(1), nb, nb, key_padding_mask=key_padding
            )
            pooled = pooled.squeeze(1)
            focal = focal + valid.float().unsqueeze(1) * pooled
            focal = self.inter_norm(focal)

        return self.head(focal).squeeze(-1)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(**kwargs) -> RiskTransformer:
    return RiskTransformer(**kwargs)
