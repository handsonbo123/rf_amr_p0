"""PGTNet v2 —— 修正版物理引导轻量模型

v1 失败教训：逐点瞬时相位/频率门控在低 SNR 下被噪声主导，物理门控变成噪声放大器。
v2 改进（有理论依据）：
  1. 全局鲁棒统计量（高阶矩/分布形状）替代逐点瞬时值 —— 对噪声稳健
  2. 统计量作为分类头的辅助输入（concat），不调制主干特征 —— 避免噪声注入
  3. 引入轻量 BiGRU 时序分支（LSTM 是最佳基线，说明时序建模关键）
  4. 物理一致性用 KL 式辅助损失（预测统计量 vs 真实统计量），权重可调

目标：用 <20万参数达到/超过 LSTM(53万) 的性能，尤其在低 SNR 段。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvStem(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, 7, padding=3, bias=False),
            nn.BatchNorm1d(out_ch), nn.ReLU(inplace=True),
            nn.Conv1d(out_ch, out_ch, 5, padding=2, bias=False),
            nn.BatchNorm1d(out_ch), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class WindowAttention(nn.Module):
    def __init__(self, dim, heads=4, win=16):
        super().__init__()
        self.heads, self.win, self.dh = heads, win, dim // heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.scale = 1.0 / math.sqrt(self.dh)

    def forward(self, x):
        B, L, D = x.shape
        pad = (self.win - L % self.win) % self.win
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        B, Lp, D = x.shape
        x = x.view(B, Lp // self.win, self.win, D)
        qkv = self.qkv(x).view(B, Lp // self.win, self.win, 3, self.heads, self.dh)
        q, k, v = qkv[..., 0, :, :], qkv[..., 1, :, :], qkv[..., 2, :, :]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        out = (attn.softmax(-1) @ v).reshape(B, Lp, D)[:, :L, :]
        return self.proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, drop=0.1):
        super().__init__()
        self.attn = WindowAttention(dim, heads)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(),
                                nn.Dropout(drop), nn.Linear(dim * 2, dim))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = x + self.drop(self.attn(x))
        x = x + self.drop(self.ff(self.norm2(x)))
        return self.norm1(x)


class PGTNetV2(nn.Module):
    def __init__(self, num_classes=11, phys_dim=8, embed_dim=64, depth=3,
                 heads=4, use_phys=True, phys_aux=False, gru_hidden=48):
        super().__init__()
        self.use_phys, self.phys_aux = use_phys, phys_aux
        # 主时序分支：IQ(2) -> stem -> GRU + Transformer
        self.stem = ConvStem(2, embed_dim // 2)
        self.proj = nn.Conv1d(embed_dim // 2, embed_dim, 1)
        self.gru = nn.GRU(embed_dim, gru_hidden, 1, batch_first=True, bidirectional=True)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim)
        # 时序特征维度 = embed_dim(transformer) + 2*gru_hidden
        ts_dim = embed_dim + 2 * gru_hidden
        # 物理统计量分支：8维标量 -> MLP
        if use_phys:
            self.phys_mlp = nn.Sequential(
                nn.Linear(phys_dim, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
            fusion_dim = ts_dim + 32
        else:
            fusion_dim = ts_dim
        self.head = nn.Sequential(nn.Linear(fusion_dim, 64), nn.ReLU(),
                                  nn.Dropout(0.2), nn.Linear(64, num_classes))
        if phys_aux:
            # 辅助任务：从时序特征回归物理统计量（自监督一致性）
            self.phys_pred = nn.Linear(ts_dim, phys_dim)

    def forward(self, x, phys=None):
        # x: (B, 2, L) 纯IQ；phys: (B, 8) 鲁棒统计量
        feat = self.stem(x)
        feat = self.proj(feat).transpose(1, 2)     # (B, L, D)
        for blk in self.blocks:
            feat = blk(feat)
        feat = self.norm(feat)
        # 时序池化
        ts_pool = feat.mean(1)                      # (B, D)
        gru_out, _ = self.gru(feat)
        gru_pool = gru_out.mean(1)                  # (B, 2H)
        ts = torch.cat([ts_pool, gru_pool], -1)     # (B, ts_dim)

        if self.use_phys and phys is not None:
            pf = self.phys_mlp(phys)                # (B, 32)
            fused = torch.cat([ts, pf], -1)
        else:
            fused = ts

        logits = self.head(fused)
        if self.phys_aux:
            return logits, self.phys_pred(ts), phys  # 预测统计量, 真实统计量
        return logits
