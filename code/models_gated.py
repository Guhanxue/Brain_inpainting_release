#!/usr/bin/env python
"""3D Gated-conv U-Net for inpainting. Each conv = feature * sigmoid(gate); the gate is
learned from the input (which includes the mask), so the mask MODULATES features at every
layer (mask-as-attention) instead of being a passive concatenated channel that the first
conv+norm dilutes. (Yu et al. 2019 free-form inpainting; aligns with the liver project's
'gated beats cross-phase attention' finding.)"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GatedConv3d(nn.Module):
    def __init__(self, i, o, s=1):
        super().__init__()
        self.feat = nn.Conv3d(i, o, 3, s, 1)
        self.gate = nn.Conv3d(i, o, 3, s, 1)
        self.norm = nn.InstanceNorm3d(o, affine=True)

    def forward(self, x):
        return F.leaky_relu(self.norm(self.feat(x)) * torch.sigmoid(self.gate(x)), 0.2, inplace=True)


class GatedUNet(nn.Module):
    def __init__(self, in_channels, out_channels=1, ch=(32, 64, 128, 256, 320)):
        super().__init__()
        self.e0 = nn.Sequential(GatedConv3d(in_channels, ch[0]), GatedConv3d(ch[0], ch[0]))
        self.e = nn.ModuleList(nn.Sequential(GatedConv3d(ch[i], ch[i + 1], s=2),
                                             GatedConv3d(ch[i + 1], ch[i + 1])) for i in range(4))
        self.d = nn.ModuleList(nn.Sequential(GatedConv3d(ch[i + 1] + ch[i], ch[i]),
                                             GatedConv3d(ch[i], ch[i])) for i in range(4))
        self.out = nn.Conv3d(ch[0], out_channels, 1)

    def forward(self, x):
        s0 = self.e0(x)
        s1 = self.e[0](s0); s2 = self.e[1](s1); s3 = self.e[2](s2); b = self.e[3](s3)
        skips = [s0, s1, s2, s3]
        x = b
        for i in reversed(range(4)):
            x = F.interpolate(x, size=skips[i].shape[2:], mode="trilinear", align_corners=False)
            x = torch.cat([x, skips[i]], 1)
            x = self.d[i](x)
        return self.out(x)


# ── EPA cross-attention conditioning (verbatim from congwang CrossAttnMoE / UNETR++ EPA) ──

def _init_param(tensor: torch.Tensor) -> torch.Tensor:
    dim = tensor.shape[-1]
    std = 1.0 / math.sqrt(dim)
    tensor.uniform_(-std, std)
    return tensor


class _ResConv3d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm3d(channels)
        self.act = nn.LeakyReLU(inplace=True, negative_slope=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return out + residual


class EPACross(nn.Module):
    def __init__(self, hidden_size: int, input_size: int, proj_size: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads.")
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.temperature2 = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.kvv_proj = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.EF = nn.Parameter(_init_param(torch.zeros(input_size, proj_size)))
        self.attn_drop = nn.Dropout(dropout)
        self.attn_drop_2 = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        B, N, C = query.shape
        H = self.num_heads
        Dh = C // H
        q = self.q_proj(query)
        kvv = self.kvv_proj(key)
        kvv = kvv.reshape(B, N, 3, H, Dh).permute(2, 0, 3, 1, 4)
        k_shared, v_CA, v_SA = kvv[0], kvv[1], kvv[2]
        q = q.reshape(B, N, H, Dh).permute(0, 2, 1, 3)
        q_t = q.transpose(-2, -1)
        k_t = k_shared.transpose(-2, -1)
        v_CA_t = v_CA.transpose(-2, -1)
        v_SA_t = v_SA.transpose(-2, -1)
        k_proj = torch.einsum('bhdn,np->bhdp', k_t, self.EF)
        v_SA_proj = torch.einsum('bhdn,np->bhdp', v_SA_t, self.EF)
        q_norm = F.normalize(q_t, dim=-1)
        k_norm = F.normalize(k_t, dim=-1)
        attn_CA = (q_norm @ k_norm.transpose(-2, -1)) * self.temperature
        attn_CA = attn_CA.softmax(dim=-1)
        attn_CA = self.attn_drop(attn_CA)
        x_CA = (attn_CA @ v_CA_t).permute(0, 3, 1, 2).reshape(B, N, C)
        attn_SA = (q @ k_proj) * self.temperature2
        attn_SA = attn_SA.softmax(dim=-1)
        attn_SA = self.attn_drop_2(attn_SA)
        x_SA = (attn_SA @ v_SA_proj.transpose(-2, -1)).permute(0, 3, 1, 2).reshape(B, N, C)
        return x_CA + x_SA


class EPACrossAttnBlock(nn.Module):
    def __init__(self, channels: int, spatial_size: int, num_heads: int = 4, proj_size: int = 32, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(channels)
        self.norm_kv = nn.LayerNorm(channels)
        self.gamma = nn.Parameter(1e-6 * torch.ones(channels), requires_grad=True)
        self.epa = EPACross(channels, spatial_size, proj_size, num_heads, dropout)
        self.conv51 = _ResConv3d(channels)
        self.conv8 = nn.Sequential(nn.Dropout3d(0.1, False), nn.Conv3d(channels, channels, 1))

    def forward(self, query_feat: torch.Tensor, key_feat: torch.Tensor) -> torch.Tensor:
        B, C, Dk, Hk, Wk = key_feat.shape
        q_tokens = query_feat.flatten(2).transpose(1, 2)
        kv_tokens = key_feat.flatten(2).transpose(1, 2)
        attn = q_tokens + self.gamma * self.epa(self.norm_q(q_tokens), self.norm_kv(kv_tokens))
        attn_skip = attn.transpose(1, 2).reshape(B, C, Dk, Hk, Wk)
        attn = self.conv51(attn_skip)
        return attn_skip + self.conv8(attn)


class _CondConv(nn.Module):                                                      # simple conv-norm-act downsample (condition encoder)
    def __init__(self, i, o, s=1):
        super().__init__()
        self.b = nn.Sequential(nn.Conv3d(i, o, 3, s, 1, bias=False), nn.InstanceNorm3d(o, affine=True), nn.LeakyReLU(0.2, inplace=True))

    def forward(self, x):
        return self.b(x)


class GatedCrossAttnUNet(nn.Module):
    """Gated encoder on [voided, mask]; a separate encoder on the CONDITION [mask, ref, mirror];
    the bottleneck image features CROSS-ATTEND to the condition (EPA) instead of concatenating it.
    Tests the proposed hypothesis: mask/ref as a queried gated-condition > passive concat channel."""
    def __init__(self, img_in=2, cond_in=3, out_channels=1, ch=(32, 64, 128, 256, 320), spatial=384, proj=32, heads=4):
        super().__init__()
        self.e0 = nn.Sequential(GatedConv3d(img_in, ch[0]), GatedConv3d(ch[0], ch[0]))
        self.e = nn.ModuleList(nn.Sequential(GatedConv3d(ch[i], ch[i + 1], s=2),
                                             GatedConv3d(ch[i + 1], ch[i + 1])) for i in range(4))
        self.cond = nn.Sequential(_CondConv(cond_in, ch[1], s=2), _CondConv(ch[1], ch[2], s=2),
                                  _CondConv(ch[2], ch[3], s=2), _CondConv(ch[3], ch[4], s=2))   # 4x down -> bottleneck res
        self.xattn = EPACrossAttnBlock(ch[4], spatial, num_heads=heads, proj_size=proj)
        self.d = nn.ModuleList(nn.Sequential(GatedConv3d(ch[i + 1] + ch[i], ch[i]),
                                             GatedConv3d(ch[i], ch[i])) for i in range(4))
        self.out = nn.Conv3d(ch[0], out_channels, 1)

    def forward(self, img, cond):
        s0 = self.e0(img); s1 = self.e[0](s0); s2 = self.e[1](s1); s3 = self.e[2](s2); b = self.e[3](s3)
        c = self.cond(cond)                                                      # condition encoded to bottleneck res
        b = self.xattn(b, c)                                                     # image features (query) attend to condition (key/value)
        skips = [s0, s1, s2, s3]; x = b
        for i in reversed(range(4)):
            x = F.interpolate(x, size=skips[i].shape[2:], mode="trilinear", align_corners=False)
            x = torch.cat([x, skips[i]], 1); x = self.d[i](x)
        return self.out(x)
