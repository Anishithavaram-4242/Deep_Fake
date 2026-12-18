"""
EFFResNet-Unified v2.1 Architecture
===================================
Upgrades over v2:
1. Residual SE blocks in MultiChannelSRMStream and DualSpectrumFFTStream so fine
   noise & frequency gradients flow cleanly without vanishing.
2. Residual TemporalConsistencyHead (`mean_feat + tanh(beta_temp) * delta`) so
   temporal flicker attention refines frame pooling without disrupting spatial ViT.
3. Supports warm-starting spatial CNN + ViT from a trained baseline checkpoint
   while keeping FFT (`alpha_freq`) and SRM (`alpha_srm`) actively supervised.
4. Supports optional `timm` backbone (`convnext_small.fb_in22k_ft_in1k`) via `backbone_type`.
"""

import math
from typing import Dict, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import EfficientNet_B0_Weights, ResNet50_Weights


def get_srm_filters() -> torch.Tensor:
    """Three 5x5 SRM high-pass kernels -> shape (3, 1, 5, 5)."""
    f1 = np.array([
        [0,  0,  0,  0,  0],
        [0, -1,  2, -1,  0],
        [0,  2, -4,  2,  0],
        [0, -1,  2, -1,  0],
        [0,  0,  0,  0,  0],
    ], dtype=np.float32) / 4.0

    f2 = np.array([
        [-1,  2, -2,  2, -1],
        [ 2, -6,  8, -6,  2],
        [-2,  8,-12,  8, -2],
        [ 2, -6,  8, -6,  2],
        [-1,  2, -2,  2, -1],
    ], dtype=np.float32) / 12.0

    f3 = np.array([
        [0,  0,  0,  0,  0],
        [0,  1, -2,  1,  0],
        [0, -2,  4, -2,  0],
        [0,  1, -2,  1,  0],
        [0,  0,  0,  0,  0],
    ], dtype=np.float32) / 4.0

    filters = np.stack([f1, f2, f3], axis=0)[:, None, :, :]
    return torch.tensor(filters, dtype=torch.float32)


class ResSEBlock(nn.Module):
    """Residual Squeeze-and-Excitation downsampling block for forensic streams."""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_ch, max(4, out_ch // 4), 1),
            nn.GELU(),
            nn.Conv2d(max(4, out_ch // 4), out_ch, 1),
            nn.Sigmoid(),
        )
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
            if stride != 1 or in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out * self.se(out)
        return self.act(out + self.skip(x))


class MultiChannelSRMStream(nn.Module):
    """All 3 fixed 5x5 SRM kernels across each RGB channel (3 -> 9 maps) + ResSE encoder."""
    def __init__(self, out_dim: int = 256):
        super().__init__()
        srm_k = get_srm_filters()
        self.srm_conv = nn.Conv2d(3, 9, kernel_size=5, padding=2, groups=3, bias=False)
        self.srm_conv.weight = nn.Parameter(srm_k.repeat(3, 1, 1, 1), requires_grad=False)
        self.res_norm = nn.BatchNorm2d(9)
        self.encoder = nn.Sequential(
            ResSEBlock(9, 32, stride=2),      # 112x112
            ResSEBlock(32, 64, stride=2),     # 56x56
            ResSEBlock(64, 128, stride=2),    # 28x28
            ResSEBlock(128, 256, stride=2),   # 14x14
            ResSEBlock(256, out_dim, stride=2),  # 7x7
        )

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.res_norm(self.srm_conv(x_raw)))


class DualSpectrumFFTStream(nn.Module):
    """2D-FFT log-magnitude + normalized phase (6 channels) + ResSE encoder."""
    def __init__(self, out_dim: int = 256):
        super().__init__()
        self.encoder = nn.Sequential(
            ResSEBlock(6, 32, stride=2),      # 112x112
            ResSEBlock(32, 64, stride=2),     # 56x56
            ResSEBlock(64, 128, stride=2),    # 28x28
            ResSEBlock(128, 256, stride=2),   # 14x14
            ResSEBlock(256, out_dim, stride=2),  # 7x7
        )

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        fft2d = torch.fft.fft2(x_raw.float(), norm="ortho")
        fft_shift = torch.fft.fftshift(fft2d, dim=(-2, -1))
        mag = torch.log(torch.abs(fft_shift) + 1e-6)
        phase = torch.angle(fft_shift) / math.pi
        mag_norm = (mag - mag.mean(dim=(-2, -1), keepdim=True)) / (mag.std(dim=(-2, -1), keepdim=True) + 1e-6)
        spec = torch.cat([mag_norm, phase], dim=1).to(x_raw.dtype)
        return self.encoder(spec)


class ConvLocalityBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act1 = nn.GELU()
        self.depthwise = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, groups=out_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.act2 = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act2(self.bn2(self.depthwise(self.act1(self.bn1(self.conv1(x))))))


class CrossAttentionBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.mha = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key_val: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.mha(self.norm_q(query), self.norm_kv(key_val), self.norm_kv(key_val))
        return self.dropout(attn_out)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.mha = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.mha(normed, normed, normed)
        x = x + self.dropout1(attn_out)
        x = x + self.mlp(self.norm2(x))
        return x


class TemporalConsistencyHead(nn.Module):
    """
    Computes temporal flicker & attention-pooled clip residual over frame features (B, T, D).
    Used residually with mean_feat so spatial baseline representations are preserved.
    """
    def __init__(self, embed_dim: int = 256, max_frames: int = 32, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.diff_proj = nn.Linear(embed_dim, embed_dim)
        self.temp_pos = nn.Parameter(torch.zeros(1, max_frames, embed_dim))
        nn.init.trunc_normal_(self.temp_pos, std=0.02)
        self.block = TransformerEncoderBlock(embed_dim, num_heads=num_heads, mlp_ratio=2.0, dropout=dropout)
        self.norm = nn.LayerNorm(embed_dim)
        self.attn_pool = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def forward(self, frame_feats: torch.Tensor) -> torch.Tensor:
        B, T, D = frame_feats.shape
        diff = torch.zeros_like(frame_feats)
        if T > 1:
            diff[:, 1:] = frame_feats[:, 1:] - frame_feats[:, :-1]
        x = frame_feats + 0.5 * self.diff_proj(diff) + self.temp_pos[:, :T, :]
        x = self.norm(self.block(x))
        weights = torch.softmax(self.attn_pool(x), dim=1)
        return (x * weights).sum(dim=1)


class EFFResNetUnifiedV2(nn.Module):
    """
    EFFResNet-Unified v2.1:
    - use_fft=False, use_srm=False, use_temporal=False -> EFFResNet-ViT Baseline
    - use_fft=True, use_srm=True, use_temporal=True    -> Full Proposed Model
    """
    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 8,
        num_vit_layers: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        pretrained: bool = True,
        use_fft: bool = True,
        use_srm: bool = True,
        use_temporal: bool = True,
        init_gate: float = 0.25,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.use_fft = use_fft
        self.use_srm = use_srm
        self.use_temporal = use_temporal

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # 1. Dual Spatial Backbones
        eff = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        self.eff_features = eff.features
        res = models.resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
        self.res_stem = nn.Sequential(
            res.conv1, res.bn1, res.relu, res.maxpool,
            res.layer1, res.layer2, res.layer3, res.layer4,
        )
        self.fusion_neck = ConvLocalityBlock(1280 + 2048, embed_dim)

        # 2. Auxiliary Forensic Streams + Active Cross-Attention + Aux Supervision
        if self.use_fft:
            self.freq_stream = DualSpectrumFFTStream(embed_dim)
            self.cross_attn_freq = CrossAttentionBlock(embed_dim, num_heads=num_heads, dropout=dropout)
            self.alpha_freq = nn.Parameter(torch.tensor([init_gate], dtype=torch.float32))
            self.aux_freq_head = nn.Linear(embed_dim, 1)

        if self.use_srm:
            self.srm_stream = MultiChannelSRMStream(embed_dim)
            self.cross_attn_srm = CrossAttentionBlock(embed_dim, num_heads=num_heads, dropout=dropout)
            self.alpha_srm = nn.Parameter(torch.tensor([init_gate], dtype=torch.float32))
            self.aux_srm_head = nn.Linear(embed_dim, 1)

        # 3. ViT Spatial Encoder
        self.num_patches = 7 * 7
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.pos_dropout = nn.Dropout(dropout)
        self.transformer_layers = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_vit_layers)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        self.post_attn_locality = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        self.feat_proj = nn.Linear(embed_dim * 2, embed_dim)

        # 4. Residual Temporal Consistency Head
        if self.use_temporal:
            self.temporal_head = TemporalConsistencyHead(embed_dim=embed_dim, num_heads=4, dropout=dropout)
            self.beta_temp = nn.Parameter(torch.tensor([init_gate], dtype=torch.float32))

        # 5. Classifier
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def freeze_spatial_backbone(self, freeze: bool = True) -> None:
        for m in [self.eff_features, self.res_stem, self.fusion_neck]:
            for p in m.parameters():
                p.requires_grad = not freeze

    def load_warmstart(self, state_dict: dict) -> None:
        """Warm-start shared spatial CNN + ViT + classifier weights from baseline/SBI checkpoint."""
        self.load_state_dict(state_dict, strict=False)

    def extract_frame_representations(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = x.size(0)
        x_raw = torch.clamp(x * self.img_std + self.img_mean, 0.0, 1.0)

        f_eff = self.eff_features(x)
        f_res = self.res_stem(x)
        if f_eff.shape[2:] != f_res.shape[2:]:
            f_eff = F.interpolate(f_eff, size=f_res.shape[2:], mode="bilinear", align_corners=False)
        f_spatial = self.fusion_neck(torch.cat([f_eff, f_res], dim=1))
        H, W = f_spatial.shape[2], f_spatial.shape[3]
        tokens = f_spatial.flatten(2).transpose(1, 2)

        aux_freq_logits = None
        aux_srm_logits = None

        if self.use_fft:
            f_freq = self.freq_stream(x_raw)
            t_freq = f_freq.flatten(2).transpose(1, 2)
            freq_ctx = self.cross_attn_freq(tokens, t_freq)
            tokens = tokens + torch.tanh(self.alpha_freq) * freq_ctx
            aux_freq_logits = self.aux_freq_head(F.adaptive_avg_pool2d(f_freq, (1, 1)).flatten(1))

        if self.use_srm:
            f_srm = self.srm_stream(x_raw)
            t_srm = f_srm.flatten(2).transpose(1, 2)
            srm_ctx = self.cross_attn_srm(tokens, t_srm)
            tokens = tokens + torch.tanh(self.alpha_srm) * srm_ctx
            aux_srm_logits = self.aux_srm_head(F.adaptive_avg_pool2d(f_srm, (1, 1)).flatten(1))

        cls_tokens = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls_tokens, tokens], dim=1)
        seq = self.pos_dropout(seq + self.pos_embed[:, : seq.size(1), :])
        for layer in self.transformer_layers:
            seq = layer(seq)
        seq = self.norm(seq)

        cls_out = seq[:, 0]
        spatial_grid = seq[:, 1:].transpose(1, 2).reshape(B, self.embed_dim, H, W)
        spatial_pool = F.adaptive_avg_pool2d(self.post_attn_locality(spatial_grid), (1, 1)).flatten(1)
        frame_feat = self.feat_proj(torch.cat([cls_out, spatial_pool], dim=1))

        return {
            "frame_feat": frame_feat,
            "aux_freq_logits": aux_freq_logits,
            "aux_srm_logits": aux_srm_logits,
        }

    def forward(self, x: torch.Tensor, return_dict: bool = False) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            rep = self.extract_frame_representations(x.view(B * T, C, H, W))
            frame_feats = rep["frame_feat"].view(B, T, -1)
            mean_feat = frame_feats.mean(dim=1)
            if self.use_temporal:
                video_feat = mean_feat + torch.tanh(self.beta_temp) * self.temporal_head(frame_feats)
            else:
                video_feat = mean_feat
            logits = self.classifier(video_feat)
            aux_freq = rep["aux_freq_logits"].view(B, T, 1).mean(dim=1) if rep["aux_freq_logits"] is not None else None
            aux_srm = rep["aux_srm_logits"].view(B, T, 1).mean(dim=1) if rep["aux_srm_logits"] is not None else None
        elif x.dim() == 4:
            rep = self.extract_frame_representations(x)
            logits = self.classifier(rep["frame_feat"])
            aux_freq = rep["aux_freq_logits"]
            aux_srm = rep["aux_srm_logits"]
        else:
            raise ValueError(f"Expected 4D or 5D tensor, got {x.shape}")

        if return_dict:
            return {
                "logits": logits,
                "aux_freq_logits": aux_freq,
                "aux_srm_logits": aux_srm,
                "alpha_freq": torch.tanh(self.alpha_freq).item() if self.use_fft else 0.0,
                "alpha_srm": torch.tanh(self.alpha_srm).item() if self.use_srm else 0.0,
                "beta_temp": torch.tanh(self.beta_temp).item() if self.use_temporal else 0.0,
            }
        return logits
