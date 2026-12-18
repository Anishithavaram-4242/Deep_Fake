"""
EFFResNet-Unified v3 Architecture
=================================
Conference-grade multi-scale spatio-frequency-steganalysis + temporal video network:
1. `backbone_type="effresnet"` (EfficientNet-B0 + ResNet-50, base-paper family)
   OR `backbone_type="convnext"` (ConvNeXt-Small ImageNet-22k pretrained via timm).
2. `use_multiscale=True`: 14x14 Feature Pyramid fusion (196 fine tokens instead of 49 7x7 tokens),
   preserving subtle facial manipulation & NeuralTextures boundary cues.
3. `use_fft=True`: 14x14 Dual-Spectrum 2D-FFT (normalized Log-Magnitude + Phase, 6ch) + ResSE blocks.
4. `use_srm=True`: 14x14 Multi-Channel 5x5 SRM (all 3 filters x 3 RGB = 9ch) + ResSE blocks.
5. Active Gated Cross-Attention (init=0.25) + Auxiliary Forensic Losses.
6. `use_temporal=True`: Residual Temporal Consistency Attention (`mean_feat + tanh(beta) * delta`).
"""

import math
from typing import Dict, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import EfficientNet_B0_Weights, ResNet50_Weights

try:
    import timm
except ImportError:
    timm = None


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
    """Residual Squeeze-and-Excitation block for high-res forensic feature extraction."""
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
    """Extracts 9-channel 5x5 SRM noise residuals and encodes to 14x14 (or 7x7) spatial tokens."""
    def __init__(self, out_dim: int = 256, out_grid: int = 14):
        super().__init__()
        srm_k = get_srm_filters()
        self.srm_conv = nn.Conv2d(3, 9, kernel_size=5, padding=2, groups=3, bias=False)
        self.srm_conv.weight = nn.Parameter(srm_k.repeat(3, 1, 1, 1), requires_grad=False)
        self.res_norm = nn.BatchNorm2d(9)

        layers = [
            ResSEBlock(9, 32, stride=2),      # 112x112
            ResSEBlock(32, 64, stride=2),     # 56x56
            ResSEBlock(64, 128, stride=2),    # 28x28
            ResSEBlock(128, out_dim, stride=2),  # 14x14
        ]
        if out_grid == 7:
            layers.append(ResSEBlock(out_dim, out_dim, stride=2))  # 7x7
        else:
            layers.append(ResSEBlock(out_dim, out_dim, stride=1))  # 14x14 refinement
        self.encoder = nn.Sequential(*layers)

    def forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.res_norm(self.srm_conv(x_raw)))


class DualSpectrumFFTStream(nn.Module):
    """2D-FFT log-magnitude + normalized phase (6ch) encoded to 14x14 (or 7x7) spatial tokens."""
    def __init__(self, out_dim: int = 256, out_grid: int = 14):
        super().__init__()
        layers = [
            ResSEBlock(6, 32, stride=2),      # 112x112
            ResSEBlock(32, 64, stride=2),     # 56x56
            ResSEBlock(64, 128, stride=2),    # 28x28
            ResSEBlock(128, out_dim, stride=2),  # 14x14
        ]
        if out_grid == 7:
            layers.append(ResSEBlock(out_dim, out_dim, stride=2))
        else:
            layers.append(ResSEBlock(out_dim, out_dim, stride=1))
        self.encoder = nn.Sequential(*layers)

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
    """Residual temporal flicker & attention pooling across T frame embeddings."""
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


class EFFResNetUnifiedV3(nn.Module):
    """
    Unified v3 supporting clean step-by-step ablations:
    - Baseline:    backbone='effresnet', use_multiscale=False (7x7), use_fft=False, use_srm=False, use_temporal=False
    - Multiscale+: backbone='effresnet', use_multiscale=True (14x14), use_fft=True, use_srm=True, use_temporal=False
    - Unified v3:  backbone='effresnet', use_multiscale=True (14x14), use_fft=True, use_srm=True, use_temporal=True
    - ConvNeXt v3: backbone='convnext',  use_multiscale=True (14x14), use_fft=True, use_srm=True, use_temporal=True
    """
    def __init__(
        self,
        backbone_type: str = "effresnet",
        embed_dim: int = 256,
        num_heads: int = 8,
        num_vit_layers: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        pretrained: bool = True,
        use_multiscale: bool = True,
        use_fft: bool = True,
        use_srm: bool = True,
        use_temporal: bool = True,
        init_gate: float = 0.25,
    ):
        super().__init__()
        self.backbone_type = backbone_type
        self.embed_dim = embed_dim
        self.use_multiscale = use_multiscale
        self.use_fft = use_fft
        self.use_srm = use_srm
        self.use_temporal = use_temporal
        self.grid_size = 14 if use_multiscale else 7

        self.register_buffer("img_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("img_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # 1. Spatial Backbone
        if backbone_type == "effresnet":
            eff = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None)
            self.eff_stage_mid = nn.Sequential(*list(eff.features.children())[:6])   # -> (B, 112, 14, 14)
            self.eff_stage_top = nn.Sequential(*list(eff.features.children())[6:])   # -> (B, 1280, 7, 7)

            res = models.resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
            self.res_stage_mid = nn.Sequential(
                res.conv1, res.bn1, res.relu, res.maxpool,
                res.layer1, res.layer2, res.layer3,
            )  # -> (B, 1024, 14, 14)
            self.res_stage_top = res.layer4  # -> (B, 2048, 7, 7)

            if self.use_multiscale:
                self.mid_proj = ConvLocalityBlock(112 + 1024, embed_dim // 2)
                self.top_proj = ConvLocalityBlock(1280 + 2048, embed_dim // 2)
                self.fusion_neck = ConvLocalityBlock(embed_dim, embed_dim)
            else:
                self.fusion_neck = ConvLocalityBlock(1280 + 2048, embed_dim)

        elif backbone_type == "convnext":
            if timm is None:
                raise ImportError("timm is required for backbone_type='convnext'")
            self.convnext = timm.create_model(
                "convnext_small.fb_in22k_ft_in1k",
                pretrained=pretrained,
                features_only=True,
                out_indices=(2, 3),  # (B, 384, 14, 14), (B, 768, 7, 7)
            )
            if self.use_multiscale:
                self.mid_proj = ConvLocalityBlock(384, embed_dim // 2)
                self.top_proj = ConvLocalityBlock(768, embed_dim // 2)
                self.fusion_neck = ConvLocalityBlock(embed_dim, embed_dim)
            else:
                self.fusion_neck = ConvLocalityBlock(768, embed_dim)
        else:
            raise ValueError(f"Unknown backbone_type: {backbone_type}")

        # 2. Forensic Streams
        if self.use_fft:
            self.freq_stream = DualSpectrumFFTStream(embed_dim, out_grid=self.grid_size)
            self.cross_attn_freq = CrossAttentionBlock(embed_dim, num_heads=num_heads, dropout=dropout)
            self.alpha_freq = nn.Parameter(torch.tensor([init_gate], dtype=torch.float32))
            self.aux_freq_head = nn.Linear(embed_dim, 1)

        if self.use_srm:
            self.srm_stream = MultiChannelSRMStream(embed_dim, out_grid=self.grid_size)
            self.cross_attn_srm = CrossAttentionBlock(embed_dim, num_heads=num_heads, dropout=dropout)
            self.alpha_srm = nn.Parameter(torch.tensor([init_gate], dtype=torch.float32))
            self.aux_srm_head = nn.Linear(embed_dim, 1)

        # 3. ViT Encoder
        self.num_patches = self.grid_size * self.grid_size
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

    def freeze_all_batchnorm_eval(self) -> None:
        """Keep BatchNorm running stats frozen during small-batch clip temporal fine-tuning."""
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                m.eval()

    def load_warmstart(self, state_dict: dict) -> None:
        """Load matching weights and bicubic-interpolate pos_embed if grid changed (7x7 -> 14x14)."""
        own = self.state_dict()
        filtered = {k: v for k, v in state_dict.items() if k in own and own[k].shape == v.shape}
        if "pos_embed" in state_dict and state_dict["pos_embed"].shape != own["pos_embed"].shape:
            pe_old = state_dict["pos_embed"]
            cls_pe, grid_pe = pe_old[:, :1, :], pe_old[:, 1:, :]
            gs_old = int(math.sqrt(grid_pe.shape[1]))
            gs_new = self.grid_size
            if gs_old * gs_old == grid_pe.shape[1]:
                grid_2d = grid_pe.transpose(1, 2).reshape(1, self.embed_dim, gs_old, gs_old)
                grid_up = F.interpolate(grid_2d, size=(gs_new, gs_new), mode="bicubic", align_corners=False)
                filtered["pos_embed"] = torch.cat([cls_pe, grid_up.flatten(2).transpose(1, 2)], dim=1)
        self.load_state_dict(filtered, strict=False)

    def _encode_spatial(self, x: torch.Tensor) -> torch.Tensor:
        if self.backbone_type == "effresnet":
            e_mid = self.eff_stage_mid(x)       # (B, 112, 14, 14)
            e_top = self.eff_stage_top(e_mid)   # (B, 1280, 7, 7)
            r_mid = self.res_stage_mid(x)       # (B, 1024, 14, 14)
            r_top = self.res_stage_top(r_mid)   # (B, 2048, 7, 7)
            if self.use_multiscale:
                f_mid = self.mid_proj(torch.cat([e_mid, r_mid], dim=1))
                f_top = self.top_proj(torch.cat([e_top, r_top], dim=1))
                f_top_up = F.interpolate(f_top, size=f_mid.shape[2:], mode="bilinear", align_corners=False)
                return self.fusion_neck(torch.cat([f_mid, f_top_up], dim=1))
            return self.fusion_neck(torch.cat([e_top, r_top], dim=1))
        else:
            f_mid_raw, f_top_raw = self.convnext(x)
            if self.use_multiscale:
                f_mid = self.mid_proj(f_mid_raw)
                f_top = self.top_proj(f_top_raw)
                f_top_up = F.interpolate(f_top, size=f_mid.shape[2:], mode="bilinear", align_corners=False)
                return self.fusion_neck(torch.cat([f_mid, f_top_up], dim=1))
            return self.fusion_neck(f_top_raw)

    def extract_frame_representations(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        B = x.size(0)
        x_raw = torch.clamp(x * self.img_std + self.img_mean, 0.0, 1.0)

        f_spatial = self._encode_spatial(x)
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
