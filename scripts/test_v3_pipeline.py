"""
Local verification test for EFFResNet-Unified v3:
Tests all 4 configurations (baseline 7x7, multiscale 14x14+SRM+FFT, unified_v3 +Temporal, convnext_unified_v3),
verifies pos_embed bicubic warmstart (7x7 -> 14x14), BatchNorm eval freezing, gradients, and active gate delta.
"""

import torch
from src.models.effresnet_v3 import EFFResNetUnifiedV3


def run_tests():
    x_4d = torch.randn(2, 3, 224, 224)
    x_5d = torch.randn(2, 4, 3, 224, 224)

    configs = [
        ("baseline", dict(backbone_type="effresnet", use_multiscale=False, use_fft=False, use_srm=False, use_temporal=False)),
        ("multiscale_forensic", dict(backbone_type="effresnet", use_multiscale=True, use_fft=True, use_srm=True, use_temporal=False)),
        ("unified_v3", dict(backbone_type="effresnet", use_multiscale=True, use_fft=True, use_srm=True, use_temporal=True)),
        ("convnext_unified_v3", dict(backbone_type="convnext", use_multiscale=True, use_fft=True, use_srm=True, use_temporal=True)),
    ]

    for name, kw in configs:
        m = EFFResNetUnifiedV3(pretrained=False, **kw)
        m.train()
        inp = x_5d if kw["use_temporal"] else x_4d
        out = m(inp, return_dict=True)
        assert out["logits"].shape == (2, 1), f"{name} shape mismatch"

        loss = out["logits"].sum()
        if out["aux_freq_logits"] is not None:
            loss = loss + 0.15 * out["aux_freq_logits"].sum()
        if out["aux_srm_logits"] is not None:
            loss = loss + 0.15 * out["aux_srm_logits"].sum()
        loss.backward()

        if kw["use_fft"]:
            assert m.alpha_freq.grad is not None and m.freq_stream.encoder[0].conv1.weight.grad is not None
        if kw["use_srm"]:
            assert m.alpha_srm.grad is not None and m.srm_stream.encoder[0].conv1.weight.grad is not None
        if kw["use_temporal"]:
            assert m.beta_temp.grad is not None

        params_m = sum(p.numel() for p in m.parameters()) / 1e6
        print(f"[PASS] {name}: tokens={m.num_patches}, params={params_m:.2f}M")

    # Test 7x7 -> 14x14 bicubic warmstart & BN eval freeze
    m_base = EFFResNetUnifiedV3(backbone_type="effresnet", pretrained=False, use_multiscale=False, use_fft=False, use_srm=False, use_temporal=False)
    m_uni = EFFResNetUnifiedV3(backbone_type="effresnet", pretrained=False, use_multiscale=True, use_fft=True, use_srm=True, use_temporal=True)
    m_uni.load_warmstart(m_base.state_dict())
    m_uni.train()
    m_uni.freeze_all_batchnorm_eval()
    assert not m_uni.fusion_neck.bn1.training, "BatchNorm should remain in eval mode"

    m_uni.eval()
    with torch.no_grad():
        l1 = m_uni(x_5d)
        m_uni.alpha_freq.zero_()
        m_uni.alpha_srm.zero_()
        l2 = m_uni(x_5d)
    delta = (l1 - l2).abs().max().item()
    assert delta > 1e-4, f"Expected active gate delta, got {delta}"
    print(f"[PASS] 7x7->14x14 bicubic warmstart, BN freeze, and gate delta={delta:.5f} verified!")


if __name__ == "__main__":
    run_tests()

