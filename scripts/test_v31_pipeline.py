"""Local verification test for generated v3.1 DG notebook & transform functions."""

import ast
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch


def run():
    nb_path = Path("kaggle_kernel_v31_dg/effresnet_v31_dg.ipynb")
    assert nb_path.exists(), f"Missing {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 5, f"Expected 5 code cells, got {len(code_cells)}"
    for i, c in enumerate(code_cells):
        src = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
        ast.parse(src)
        print(f"[PASS] Code cell {i} syntax OK ({len(src.splitlines())} lines)")

    # Execute cells 0 (imports), 1 (DG augmentations), 3 (model) in an isolated namespace
    ns = {}
    for idx in [0, 1, 3]:
        src = "".join(code_cells[idx]["source"]) if isinstance(code_cells[idx]["source"], list) else code_cells[idx]["source"]
        exec(src, ns)

    tf = ns["DGForensicTransform"](image_size=224, is_train=True)
    img = Image.fromarray((np.random.rand(256, 256, 3) * 255).astype(np.uint8))
    p = tf.sample_clip_params()
    t1 = tf(img, make_sbi=True, params=p)
    t2 = tf(img, make_sbi=False, params=p)
    assert t1.shape == (3, 224, 224) and t2.shape == (3, 224, 224)
    assert torch.isfinite(t1).all() and torch.isfinite(t2).all()

    # Check forward/backward pass with 5D clip on unified model
    m = ns["EFFResNetUnifiedV3"]("effresnet", pretrained=False, use_multiscale=True, use_fft=True, use_srm=True, use_temporal=True)
    x5 = torch.stack([t1, t2, t1, t2]).unsqueeze(0)  # (1, 4, 3, 224, 224)
    out = m(x5, return_dict=True)
    assert out["logits"].shape == (1, 1)
    out["logits"].sum().backward()
    print("[PASS] DGForensicTransform + clip-consistent params + EFFResNetUnifiedV3 forward/backward OK!")


if __name__ == "__main__":
    run()

