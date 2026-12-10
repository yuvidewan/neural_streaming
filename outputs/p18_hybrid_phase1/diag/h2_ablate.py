"""Where does the integer filter lose its quality? Held-out crops, fine-tuned weights, one
quantiser switched on at a time (diagnostic for the gate-H2 failure; no training)."""
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import torch
import torch.nn.functional as F

import hybrid_pilot as pilot
from hybrid import SETS, crops_gain
from nvc.hybrid import intfilter as qi
from nvc.hybrid.filter import PostFilter

device = torch.device("cuda")
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
pairs = Path("C:/hybrid_scratch/pairs")
val = pilot.validation_crops(pairs, list(SETS), 256)

saved = torch.load("C:/hybrid_scratch/h2_int/int_best.pt", map_location=device, weights_only=False)
base = PostFilter(saved["config"]).to(device).eval()
base.load_state_dict(saved["model"])
qat = qi.QATFilter(base, centre_head=False).to(device).eval()
qat.s_h.copy_(torch.tensor(saved["s_h"], device=device))
qat.s_r.copy_(torch.tensor(saved["s_r"], device=device))


def forward(y, u, v, level, W=False, R=False, H=False, T=False, hbits=8, rbits=8):
    b = qat.base
    xc, height, width = qat._planes(y, u, v)
    film = qat._film(level, xc.shape[0])
    fw = qi.fq_weight_in if W else (lambda w, s: w)
    hscale = qat.s_h * (2.0 ** (8 - hbits))          # same range, finer steps when hbits > 8
    hmax = 2 ** (hbits - 1) - 1
    sh = hscale.view(1, -1, 1, 1)
    z = F.conv2d(qi.pad_head(xc), fw(b.head.weight, None), b.head.bias)
    h = F.relu(b._modulate(z, film, 0))
    if H:
        h = qi.fq_act(h, hscale, 0, hmax)
    for i in range(0, len(b.body), 2):
        conv1, conv2 = b.body[i], b.body[i + 1]
        sr = qat.s_r[i // 2] * (2.0 ** (8 - rbits))
        rmax = 2 ** (rbits - 1) - 1
        z = F.conv2d(h, fw(conv1.weight, qat.s_h), conv1.bias, padding=1)
        r = F.relu(b._modulate(z, film, 1 + i // 2))
        if R:
            r = qi.fq_act(r, sr, 0, rmax)
        d = F.conv2d(r, fw(conv2.weight, qat.s_r[i // 2]), conv2.bias, padding=1)
        if H:
            h = h + torch.round(d / sh) * sh
            h = torch.maximum(torch.minimum(h, hmax * sh), -(hmax + 1) * sh)
        else:
            h = h + d
    t = F.conv2d(F.relu(h), fw(b.tail.weight, qat.s_h), b.tail.bias, padding=1)
    if T:
        step = 255.0 * (1 << qi.FRAC)
        t = torch.round(t * step) / step
    out = qat._unplanes(xc + qi.CENTER + t, height, width)
    return tuple((o * 255.0).round().clamp(0, 255) for o in out)


def runner(**flags):
    def run(y, u, v, level):
        with torch.no_grad():
            return forward(y.float() / 255.0, u.float() / 255.0, v.float() / 255.0, level, **flags)
    return run


pilot_model = pilot.load_model(ROOT / "outputs/p17_hybrid_pilot/train/best.pt", device)
print(f"pilot float filter (before fine-tuning): {pilot.validation_gain(pilot_model, val, device):+.4f} dB")
for name, flags in [("fine-tuned weights, no quantisation", {}),
                    ("weights int8 only", {"W": True}),
                    ("block middle ReLU int8 only", {"R": True}),
                    ("residual stream int8 only", {"H": True}),
                    ("tail rounding only", {"T": True}),
                    ("all (the integer filter)", {"W": True, "R": True, "H": True, "T": True}),
                    ("all, residual stream 12-bit", {"W": True, "R": True, "H": True, "T": True, "hbits": 12}),
                    ("all, residual stream 16-bit", {"W": True, "R": True, "H": True, "T": True, "hbits": 16}),
                    ("all, ReLU 12-bit + residual 16-bit", {"W": True, "R": True, "H": True, "T": True, "hbits": 16, "rbits": 12})]:
    print(f"{name:40s} {crops_gain(runner(**flags), val, device):+.4f} dB", flush=True)
