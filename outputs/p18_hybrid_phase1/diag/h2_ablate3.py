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



from hybrid import calibration_batches
batches = calibration_batches(pairs, device, count=8)
LV = 15

def level_scales(model):
    """per level: median over channels of (per-level quantile scale / pooled scale)"""
    a_h, a_r = [], []
    for l in range(LV):
        tmp = qi.QATFilter(model.base, centre_head=False).to(device).eval()
        forced = [(y, u, v, torch.full_like(lv, l)) for y, u, v, lv in batches]
        qi.calibrate(tmp, forced, quantile=0.9999)
        a_h.append(float((tmp.s_h / model.s_h).median()))
        a_r.append([float((tmp.s_r[i] / model.s_r[i]).median()) for i in range(model.s_r.shape[0])])
    return torch.tensor(a_h, device=device), torch.tensor(a_r, device=device)

def forward(m, y, u, v, level, a_h=None, a_r=None):
    b = m.base
    xc, height, width = m._planes(y, u, v)
    film = m._film(level, xc.shape[0])
    fw = qi.fq_weight_in
    n = xc.shape[0]
    ah = a_h[level].view(n, 1, 1, 1) if a_h is not None else torch.ones(n, 1, 1, 1, device=device)
    sh = m.s_h.view(1, -1, 1, 1) * ah
    z = F.conv2d(qi.pad_head(xc), fw(b.head.weight, None), b.head.bias)
    h = qi.fq_act(F.relu(b._modulate(z, film, 0)), sh, 0, 127)
    for i in range(0, len(b.body), 2):
        conv1, conv2 = b.body[i], b.body[i + 1]
        ar = a_r[level, i // 2].view(n, 1, 1, 1) if a_r is not None else torch.ones(n, 1, 1, 1, device=device)
        sr = m.s_r[i // 2].view(1, -1, 1, 1) * ar
        z = F.conv2d(h, fw(conv1.weight, m.s_h), conv1.bias, padding=1)
        r = qi.fq_act(F.relu(b._modulate(z, film, 1 + i // 2)), sr, 0, 127)
        d = F.conv2d(r, fw(conv2.weight, m.s_r[i // 2]), conv2.bias, padding=1)
        h = h + torch.round(d / sh) * sh
        h = torch.maximum(torch.minimum(h, 127 * sh), -128 * sh)
    t = F.conv2d(F.relu(h), fw(b.tail.weight, m.s_h), b.tail.bias, padding=1)
    step = 255.0 * (1 << qi.FRAC)
    t = torch.round(t * step) / step
    out = m._unplanes(xc + qi.CENTER + t, height, width)
    return tuple((o * 255.0).round().clamp(0, 255) for o in out)

def runner(m, **kw):
    def run(y, u, v, level):
        with torch.no_grad():
            return forward(m, y.float() / 255.0, u.float() / 255.0, v.float() / 255.0, level, **kw)
    return run

a_h, a_r = level_scales(qat)
print("fine-tuned a_h per level:", [round(x, 3) for x in a_h.tolist()])
print("fine-tuned a_r block 0  :", [round(x, 3) for x in a_r[:, 0].tolist()])
print(f"fine-tuned  one scale for all levels        {crops_gain(runner(qat), val, device):+.4f} dB", flush=True)
print(f"fine-tuned  per-level scalar x per-channel  {crops_gain(runner(qat, a_h=a_h, a_r=a_r), val, device):+.4f} dB", flush=True)
from hybrid import fresh_qat
p = fresh_qat(ROOT / "outputs/p17_hybrid_pilot/train/best.pt", device).eval()
qi.calibrate(p, calibration_batches(pairs, device), quantile=0.9999)
pa_h, pa_r = level_scales(p)
print("pilot a_h per level:", [round(x, 3) for x in pa_h.tolist()])
print(f"pilot       one scale for all levels        {crops_gain(runner(p), val, device):+.4f} dB", flush=True)
print(f"pilot       per-level scalar x per-channel  {crops_gain(runner(p, a_h=pa_h, a_r=pa_r), val, device):+.4f} dB", flush=True)
