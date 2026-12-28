"""The sender's WebGPU filter (src/nvc/hybrid/wgpu_filter.py): the player's WGSL, bit-exact."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

wgpu = pytest.importorskip("wgpu")
from nvc.hybrid import intfilter as qi  # noqa: E402
from nvc.hybrid import wgpu_filter as wf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web" / "hybrid"
sys.path.insert(0, str(ROOT / "scripts"))
MODELS = {"model": Path("C:/hybrid_scratch/h2_int/int_tables.npz"),
          "model_full": Path("C:/hybrid_scratch/v2_full/int_tables.npz"),
          "model_s3_c": Path("C:/hybrid_scratch/s3_c/int_tables.npz"),
          "model_pilot_fix": Path("C:/hybrid_scratch/h2_fix/int_tables.npz"),
          "model_full_fix": Path("C:/hybrid_scratch/v2_full_fix/int_tables.npz"),
          "model_light_fix": Path("C:/hybrid_scratch/v2_light_fix/int_tables.npz"),
          "model_light": Path("C:/hybrid_scratch/v2_light/int_tables.npz")}
NODE = shutil.which("node")


def _js_shaders(tmp_path) -> dict:
    """The player's own shader text, from web/hybrid/filter.js run under Node."""
    mod = tmp_path / "filter.mjs"
    mod.write_text((WEB / "filter.js").read_text(encoding="utf-8"), encoding="utf-8")
    shutil.copy(WEB / "correction.js", tmp_path)
    layers = sorted({(L["in_words"], L["out_ch"], L["mode"])
                     for m in MODELS for L in json.loads((WEB / m / "filter.json").read_text())["layers"]})
    script = tmp_path / "dump.mjs"
    script.write_text(
        "import { shaderSources as s } from './filter.mjs';\n"
        f"const layers = {json.dumps(layers)};\n"
        "const out = { tile: s.tile(), pack6: s.packShader(6), compose: s.COMPOSE_SHADER, conv: {} };\n"
        "for (const [i, o, m] of layers) out.conv[`${i},${o},${m}`] = s.convShader(i, o, m);\n"
        "process.stdout.write(JSON.stringify(out));\n", encoding="utf-8")
    return json.loads(subprocess.run([NODE, str(script)], capture_output=True, check=True,
                                     cwd=tmp_path).stdout)


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_same_wgsl_as_the_player(tmp_path):
    js = _js_shaders(tmp_path)
    assert js["tile"] == {"TW": wf.TW, "TH": wf.TH, "PX": wf.PX, "CG48": wf.CG48}
    assert js["pack6"] == wf.pack_shader(6)
    assert js["compose"] == wf.COMPOSE_SHADER
    assert len(js["conv"]) >= 8
    for key, text in js["conv"].items():
        i, o, m = key.split(",")
        assert text == wf.conv_shader(int(i), int(o), m), key


def _adapter():
    try:
        return wf.pick_adapter("integrated")
    except RuntimeError:
        pytest.skip("no integrated GPU")


def _frame(h, w, seed):
    rng = np.random.default_rng(seed)
    clip = lambda a: np.clip(a, 0, 255).astype(np.uint8)  # noqa: E731
    return (clip(rng.normal(128, 60, (h, w))), clip(rng.normal(128, 30, (h // 2, w // 2))),
            clip(rng.normal(128, 30, (h // 2, w // 2))))


def _flat(planes):
    return np.concatenate([p.ravel() for p in planes])


@pytest.mark.parametrize("model", list(MODELS))
def test_bit_exact_with_the_reference(model):
    if not MODELS[model].is_file():
        pytest.skip("tables not on this machine")
    from hybrid import load_tables
    tables = load_tables(MODELS[model])
    gf = wf.GpuFilter(WEB / model, 96, 64, adapter=_adapter())
    for seed in range(2):
        y, u, v = _frame(64, 96, seed)
        levels = [0, 7, 14] if seed == 0 else [3, 11]
        outs = gf.filter(_flat((y, u, v)), levels)
        for lv, out in zip(levels, outs):
            assert np.array_equal(out, _flat(qi.int_forward_numpy(tables, y, u, v, lv))), (model, lv)


def test_bit_exact_at_1080p_on_a_real_frame():
    path = Path("C:/pilot_scratch/dev/CityAlley_1920x1080_50fps_96f.yuv")
    if not path.is_file() or not MODELS["model"].is_file():
        pytest.skip("data not on this machine")
    from hybrid import load_tables
    tables = load_tables(MODELS["model"])
    size = 1920 * 1080 * 3 // 2
    flat = np.fromfile(path, np.uint8, size, offset=17 * size)
    y = flat[:1920 * 1080].reshape(1080, 1920)
    u = flat[1920 * 1080:1920 * 1080 * 5 // 4].reshape(540, 960)
    v = flat[1920 * 1080 * 5 // 4:].reshape(540, 960)
    gf = wf.GpuFilter(WEB / "model", 1920, 1080, adapter=_adapter())
    out = gf.filter(flat, [9])[0]
    assert np.array_equal(out, _flat(qi.int_forward_numpy(tables, y, u, v, 9)))


def test_scores_are_the_squared_errors():
    gf = wf.GpuFilter(WEB / "model", 96, 64, adapter=_adapter())
    src = _flat(_frame(64, 96, 5))
    dec = _flat(_frame(64, 96, 6))
    levels = [4, 5, 6]
    outs = gf.filter(dec, levels)
    sse = gf.scores(src, dec, levels)
    ys, cs = 96 * 64, 48 * 32

    def planes_sse(a):
        d = (a.astype(np.int64) - src.astype(np.int64)) ** 2
        return [d[:ys].sum(), d[ys:ys + cs].sum(), d[ys + cs:].sum()]
    want = np.array([planes_sse(o) for o in outs] + [planes_sse(dec)])
    assert np.array_equal(sse, want)
    p = wf.psnr_from_sse(np.vstack([sse, [[0, 0, 0]]]), 96, 64)
    assert p[-1].tolist() == [100.0, 100.0, 100.0] and np.all(p[:-1] < 100)


UNITS = {"model_s3_c": "s3_c", "model_pilot_fix": "pilot_fix", "model_full_fix": "full_fix", "model_light_fix": "light_fix",
         "model_light": "light"}


def _before_the_tail(tables, planes, level):
    """(features [I, H, W], the picture's 24 planes), from the reference."""
    cfg, L = tables["config"], tables["layers"]
    base = qi._filter_planes_np(cfg, *planes)
    h = qi._requant_np(qi._conv_np(base - 128, L["head"]["w"], pad=-128), L["head"], level, 0, qi.ACT_MAX)
    for i in range(0, 2 * tables["blocks"], 2):
        r = qi._requant_np(qi._conv_np(h, L[f"body{i}"]["w"]), L[f"body{i}"], level, 0, qi.ACT_MAX)
        d = qi._requant_np(qi._conv_np(r, L[f"body{i + 1}"]["w"]), L[f"body{i + 1}"], level)
        h = np.clip(h + d, -128, qi.ACT_MAX)
    return np.maximum(h, 0), base


@pytest.mark.parametrize("model", list(UNITS))
def test_the_senders_corrected_scores_and_sums(model):
    """`scores_with` equals the reference filter with the corrected last layer; the sums equal numpy's."""
    if not MODELS[model].is_file():
        pytest.skip("tables not on this machine")
    from hybrid import load_tables
    from nvc.hybrid import correction as co
    tables = load_tables(MODELS[model])
    units = np.array(json.loads((ROOT / "configs" / f"hybrid_correction_{UNITS[model]}.json").read_text())["units"])
    w, h = 104, 72                                      # 468 positions: the last workgroup is not full
    gf = wf.GpuFilter(WEB / model, w, h, adapter=_adapter(), slots=4, corrections=True)
    mine = tables["layers"]["tail"]
    assert all(np.array_equal(gf.tail[k], np.asarray(mine[k]).reshape(gf.tail[k].shape)) for k in ("w", "M", "k", "C"))
    rng = np.random.default_rng(3)
    planes, src = _frame(h, w, 11), _flat(_frame(h, w, 12))
    layers = []
    for t in range(2):
        q = np.zeros((len(units), 24), np.int64)
        q[rng.integers(0, len(units), 40), rng.integers(0, 24, 40)] = rng.integers(-6, 7, 40)
        layers.append(co.fold(mine, q, 3 + t, units))
        gf.load_tail(t, layers[-1])
    levels = [2, 3, 9, 14]

    def sse(t, lv):
        y, u, v = qi.int_forward_numpy(t, *planes, lv)
        d = (_flat((y, u, v)).astype(np.int64) - src) ** 2
        return [d[:w * h].sum(), d[w * h:w * h * 5 // 4].sum(), d[w * h * 5 // 4:].sum()]

    plain, with_it = gf.scores_with(src, _flat(planes), levels, (0, 1))
    assert np.array_equal(plain[:4], [sse(tables, lv) for lv in levels])
    assert np.array_equal(plain, gf.scores(src, _flat(planes), levels))
    for t in range(2):
        changed = {**tables, "layers": {**tables["layers"], "tail": layers[t]}}
        assert np.array_equal(with_it[t], [sse(changed, lv) for lv in levels]), t
    assert not np.array_equal(with_it[0], plain[:4])

    assert gf.finish_sums() is None
    gf.scores_with(src, _flat(planes), levels, (0,))
    gf.start_sums(2)
    g, b, e, n = gf.finish_sums()
    a, base = _before_the_tail(tables, planes, 9)
    corr = qi._requant_np(qi._conv_np(a, mine["w"]), mine, 9, shift=False)
    ys, cs = w * h, w * h // 4
    want = qi._filter_planes_np(tables["config"], src[:ys].reshape(h, w), src[ys:ys + cs].reshape(h // 2, w // 2),
                                src[ys + cs:].reshape(h // 2, w // 2))
    r = ((want - base) * 256 - corr).reshape(24, -1).astype(np.float64)
    x = np.vstack([a.reshape(len(units) - 1, -1), np.ones((1, r.shape[1]))]).astype(np.float64)
    assert n == r.shape[1] == 468
    assert np.array_equal(g, x @ x.T)
    assert np.array_equal(b * 256, x @ r.T)
    assert np.allclose(e, (r ** 2).sum(1) / 65536, rtol=3e-3)
