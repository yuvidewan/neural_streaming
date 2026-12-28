"""The shipped filters are the same ones in the player, the sender and the checker (decisions of
2026-12-23, 2026-12-27 and 2026-12-29), and every released version stays in the player's list (R22)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web" / "hybrid"
sys.path.insert(0, str(ROOT / "scripts"))
import hybrid_live as hl  # noqa: E402
import hybrid_player_check as pc  # noqa: E402
import hybrid_v2_eval as ev  # noqa: E402

TABLE = json.loads((WEB / "models.json").read_text(encoding="utf-8"))["versions"]
# version -> sha256 of every filter ever released: never change or remove a line, only add
RELEASED = {
    "6": "97ebde6e9ae7342c6d7bfb9c0b0445d6ccc291be8b9e66a0bd08b812fcfafffe",    # pilot, 2026-12-18
    "1": "d437daa2a8097a7db2b4c1596952018f5308e20395170f13d075b06d72e70c47",    # full v2, 2026-12-18
    "2": "f2c5249cbf8d617ce1eff9cb5b1fc71b3a83d5614da5bf32bc4d877c103b4e5e",    # light v2, 2026-12-18
    "9": "8ca58b8d46a910e495c104ff0e239d4cefc40e78cf47562be7ee8190d68035f2",    # pilot_fix, 2026-12-23
    "8": "f042d3b09f24f651eaaf66449bcc0bf7bb8ac9dcbee1c97db719d67a51a274e7",    # full_fix, 2026-12-23
    "10": "c88f29fe28f5c6ef3dab52d56cc2f39a4eaa92dd08280f50749022b39d124b7a",    # trial C, 2026-12-28
    "11": "9bf925d64c5c9e2a25c5efed9a0db690598793a3c2c17aa2024204275da758b6",    # light_fix, 2026-12-29
}
# built in, its checks not passed yet (scripts/hybrid_new_filter.py): no source gets it by default; it moves to
# RELEASED when it ships
WAITING: dict[str, tuple[str, str]] = {}    # version -> (filter, sha256)


def test_every_released_version_stays_and_its_files_are_the_released_ones():
    assert {v: m["sha256"] for v, m in TABLE.items()} == RELEASED | {v: sha for v, (_, sha) in WAITING.items()}
    assert not set(RELEASED) & set(WAITING) and not {n for n, _ in WAITING.values()} & {*hl.SHIPPED.values(), hl.SMALL}
    for m in TABLE.values():
        meta = json.loads((WEB / m["folder"] / "filter.json").read_text(encoding="utf-8"))
        assert meta["sha256"] == m["sha256"]
        # the weights themselves: *.bin is git-ignored by default, so a new filter's file is easy to
        # leave out of a commit (it happened on 2026-12-10 and 2026-12-23)
        weights = (WEB / m["folder"] / "filter.bin").read_bytes()
        assert hashlib.sha256(weights).hexdigest() == m["sha256"]


def test_the_sender_the_checker_and_the_scorer_use_the_players_versions():
    for name, (tables, version) in hl.MODELS.items():
        assert TABLE[str(version)]["folder"] == hl.WEB_MODELS[name]
        assert pc.VERSIONS[version] == tables
        assert ev.MODELS[name] == version
        assert ev.models_dir(name) == Path(tables).parent
    assert {str(v) for v in pc.VERSIONS} == set(TABLE) == {str(v) for _, v in hl.MODELS.values()}


@pytest.mark.parametrize("content, height, want", [
    ("camera", 1080, "s3_c"), ("screen", 1080, "full_fix"), ("animation", 858, "full_fix"),
    ("camera", 720, "light_fix"), ("screen", 720, "light_fix"), ("animation", 536, "light_fix"), ("camera", 721, "s3_c")])
def test_the_shipped_filter_for_each_source(content, height, want):
    assert hl.shipped_model(content, height) == want


def test_every_shipped_filter_has_its_level_map_for_the_live_encoder():
    for name in {*hl.SHIPPED.values(), hl.SMALL}:
        path = ROOT / "configs" / f"hybrid_v2_map_{name}_{hl.MAP_BASE['nvenc_cbr']}.json"
        assert len(hl.sender.load_map(path)) > 0, path


def test_the_player_counts_corrections_as_the_sender_does():
    """docs/PLAN_more_savings.md, step 2b: the shipped filters take corrections, in the same units."""
    versions = json.loads((WEB / "models.json").read_text(encoding="utf-8"))["versions"]
    taking = {v["folder"]: v["units"] for v in versions.values() if "units" in v}
    assert set(taking) == {"model_s3_c", "model_pilot_fix", "model_full_fix", "model_light_fix", "model_light"}
    for folder, units in taking.items():
        config = json.loads((ROOT / "configs" / f"hybrid_correction_{folder.removeprefix('model_')}.json").read_text(encoding="utf-8"))
        meta = json.loads((WEB / folder / "filter.json").read_text(encoding="utf-8"))
        assert units == config["units"] and len(units) == 4 * meta["layers"][-1]["in_words"] + 1
