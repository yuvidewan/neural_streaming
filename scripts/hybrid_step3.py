"""Step 3 of docs/PLAN_more_savings.md: three short training trials for the camera filter, and the one
candidate they may give. The settings and the bars were fixed in the plan before trial A.

    python scripts/hybrid_step3.py start            # which filter B and C go on from
    python scripts/hybrid_step3.py train b|c        # 2 h; goes on after a stop
    python scripts/hybrid_step3.py gate a|b|c       # held-out bar and exactness
    python scripts/hybrid_step3.py candidate        # the best trial that passed (exit 3: none)
    python scripts/hybrid_step3.py score BASE       # candidate and pilot_fix, camera, the shipped sender
    python scripts/hybrid_step3.py verdict          # exit 3: it cannot replace pilot_fix

and the light filter once more, trained by hybrid_v2_train.py --model light_fix:

    python scripts/hybrid_step3.py light-start      # which loss it is trained with
    python scripts/hybrid_step3.py light-gate       # the run is complete and its tables are exact
    python scripts/hybrid_step3.py light-score BASE # light_fix and light v2, 720p and 480p, the shipped sender
    python scripts/hybrid_step3.py light-verdict    # exit 3: it cannot replace light v2

Trial A is trained by outputs/p21_more_savings/step3/run_a.sh, the rest is run by run_bc.sh there and the
light filter by run_light.sh."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "p21_more_savings" / "step3"
SCRATCH = Path("C:/hybrid_scratch")
SHIPPED = SCRATCH / "h2_fix"
BAR_A, BETTER = 0.428, 0.010                 # dB, held-out
FIRST, POINTS, HOURS = "x264_lowdelay", 0.3, 2.0
LIGHT_POINTS, LIGHT_SETS = 0.5, ("camera720", "camera480")
OTHERS = ("x264_default", "x264_veryfast_lowdelay", "nvenc_lowlatency", "qsv_lowdelay")
MISSED = 3                                   # exit code: a bar was missed, nothing went wrong


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def write(name: str, data) -> None:
    (OUT / name).write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(name, json.dumps(data), flush=True)


def finished(state: dict | None) -> bool:
    return state is not None and state["seconds"] >= state["hours"] * 3600


def choose_start(a: dict | None, shipped: dict) -> dict:
    """The better of trial A and pilot_fix on the held-out crops, whether or not A passed its bar."""
    if not finished(a):
        raise SystemExit("trial A has not finished")
    if a["best"] > shipped["best"]:
        return {"filter": "s3_a", "folder": str(SCRATCH / "s3_a"), "gain_db": a["best"], "learned_scales": True}
    return {"filter": "pilot_fix", "folder": str(SHIPPED), "gain_db": shipped["best"], "learned_scales": False}


def judge(trial: str, state: dict | None, start: dict | None, differ: int) -> dict:
    if not finished(state):
        raise SystemExit(f"trial {trial} has not finished")
    bar = BAR_A if trial == "a" else start["gain_db"] + BETTER
    first = state["validation"][0]["int_gain_db"]
    if trial != "a" and abs(first - start["gain_db"]) > 1e-3:
        raise SystemExit(f"trial {trial} began at {first:+.4f} dB, not at its start's {start['gain_db']:+.4f} dB")
    return {"trial": trial, "best_db": state["best"], "bar_db": bar, "samples_differ": differ, "steps": state["step"],
            "checks_db": [round(v["int_gain_db"], 4) for v in state["validation"]], "passed": state["best"] >= bar and differ == 0}


def best_passed(gates: list[dict | None]) -> dict | None:
    passed = [g for g in gates if g and g["passed"]]
    return max(passed, key=lambda g: g["best_db"]) if passed else None


def decide(rates: dict[str, dict[str, dict[str, float]]], points: float = POINTS, shipped: str = "pilot_fix") -> dict:
    """`rates`: base -> filter -> video -> BD-rate. At least 0.3 points (light filter: 0.5) better on x264
    low-delay, and no worse on the mean of any other base."""
    means = {b: {m: sum(r.values()) / len(r) for m, r in x.items()} for b, x in rates.items()}
    gain = {b: m[shipped] - m["candidate"] for b, m in means.items()}      # points, positive: better
    ok = gain[FIRST] >= points and all(g >= 0 for g in gain.values())
    complete = set(gain) == {FIRST, *OTHERS}
    return {"means": means, "points_better": gain, "per_video": rates, "complete": complete, "can_replace": ok, "replaces": ok and complete}


def light_loss(gates: list[dict | None], verdict: dict | None) -> dict:
    """Trial C's loss belongs in the light filter's run (its last quarter) if C passed its bar, unless C
    turned out worse than pilot_fix on the camera videos with x264 low-delay."""
    if None in gates:
        raise SystemExit("the three trials have not all been judged")
    best = best_passed(gates)
    if best is None:
        return {"loss": "mse", "why": "no trial passed its bar"}
    if best["trial"] != "c":
        raise SystemExit(f"trial {best['trial']} passed: its setting is not built into the light filter's run")
    if verdict is None:
        raise SystemExit("trial C has not been scored on the camera videos")
    points = verdict["points_better"][FIRST]
    return {"loss": "db" if points >= 0 else "mse", "why": f"trial C passed its bar and is {points:+.2f} points better than pilot_fix on {FIRST}"}


def score_file(filter_name: str, base: str, set_name: str = "camera1080") -> Path:
    return OUT / "scores" / f"{filter_name}_{base}_{set_name}.json.gz"


def score(filter_name: str, base: str, set_name: str = "camera1080") -> int:
    (OUT / "scores").mkdir(exist_ok=True)
    return subprocess.run([sys.executable, "-u", "scripts/hybrid_savings.py", "score", "--model", filter_name, "--set", set_name, "--base", base,
                           "--out", str(score_file(filter_name, base, set_name))], cwd=ROOT).returncode


def light_rates(filter_name: str, base: str) -> dict[str, float] | None:
    """All eight results of a light filter on a base: four videos at 720p and the same four at 480p."""
    both = {s: rates_of(filter_name, base, s) for s in LIGHT_SETS}
    return None if None in both.values() else {f"{s[6:]}p/{v}": r for s, x in both.items() for v, r in x.items()}


def rates_of(filter_name: str, base: str, set_name: str = "camera1080") -> dict[str, float] | None:
    import hybrid_savings as hs
    data, plain = hs.e.read_json(score_file(filter_name, base, set_name)), hs.anchors(set_name)
    if data is None or any(len(p) != len(hs.e.POINTS) for p in data["points"].values()) or len(data["points"]) != 4:
        return None
    return {v: hs.fair.compare(hs.fair.curve_of(plain[v][base]), hs.fair.curve_of([p["corrected"] for p in points]), band=None)["bd_rate"]
            for v, points in data["points"].items()}


def main() -> int:
    what = sys.argv[1:]
    OUT.mkdir(parents=True, exist_ok=True)
    start = read(OUT / "start.json")
    if what == ["start"]:
        write("start.json", choose_start(read(SCRATCH / "s3_a" / "state.json"), read(SHIPPED / "state.json")))
    elif what[:1] == ["train"] and what[1:] in (["b"], ["c"]):
        t = what[1]
        more = ["--learn-scales", "--scale-lr", "1e-4"] if start["learned_scales"] else []
        return subprocess.run([sys.executable, "-u", "scripts/hybrid.py", "train-int", "--start", str(Path(start["folder"]) / "int_best.pt"),
                               "--pairs", "C:/hybrid_scratch/pairs", "--out", str(SCRATCH / f"s3_{t}"), "--hours", str(HOURS), "--average", "--cosine",
                               "--loss", "mse" if t == "b" else "db", "--resume", "--workers", "2", "--no-pin", *more], cwd=ROOT).returncode
    elif what[:1] == ["gate"] and what[1:] in (["a"], ["b"], ["c"]):
        import hybrid_v2_eval as e
        t = what[1]
        write(f"gate_{t}.json", judge(t, read(SCRATCH / f"s3_{t}" / "state.json"), start, e.samples_differ_on_real_frames(f"s3_{t}")))
    elif what == ["candidate"]:
        best = best_passed([read(OUT / f"gate_{t}.json") for t in "abc"])
        write("candidate.json", {"filter": best and f"s3_{best['trial']}", "best_db": best and best["best_db"]})
        return 0 if best else MISSED
    elif what[:1] == ["score"] and what[1:] and what[1] in (FIRST, *OTHERS):
        return next((r for name in (read(OUT / "candidate.json")["filter"], "pilot_fix") if (r := score(name, what[1]))), 0)
    elif what == ["verdict"]:
        name = read(OUT / "candidate.json")["filter"]
        rates = {b: {"candidate": rates_of(name, b), "pilot_fix": rates_of("pilot_fix", b)} for b in (FIRST, *OTHERS)}
        v = decide({b: r for b, r in rates.items() if None not in r.values()})
        write("verdict.json", {"candidate": name, **v})
        return 0 if v["can_replace"] else MISSED
    elif what == ["light-start"]:
        write("light_start.json", light_loss([read(OUT / f"gate_{t}.json") for t in "abc"], read(OUT / "verdict.json")))
    elif what == ["light-gate"]:
        import hybrid_v2_eval as e
        new, old = (read(e.models_dir(m) / "state.json") for m in ("light_fix", "light"))
        if not (finished(new) and new.get("done")):
            raise SystemExit("the light filter's run has not finished")
        if new["loss"] != read(OUT / "light_start.json")["loss"]:
            raise SystemExit("the light filter was not trained with the loss that was decided")
        differ = e.samples_differ_on_real_frames("light_fix")
        picked = next(v for v in reversed(new["validation"]) if v["int_gain_db"] == new["best"])
        write("light_gate.json", {"loss": new["loss"], "picked_at_step": picked["step"], "best_db": picked["groups"]["all"], "best_crops_db": picked["groups"]["crops"], "light_v2_db": old["best"], "samples_differ": differ, "steps": new["step"],
                                  "checks_db": [round(v["groups"]["all"], 4) for v in new["validation"]],
                                  "checks_crops_db": [round(v["groups"]["crops"], 4) for v in new["validation"]]})
        if differ:
            raise SystemExit("the exported tables are not exact")
    elif what[:1] == ["light-score"] and what[1:] and what[1] in (FIRST, *OTHERS):
        return next((r for name in ("light_fix", "light") for s in LIGHT_SETS if (r := score(name, what[1], s))), 0)
    elif what == ["light-verdict"]:
        rates = {b: {"candidate": light_rates("light_fix", b), "light": light_rates("light", b)} for b in (FIRST, *OTHERS)}
        v = decide({b: r for b, r in rates.items() if None not in r.values()}, LIGHT_POINTS, "light")
        write("light_verdict.json", {"candidate": "light_fix", **v})
        return 0 if v["can_replace"] else MISSED
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
