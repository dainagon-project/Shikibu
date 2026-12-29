"""DL の shuffle_warm（少ない件数から学習を始める）。変更禁止ではない。

- shuffle_warm > 0 なら、シャッフル窓を満たす前に学習を始め、最後まで学習して保存・再開できる
- shuffle_buffer より大きい値は断る
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import test_m11_acceptance as M  # noqa: E402


def env():
    e = dict(os.environ)
    e["PYTHONPATH"] = os.path.join(ROOT, "python") + os.pathsep + e.get("PYTHONPATH", "")
    return e


def setup(tmp_path, warm, steps):
    pos = M._random_positions(1200, 3)
    arr = M._psv(pos, 4)
    d = tmp_path / "train"
    d.mkdir(exist_ok=True)
    M._write(str(d / "t0.psv"), arr[:900])
    vdir = tmp_path / "val"
    vdir.mkdir(exist_ok=True)
    M._write(str(vdir / "v.psv"), arr[900:])
    M._hcpe_file(str(vdir / "v.hcpe"), pos[900:])
    out = tmp_path / "out"
    text = M._config(tmp_path, f"{d}/*.psv", vdir / "v.psv", f"{vdir}/*.hcpe", out, steps)
    text = text.replace("shuffle_buffer = 1000\n", f"shuffle_buffer = 1000\nshuffle_warm = {warm}\n")
    cfg = tmp_path / "c.toml"
    cfg.write_text(text, encoding="utf-8")
    return cfg, out


def run(cfg, *extra):
    return subprocess.run([sys.executable, "-m", "shikibu", "train", "--config", str(cfg), *extra],
                          cwd=ROOT, env=env(), capture_output=True, text=True, timeout=900)


def test_warm_start_trains_and_resumes(tmp_path):
    cfg, out = setup(tmp_path, 200, 4)
    r = run(cfg)
    assert r.returncode == 0, r.stderr[-800:]
    cfg.write_text(cfg.read_text(encoding="utf-8").replace("max_steps = 4", "max_steps = 8"), encoding="utf-8")
    r = run(cfg, "--resume")
    assert r.returncode == 0, r.stderr[-800:]
    rows = [json.loads(x) for x in open(out / "log.jsonl", encoding="utf-8")]
    assert rows[-1]["type"] == "end" and rows[-1]["step"] == 8
    st = [x for x in rows if x["type"] == "startup"]
    assert st[0]["shuffle_warm"] == 200
    assert "buffer_fill" not in [x.get("name") for x in rows if x["type"] == "phase"]


def test_warm_larger_than_buffer_is_refused(tmp_path):
    cfg, _ = setup(tmp_path, 5000, 2)
    r = run(cfg)
    assert r.returncode != 0 and "shuffle_warm" in (r.stdout + r.stderr)
