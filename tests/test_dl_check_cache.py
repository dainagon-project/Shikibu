"""DL の開始前の確認の保存（data.check_cache）。変更禁止ではない。

- 1 回目は miss で保存し、2 回目は hit で読むだけ。eval_scale は 1 回目と同じ
- データのファイルが変われば作り直す（miss）
- 勝敗が欠損した組は、保存された結果からでも止める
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


def setup(tmp_path):
    pos = M._random_positions(1200, 3)
    arr = M._psv(pos, 4)
    d = tmp_path / "train"
    d.mkdir()
    M._write(str(d / "t0.psv"), arr[:900])
    vdir = tmp_path / "val"
    vdir.mkdir()
    M._write(str(vdir / "v.psv"), arr[900:])
    M._hcpe_file(str(vdir / "v.hcpe"), pos[900:])
    return d, vdir, arr


def write_cfg(tmp_path, d, vdir, name):
    out = tmp_path / name
    text = M._config(tmp_path, f"{d}/*.psv", vdir / "v.psv", f"{vdir}/*.hcpe", out, 2)
    text = text.replace("num_threads = 2\n", "num_threads = 2\ncheck_cache = true\n")
    text = text.replace('eval_scale = 600\n', 'eval_scale = "auto"\n')
    cfg = tmp_path / f"{name}.toml"
    cfg.write_text(text, encoding="utf-8")
    return cfg, out


def run(cfg):
    return subprocess.run([sys.executable, "-m", "shikibu", "train", "--config", str(cfg)],
                          cwd=ROOT, env=env(), capture_output=True, text=True, timeout=900)


def startup(out):
    rows = [json.loads(x) for x in open(os.path.join(out, "log.jsonl"), encoding="utf-8")]
    st = next(r for r in rows if r.get("type") == "startup")
    start = next(r for r in rows if r.get("type") == "start")
    return st, start


def test_second_run_reads_the_saved_check(tmp_path):
    d, vdir, arr = setup(tmp_path)
    c1, o1 = write_cfg(tmp_path, d, vdir, "a")
    r = run(c1)
    assert r.returncode == 0, r.stderr[-800:]
    s1, start1 = startup(o1)
    assert list(s1["check_cache"].values()) == ["miss"]
    assert os.path.exists(d / "shikibu_check_cache.json")
    c2, o2 = write_cfg(tmp_path, d, vdir, "b")
    r = run(c2)
    assert r.returncode == 0, r.stderr[-800:]
    s2, start2 = startup(o2)
    assert list(s2["check_cache"].values()) == ["hit"]
    assert json.dumps(start1.get("eval_scales"), sort_keys=True) == json.dumps(start2.get("eval_scales"), sort_keys=True)
    # データが変われば作り直す
    M._write(str(d / "t0.psv"), arr[:800])
    c3, o3 = write_cfg(tmp_path, d, vdir, "c")
    r = run(c3)
    assert r.returncode == 0, r.stderr[-800:]
    assert list(startup(o3)[0]["check_cache"].values()) == ["miss"]


def test_missing_results_still_stop_on_a_hit(tmp_path):
    d, vdir, arr = setup(tmp_path)
    bad = arr[:900].copy()
    bad["game_result"] = 0  # 勝敗がすべて 0（欠損とみなされる）
    M._write(str(d / "t0.psv"), bad)
    c1, _ = write_cfg(tmp_path, d, vdir, "a")
    r1 = run(c1)
    c2, _ = write_cfg(tmp_path, d, vdir, "b")
    r2 = run(c2)
    for r in (r1, r2):
        assert r.returncode != 0 and "欠損" in (r.stdout + r.stderr)
