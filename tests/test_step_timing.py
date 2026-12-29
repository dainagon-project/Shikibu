# 時間の内訳（どこが律速か）のログの確認。変更禁止ではない。
#
# ■ train 行に data_wait_sec（ローダーを待った秒数）と data_wait_frac（その割合、0〜1）が入る（NNUE・DL）
# ■ val 行と save 行に seconds（かかった秒数）が入る
# ■ 監視ツールの表示に「データ待ち」の行が出る
import json
import os
import subprocess
import sys

from m2_data import make_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import shk_monitor  # noqa: E402


def env():
    e = dict(os.environ)
    e["PYTHONPATH"] = os.path.join(ROOT, "python") + os.pathsep + e.get("PYTHONPATH", "")
    return e


def rows(out):
    return [json.loads(x) for x in open(os.path.join(out, "log.jsonl"), encoding="utf-8") if x.strip()]


def check_rows(rs):
    trains = [r for r in rs if r["type"] == "train"]
    assert trains
    for r in trains:
        assert r["data_wait_sec"] >= 0
        assert 0.0 <= r["data_wait_frac"] <= 1.0
    for kind in ("val", "save"):
        got = [r for r in rs if r["type"] == kind]
        assert got and all(r["seconds"] >= 0 for r in got), kind


def test_nnue_timing(tmp_path):
    paths, _ = make_dataset(str(tmp_path / "d"), n_files=2, per_file=2000)
    out = tmp_path / "out"
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        "[data]\n"
        f"train_glob = {json.dumps(str(tmp_path / 'd' / 'data_00.psv'))}\n"
        f"val_path = {json.dumps(paths[1])}\n"
        "num_threads = 2\n"
        "[model]\nnetwork = \"RayPair_v0Network\"\n"
        "[train]\nbatch_size = 256\ntotal_steps = 20\nmax_steps = 20\neval_scale = 600.0\n"
        "device = \"cpu\"\nscale_sample = 2000\nlog_every_steps = 5\nval_every_steps = 10\nval_positions = 500\n"
        f"[output]\nout_dir = {json.dumps(str(out))}\n", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "shikibu", "train", "--config", str(cfg)],
                       cwd=ROOT, env=env(), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-800:]
    check_rows(rows(out))
    text, _ = shk_monitor.render(str(cfg))
    assert "データ待ち" in text


def test_dl_timing(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "tests"))
    import test_m11_acceptance as M

    pos = M._random_positions(1200, 3)
    arr = M._psv(pos, 4)
    d = tmp_path / "train"
    d.mkdir()
    M._write(str(d / "t0.psv"), arr[:900])
    vdir = tmp_path / "val"
    vdir.mkdir()
    M._write(str(vdir / "v.psv"), arr[900:])
    M._hcpe_file(str(vdir / "v.hcpe"), pos[900:])
    out = tmp_path / "out"
    cfg = tmp_path / "c.toml"
    cfg.write_text(M._config(tmp_path, f"{d}/*.psv", vdir / "v.psv", f"{vdir}/*.hcpe", out, 6), encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "shikibu", "train", "--config", str(cfg)],
                       cwd=ROOT, env=env(), capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stderr[-800:]
    check_rows(rows(out))
