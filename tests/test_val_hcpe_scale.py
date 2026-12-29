"""DL の hcpe の検証の尺度（data.val_hcpe_eval_scale）。変更禁止ではない。

- 既定は従来どおり 600
- "train" は学習の eval_scale、"auto" は検証データから推定、数ならその値。使った値が val 行の eval_scale に出る
- 知らない値は断る
"""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import test_m11_acceptance as M  # noqa: E402


def env():
    e = dict(os.environ)
    e["PYTHONPATH"] = os.path.join(ROOT, "python") + os.pathsep + e.get("PYTHONPATH", "")
    return e


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("vh")
    pos = M._random_positions(1000, 3)
    arr = M._psv(pos, 4)
    d = tmp / "train"
    d.mkdir()
    M._write(str(d / "t0.psv"), arr[:800])
    vdir = tmp / "val"
    vdir.mkdir()
    M._write(str(vdir / "v.psv"), arr[800:])
    M._hcpe_file(str(vdir / "v.hcpe"), pos[800:])
    return d, vdir


def run(tmp_path, data, setting):
    d, vdir = data
    out = tmp_path / "out"
    text = M._config(tmp_path, f"{d}/*.psv", vdir / "v.psv", f"{vdir}/*.hcpe", out, 3)
    if setting is not None:
        text = text.replace("num_threads = 2\n", f"num_threads = 2\nval_hcpe_eval_scale = {setting}\n")
    cfg = tmp_path / "c.toml"
    cfg.write_text(text, encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "shikibu", "train", "--config", str(cfg)],
                       cwd=ROOT, env=env(), capture_output=True, text=True, timeout=900)
    rows = []
    if os.path.exists(out / "log.jsonl"):
        rows = [json.loads(x) for x in open(out / "log.jsonl", encoding="utf-8")]
    return r, rows


def hcpe_scales(rows):
    return {r["eval_scale"] for r in rows if r.get("type") == "val" and r.get("source") == "hcpe"}


@pytest.mark.parametrize("setting,expect", [(None, 600.0), ('"train"', 600.0), ("450", 450.0)])
def test_fixed_and_train_scales(tmp_path, data, setting, expect):
    # 学習の eval_scale は設定で 600（_config）なので、"train" も 600
    r, rows = run(tmp_path, data, setting)
    assert r.returncode == 0, r.stderr[-800:]
    assert hcpe_scales(rows) == {expect}


def test_auto_scale_is_estimated(tmp_path, data):
    r, rows = run(tmp_path, data, '"auto"')
    assert r.returncode == 0, r.stderr[-800:]
    (s,) = hcpe_scales(rows)
    assert 50.0 <= s <= 5000.0


def test_unknown_value_is_refused(tmp_path, data):
    r, _ = run(tmp_path, data, '"maybe"')
    assert r.returncode != 0 and "val_hcpe_eval_scale" in (r.stdout + r.stderr)
