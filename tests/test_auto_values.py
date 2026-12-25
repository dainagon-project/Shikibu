# 設定の「自動」の値（num_threads = 0・out_dir の省略・amp = "auto"）と、お試し（--quick）の確認。変更禁止ではない。
#
# ■ out_dir を空にすると、設定ファイルのあるフォルダに出力する
# ■ num_threads = 0 は、論理コア数 − 1（最低 1）
# ■ amp = "auto" は、CPU なら "off"
# ■ --quick は、設定ファイルを書き換えずに、短い学習を <out_dir>/quick に出す
import json
import os
import subprocess
import sys

import torch

from m2_data import make_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from shikibu import train_common, train_dl  # noqa: E402


def env():
    e = dict(os.environ)
    e["PYTHONPATH"] = os.path.join(ROOT, "python") + os.pathsep + e.get("PYTHONPATH", "")
    return e


def test_resolve_auto(tmp_path):
    cfg = {"output": {"out_dir": ""}, "data": {"num_threads": 0}}
    train_common.resolve_auto(cfg, str(tmp_path / "run" / "config.toml"))
    assert cfg["output"]["out_dir"] == str(tmp_path / "run")
    assert cfg["data"]["num_threads"] == max(1, (os.cpu_count() or 2) - 1)
    cfg = {"output": {"out_dir": "/x"}, "data": {"num_threads": 3}}
    train_common.resolve_auto(cfg, "/y/c.toml")
    assert cfg == {"output": {"out_dir": "/x"}, "data": {"num_threads": 3}}


def test_apply_quick_only_shrinks_buffer():
    cfg = {"train": {"max_steps": 10**6}, "data": {"shuffle_buffer": 500}, "output": {"out_dir": "/o"}}
    train_common.apply_quick(cfg, {"train.max_steps": 10, "data.shuffle_buffer": 1000})
    assert cfg["train"]["max_steps"] == 10
    assert cfg["data"]["shuffle_buffer"] == 500
    assert cfg["output"]["out_dir"] == os.path.join("/o", "quick")


def test_resolve_amp_cpu():
    cpu = torch.device("cpu")
    assert train_dl.resolve_amp("auto", cpu) == "off"
    assert train_dl.resolve_amp("bf16", cpu) == "bf16"


def test_quick_run_in_config_folder(tmp_path):
    paths, _ = make_dataset(str(tmp_path / "d"), n_files=2, per_file=3000)
    run = tmp_path / "run"
    run.mkdir()
    cfg = run / "config.toml"
    cfg.write_text(
        "[data]\n"
        f"train_glob = {json.dumps(str(tmp_path / 'd' / '*.psv'))}\n"
        "num_threads = 0\n"
        "[model]\nnetwork = \"RayPair_v0Network\"\n"
        "[train]\nbatch_size = 256\ntotal_steps = 100000\nmax_steps = 100000\neval_scale = 600.0\n"
        "device = \"cpu\"\nscale_sample = 2000\n"
        "[output]\nout_dir = \"\"\n", encoding="utf-8")
    before = cfg.read_text(encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "shikibu", "train", "--config", str(cfg), "--quick"],
                       cwd=ROOT, env=env(), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-800:]
    assert cfg.read_text(encoding="utf-8") == before
    out = run / "quick"
    rows = [json.loads(x) for x in open(out / "log.jsonl", encoding="utf-8")]
    start = next(x for x in rows if x["type"] == "start")
    assert start["config"]["train"]["max_steps"] == 2000
    assert start["config"]["data"]["num_threads"] >= 1
    assert start["config"]["output"]["out_dir"] == str(out)
    assert (out / "checkpoint.pt").exists()
    assert not (run / "checkpoint.pt").exists()
