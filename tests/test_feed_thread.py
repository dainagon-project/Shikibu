"""読み込みを別スレッドで行う（train.feed_thread）。変更禁止ではない。

- feed_thread = true と false で、学習の結果（checkpoint の重み・読み込み位置）がビット単位で同じ
- feed_thread = true で途中から再開しても、通しで回したのと同じ
- 知らない値は断る
"""
import os
import subprocess
import sys

import pytest
import torch

from m2_data import make_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def env():
    e = dict(os.environ)
    e["PYTHONPATH"] = os.path.join(ROOT, "python") + os.pathsep + e.get("PYTHONPATH", "")
    return e


def config(tmp_path, name, data, steps, feed):
    out = tmp_path / name
    cfg = tmp_path / f"{name}.toml"
    feed_s = "true" if feed is True else "false" if feed is False else f'"{feed}"'
    cfg.write_text(f"""
[data]
train_glob = "{data}/*.psv"
shuffle_buffer = 0
num_threads = 2
[model]
network = "raypair0_32x2-8-8"
[train]
batch_size = 256
max_steps = {steps}
total_steps = 40
eval_scale = 600
seed = 3
device = "cpu"
log_every_steps = 5
save_every_minutes = 0
feed_thread = {feed_s}
[output]
out_dir = "{out}"
""", encoding="utf-8")
    return cfg, out


def run(cfg, *extra):
    r = subprocess.run([sys.executable, "-m", "shikibu", "train", "--config", str(cfg), *extra],
                       env=env(), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr


def load(out):
    return torch.load(os.path.join(out, "checkpoint.pt"), weights_only=False)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("feed")
    make_dataset(d, n_files=2, per_file=3000)
    return d


def same(a, b):
    assert a["step"] == b["step"] and a["epoch"] == b["epoch"]
    assert a["loader_state"] == b["loader_state"]
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k


def test_feed_thread_gives_the_same_result(data, tmp_path):
    c1, o1 = config(tmp_path, "sync", data, 40, False)
    c2, o2 = config(tmp_path, "feed", data, 40, True)
    run(c1)
    run(c2)
    same(load(o1), load(o2))


def test_feed_thread_resume_matches_straight_run(data, tmp_path):
    c1, o1 = config(tmp_path, "straight", data, 40, True)
    run(c1)
    c2, o2 = config(tmp_path, "split", data, 17, True)
    run(c2)
    c2.write_text(c2.read_text(encoding="utf-8").replace("max_steps = 17", "max_steps = 40"), encoding="utf-8")
    run(c2, "--resume")
    same(load(o1), load(o2))


def test_unknown_feed_thread_is_refused(data, tmp_path):
    c, _ = config(tmp_path, "bad", data, 5, "maybe")
    r = subprocess.run([sys.executable, "-m", "shikibu", "train", "--config", str(c)],
                       env=env(), capture_output=True, text=True, timeout=600)
    assert r.returncode != 0 and "feed_thread" in (r.stdout + r.stderr)
