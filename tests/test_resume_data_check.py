"""再開のときに、学習データが checkpoint を作ったときと同じか確かめる（data.resume_data_check）。変更禁止ではない。

- 同じデータなら今までどおり再開できる
- 同じファイル数で大きさの違うデータなら、ファイル名を出して止める
- resume_data_check = false なら、確かめずに続ける
- DL も組ごとに同じ
"""
import os
import subprocess
import sys

from m2_data import make_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def env():
    e = dict(os.environ)
    e["PYTHONPATH"] = os.path.join(ROOT, "python") + os.pathsep + e.get("PYTHONPATH", "")
    return e


def run(cfg, *extra):
    return subprocess.run([sys.executable, "-m", "shikibu", "train", "--config", str(cfg), *extra],
                          cwd=ROOT, env=env(), capture_output=True, text=True, timeout=900)


def nnue_cfg(tmp_path, data, steps, check=True):
    cfg = tmp_path / "c.toml"
    cfg.write_text(f"""
[data]
train_glob = "{data}/*.psv"
shuffle_buffer = 0
num_threads = 1
resume_data_check = {"true" if check else "false"}
[model]
network = "raypair0_32x2-8-8"
[train]
batch_size = 256
max_steps = {steps}
total_steps = 20
eval_scale = 600
device = "cpu"
save_every_minutes = 0
[output]
out_dir = "{tmp_path / 'out'}"
""", encoding="utf-8")
    return cfg


def shrink(path):
    with open(path, "r+b") as f:
        f.truncate(os.path.getsize(path) - 40 * 10)


def test_nnue_resume_checks_the_data(tmp_path):
    d = tmp_path / "data"
    make_dataset(d, n_files=2, per_file=1500)
    r = run(nnue_cfg(tmp_path, d, 5))
    assert r.returncode == 0, r.stderr[-800:]
    r = run(nnue_cfg(tmp_path, d, 8), "--resume")
    assert r.returncode == 0, r.stderr[-800:]
    shrink(d / "data_01.psv")
    r = run(nnue_cfg(tmp_path, d, 11), "--resume")
    assert r.returncode != 0
    assert "data_01.psv" in (r.stdout + r.stderr) and "resume_data_check" in (r.stdout + r.stderr)
    r = run(nnue_cfg(tmp_path, d, 11, check=False), "--resume")
    assert r.returncode == 0, r.stderr[-800:]


def test_dl_resume_checks_the_data(tmp_path):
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

    def write(steps):
        cfg.write_text(M._config(tmp_path, f"{d}/*.psv", vdir / "v.psv", f"{vdir}/*.hcpe", out, steps), encoding="utf-8")

    write(2)
    r = run(cfg)
    assert r.returncode == 0, r.stderr[-800:]
    write(4)
    r = run(cfg, "--resume")
    assert r.returncode == 0, r.stderr[-800:]
    M._write(str(d / "t0.psv"), arr[:800])
    write(6)
    r = run(cfg, "--resume")
    assert r.returncode != 0 and "t0.psv" in (r.stdout + r.stderr)
