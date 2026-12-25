# checkpoint の読み書きの共通部品（train_common.open_checkpoint・save_checkpoint）の確認。変更禁止ではない。
#
# ■ checkpoint があるのに --resume が無ければ止める。--resume で checkpoint が無ければ最初から
# ■ 壊れた checkpoint・項目の欠けた checkpoint は、トレースバックではなく「エラー:」の 1 行で止まる（学習器の終了コード 1）
# ■ 保存は改名で置き換える（一時ファイルが残らない）
import json
import os
import subprocess
import sys

import pytest
import torch

from m2_data import make_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from shikibu import train_common  # noqa: E402


def test_open_rules(tmp_path, capsys):
    p = str(tmp_path / "checkpoint.pt")
    assert train_common.open_checkpoint(p, resume=True) is None
    assert "最初から" in capsys.readouterr().err
    assert train_common.open_checkpoint(p, resume=False) is None
    sec = train_common.save_checkpoint(p, {"a": 1, "step": 3})
    assert sec >= 0 and not os.path.exists(p + ".tmp")
    with pytest.raises(FileExistsError):
        train_common.open_checkpoint(p, resume=False)
    assert train_common.open_checkpoint(p, resume=True, required=("step",))["step"] == 3
    with pytest.raises(RuntimeError, match="必要な項目"):
        train_common.open_checkpoint(p, resume=True, required=("model",))
    with open(p, "wb") as f:
        f.write(b"not a checkpoint")
    with pytest.raises(RuntimeError, match="読めない"):
        train_common.open_checkpoint(p, resume=True)


@pytest.mark.parametrize("content", [b"broken", None])
def test_trainer_stops_cleanly_on_bad_checkpoint(tmp_path, content):
    make_dataset(str(tmp_path / "d"), n_files=1, per_file=1000)
    out = tmp_path / "out"
    out.mkdir()
    if content is None:
        torch.save({"model": {}}, out / "checkpoint.pt")
    else:
        (out / "checkpoint.pt").write_bytes(content)
    cfg = tmp_path / "c.toml"
    cfg.write_text(
        "[data]\n"
        f"train_glob = {json.dumps(str(tmp_path / 'd' / '*.psv'))}\n"
        "[model]\nnetwork = \"RayPair_v0Network\"\n"
        "[train]\nbatch_size = 64\ntotal_steps = 2\nmax_steps = 2\neval_scale = 600.0\ndevice = \"cpu\"\n"
        f"[output]\nout_dir = {json.dumps(str(out))}\n", encoding="utf-8")
    e = dict(os.environ, PYTHONPATH=os.path.join(ROOT, "python"))
    r = subprocess.run([sys.executable, "-m", "shikibu", "train", "--config", str(cfg), "--resume"],
                       cwd=ROOT, env=e, capture_output=True, text=True, timeout=300)
    assert r.returncode == 1, r.stderr[-500:]
    assert "Traceback" not in r.stderr and "エラー:" in r.stderr
