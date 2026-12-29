"""監視（tools/shk_monitor.py）の状態表示。変更禁止ではない。

log.jsonl を手で書いて、status() と render() の表示を確かめる（学習は回さない）。
- log_every_steps より短い学習でも、保存・検証・終わりの行からステップ数を読む（0 にならない）
- end 行の stopped_by が max_minutes なら「時間の上限」と出し、max_steps とは書かない
- 終わった学習には残り時間を出さない
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

import shk_monitor  # noqa: E402


def write_run(tmp_path, rows, max_steps):
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        f'[data]\ncache_dir = ""\n[train]\nmax_steps = {max_steps}\ntotal_steps = {max_steps}\nbatch_size = 64\n'
        f'[output]\nout_dir = ""\n', encoding="utf-8")
    with open(tmp_path / "log.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return str(cfg)


def test_short_run_without_train_rows(tmp_path):
    rows = [{"type": "start", "step": 0},
            {"type": "val", "step": 40, "val_loss": 0.5, "val_mse": 0.01, "seconds": 1.0},
            {"type": "save", "step": 40, "seconds": 0.1},
            {"type": "end", "step": 40, "stopped_by": "max_steps"}]
    cfg = write_run(tmp_path, rows, 40)
    st = shk_monitor.status(cfg)
    assert st["step"] == 40 and st["frac"] == 1.0
    assert st["phase"] == "完了"
    text, _ = shk_monitor.render(cfg)
    assert "40 / 40" in text


def test_stopped_by_max_minutes(tmp_path):
    rows = [{"type": "start", "step": 0},
            {"type": "train", "step": 100, "epoch": 0, "loss": 1.0, "lr": 1e-3, "positions_per_sec": 1000.0},
            {"type": "save", "step": 120, "seconds": 0.1},
            {"type": "end", "step": 120, "stopped_by": "max_minutes"}]
    cfg = write_run(tmp_path, rows, 500)
    st = shk_monitor.status(cfg)
    assert st["step"] == 120
    assert "max_minutes" in st["phase"] and "max_steps" not in st["phase"], st["phase"]
    assert st["eta"] is None
    text, _ = shk_monitor.render(cfg)
    assert "残り時間：--" in text or "残り時間：-" in text, text
