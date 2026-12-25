# 入口を 1 つにした（python -m shikibu <コマンド>）ことの確認。変更禁止ではない。
#
# ■ python -m shikibu --help でコマンドの一覧が出て、知らないコマンドは終了コード 2 で止まる
# ■ python -m shikibu data … は、従来の tools/shk_tools.py … と同じ結果になる
# ■ python -m shikibu train は、設定の model.network で NNUE と DL を振り分ける（大文字の DL_… でも DL）
# ■ tools/shk_monitor.py の start は、同じ入口（-m shikibu train）で学習を起動する
import os
import subprocess
import sys

import pytest

from m2_data import make_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def env():
    e = dict(os.environ)
    e["PYTHONPATH"] = os.path.join(ROOT, "python") + os.pathsep + e.get("PYTHONPATH", "")
    return e


def run(*args, timeout=120):
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env(), capture_output=True, text=True,
                          timeout=timeout)


def test_help_lists_commands():
    r = run("-m", "shikibu", "--help")
    assert r.returncode == 0, r.stderr
    for name in ("train", "export", "quantsim", "data"):
        assert name in r.stdout


def test_unknown_command():
    r = run("-m", "shikibu", "no-such-command")
    assert r.returncode == 2
    assert "知らないコマンド" in r.stderr


def test_data_stats_matches_shk_tools(tmp_path):
    paths, _ = make_dataset(str(tmp_path / "d"), n_files=1, per_file=500)
    new = run("-m", "shikibu", "data", "stats", paths[0])
    old = run(os.path.join("tools", "shk_tools.py"), "stats", paths[0])
    assert new.returncode == 0 and old.returncode == 0, (new.stderr, old.stderr)
    assert new.stdout == old.stdout


def _write(path, network):
    path.write_text(f'[model]\nnetwork = "{network}"\n\n[output]\nout_dir = ""\n', encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("network,dl", [("dl_192_SHHHHT_H_HH", True), ("DL_192_SHHHHT_H_HH", True),
                                        ("RayPair_v0Network", False)])
def test_train_dispatch(tmp_path, network, dl):
    # 学習データの指定が無いので、どちらの学習器も検査で止まる。止まった学習器の言い方で振り分けを確かめる
    r = run("-m", "shikibu", "train", "--config", _write(tmp_path / "c.toml", network))
    assert r.returncode == 1 and "Traceback" not in r.stderr, r.stderr[-500:]
    assert ("data.sources" in r.stderr) == dl, r.stderr[-500:]


def test_monitor_starts_single_entry(tmp_path, monkeypatch):
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import shk_monitor

    cfg = tmp_path / "c.toml"
    cfg.write_text(f'[model]\nnetwork = "DL_192_SHHHHT_H_HH"\n\n[output]\nout_dir = "{tmp_path / "out"}"\n',
                   encoding="utf-8")
    seen = {}

    class FakeProc:
        pid = 1

        def __init__(self, cmd, **kw):
            seen["cmd"] = cmd

        def poll(self):
            return 0

    monkeypatch.setattr(shk_monitor.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(shk_monitor, "STDOUT", str(tmp_path / "stdout.txt"))
    monkeypatch.setattr(shk_monitor, "_proc", None)
    shk_monitor.start(str(cfg), repo=ROOT)
    assert seen["cmd"][1:6] == ["-u", "-m", "shikibu", "train", "--config"]
