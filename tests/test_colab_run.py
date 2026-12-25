# Colab の 1 本のノートブック（notebooks/colab_run.ipynb）と、その部品の確認。変更禁止ではない。
#
# ■ ノートブックのコードは、そのまま実行できる形（書き換え用の <…> の目印が無い）
# ■ new_run_config：ひな形から、学習器の検査を通る設定を作る（NNUE・DL とも。out_dir は空 = 設定のフォルダ）
# ■ prepare_run：設定があれば書き換えずに使い、無ければ NETWORK・DATA_GLOB から作る
# ■ 監視ツール：out_dir が空の設定と、お試し（quick）の出力フォルダを、学習器と同じように決める
import ast
import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

from shikibu import colab  # noqa: E402
import shk_monitor  # noqa: E402


def test_notebook_needs_no_edits():
    nb = json.load(open(os.path.join(ROOT, "notebooks", "colab_run.ipynb"), encoding="utf-8"))
    codes = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert codes
    for src in codes:
        ast.parse(src)
        for line in src.splitlines():
            code_part = line.split("#")[0]
            assert not ("<" in code_part and ">" in code_part), line
    assert any("colab.setup()" in s for s in codes)
    assert any("prepare_run" in s for s in codes)


@pytest.mark.parametrize("network,canonical,dl", [("A", "dl_192_SHHHHT_H_HH", True),
                                                  ("halfkp_256x2-32-32_f", "halfkp_256x2-32-32_f", False),
                                                  ("RayPair_v0Network", "RayPair_v0Network", False)])
def test_new_run_config_passes_checks(tmp_path, network, canonical, dl):
    path = str(tmp_path / "runs" / "r1" / "config.toml")
    colab.new_run_config(path, network, str(tmp_path / "data" / "*.psv"), repo=ROOT)
    is_dl, cfg = colab.check_config(path)
    assert is_dl == dl
    assert cfg["model"]["network"] == canonical
    assert cfg["output"]["out_dir"] == os.path.dirname(path)
    assert cfg["data"]["num_threads"] >= 1


def test_prepare_run_keeps_existing(tmp_path):
    runs = tmp_path / "runs"
    path = colab.new_run_config(str(runs / "r2" / "config.toml"), "A", "/x/*.psv", repo=ROOT)
    before = open(path, encoding="utf-8").read()
    assert colab.prepare_run("r2", network="B", data_glob="/y/*.psv", runs_dir=str(runs), repo=ROOT) == path
    assert open(path, encoding="utf-8").read() == before


def test_prepare_run_needs_network_and_data(tmp_path):
    with pytest.raises(ValueError):
        colab.prepare_run("new", runs_dir=str(tmp_path), repo=ROOT)


def test_monitor_quick_and_empty_out_dir(tmp_path, monkeypatch):
    run = tmp_path / "run"
    (run / "quick").mkdir(parents=True)
    cfg = run / "config.toml"
    cfg.write_text('[model]\nnetwork = "dl_192_SHHHHT_H_HH"\n[train]\nmax_steps = 350000\ntotal_steps = 350000\n'
                   'batch_size = 4096\n[data]\ncache_dir = ""\n[output]\nout_dir = ""\n', encoding="utf-8")
    start = {"type": "start", "step": 0, "config": {"train": {"max_steps": 5000, "total_steps": 5000,
                                                              "batch_size": 4096}}}
    (run / "quick" / "log.jsonl").write_text(json.dumps(start) + "\n", encoding="utf-8")
    st = shk_monitor.status(str(cfg), quick=True)
    assert st["target_steps"] == 5000
    assert shk_monitor._out_dir(shk_monitor._cfg(str(cfg)), str(cfg)) == str(run)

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
    shk_monitor.start(str(cfg), repo=ROOT, quick=True)
    assert "--quick" in seen["cmd"] and "--resume" not in seen["cmd"]
