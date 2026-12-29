"""DL の ONNX の書き出し（export_dl、python -m shikibu export）。変更禁止ではない。

- Shift9 を固定の conv で計算しても、shift9 とビット単位で同じ
- 書き出した ONNX を onnxruntime で動かすと、PyTorch と同じ出力（バッチの大きさは可変）
- python -m shikibu export は、DL の checkpoint なら ONNX を書く
- NNUE の checkpoint を DL の書き出しに渡すと断る
"""
import os
import subprocess
import sys

import pytest
import torch

from shikibu import dl_features, dl_networks, export_dl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_shift_as_conv_is_bit_identical():
    torch.manual_seed(0)
    for c in (9, 32, 50):
        m = dl_networks.Shift9(c)
        x = torch.randn(3, c, 9, 9)
        a = m(x)
        m.as_conv = True
        assert torch.equal(a, m(x))


def fake_checkpoint(tmp_path, name):
    torch.manual_seed(1)
    model = dl_networks.build_dl(name)
    for mod in model.modules():  # BN の統計を 0・1 以外にして、評価の形の違いも見る
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.1, 0.1)
            mod.running_var.uniform_(0.5, 1.5)
    path = tmp_path / "checkpoint.pt"
    torch.save({"network": name, "model": model.state_dict(), "step": 7}, path)
    return path


@pytest.mark.parametrize("name", ["dl_32_HT_H_H", "dl_32_SH_S_S"])
def test_onnx_matches_pytorch(tmp_path, name):
    pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    ck = fake_checkpoint(tmp_path, name)
    out = str(tmp_path / "m.onnx")
    r = export_dl.export_onnx(str(ck), out)
    assert r["max_abs_diff"] is not None and r["max_abs_diff"] < 1e-4
    model, _, _ = export_dl.load_dl(str(ck))
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    for batch in (1, 5):
        x = (torch.rand(batch, dl_features.NUM_CHANNELS, 9, 9) < 0.2).float()
        got = sess.run(None, {"input": x.numpy()})
        with torch.no_grad():
            ref = model(x)
        assert [g.shape for g in got] == [(batch, 2187), (batch, 1), (batch, 1)]
        for g, t in zip(got, ref):
            assert abs(g - t.numpy()).max() < 1e-4


def test_cli_export_writes_onnx_for_dl(tmp_path):
    pytest.importorskip("onnx")
    ck = fake_checkpoint(tmp_path, "dl_32_HT_H_H")
    out = tmp_path / "cli.onnx"
    e = dict(os.environ)
    e["PYTHONPATH"] = os.path.join(ROOT, "python") + os.pathsep + e.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-m", "shikibu", "export", "--checkpoint", str(ck), "--out", str(out),
                        "--input-name", "x", "--output-names", "p,v,r"],
                       cwd=ROOT, env=e, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-800:]
    import onnx
    m = onnx.load(str(out))
    assert [i.name for i in m.graph.input] == ["x"]
    assert [o.name for o in m.graph.output] == ["p", "v", "r"]


def test_nnue_checkpoint_is_refused(tmp_path):
    p = tmp_path / "n.pt"
    torch.save({"network": "raypair0_32x2-8-8", "model": {}}, p)
    with pytest.raises(ValueError, match="DL の checkpoint ではない"):
        export_dl.load_dl(str(p))
