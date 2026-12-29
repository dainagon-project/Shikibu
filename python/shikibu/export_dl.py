"""DL（M11）の checkpoint.pt を ONNX に書き出す（M11.2）。

入力は 55 チャンネルの特徴（`dl_features.expand` の出力、(バッチ, 55, 9, 9) の float32。Dainagon の特徴量と
ビット単位で同じ）。出力は 3 つ：
  policy (バッチ, 2187)  方策の logit（softmax 前。番号は dl_features の指し手の番号）
  value  (バッチ, 1)     価値（手番側の勝率の見込み、0〜1）
  result (バッチ, 1)     勝敗の頭（手番側が勝つ確率、0〜1）
バッチの大きさは可変。入出力の名前は引数で変えられる（使う側のエンジンに合わせる）。

書いた後、onnxruntime があれば、同じ入力で PyTorch と出力を比べる（最大の差を返す）。
"""
import argparse
import os
import sys

import torch

from shikibu import dl_features, dl_networks

OUTPUTS = ("policy", "value", "result")


def load_dl(checkpoint):
    """checkpoint.pt から DL のネットワークを作り、重みを読む（評価の形）。"""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    name = ck.get("network", "")
    if not str(name).startswith("dl_"):
        raise ValueError(f"DL の checkpoint ではない（network = {name!r}）。NNUE は python -m shikibu export で書き出す")
    model = dl_networks.build_dl(name)
    model.load_state_dict(ck["model"])
    model.eval()
    for m in model.modules():
        if isinstance(m, dl_networks.Shift9):
            m.as_conv = True  # 切り出しの組み合わせより、固定の conv のほうが ONNX で素直に動く（結果は同じ）
    return model, name, ck.get("step")


def export_onnx(checkpoint, out, input_name="input", output_names=OUTPUTS, opset=17, check=True):
    try:
        import onnx  # noqa: F401  （torch.onnx.export が使う）
    except ImportError:
        raise RuntimeError("ONNX の書き出しには onnx が必要（pip install onnx onnxruntime）") from None
    model, name, step = load_dl(checkpoint)
    x = torch.zeros((1, dl_features.NUM_CHANNELS, 9, 9), dtype=torch.float32)
    axes = {input_name: {0: "batch"}, **{n: {0: "batch"} for n in output_names}}
    tmp = out + ".tmp"
    with torch.no_grad():
        torch.onnx.export(model, (x,), tmp, input_names=[input_name], output_names=list(output_names),
                          dynamic_axes=axes, opset_version=opset, dynamo=False)
    os.replace(tmp, out)
    info = {"path": out, "network": name, "step": step, "input": input_name, "outputs": list(output_names),
            "opset": opset, "max_abs_diff": None}
    if check:
        info["max_abs_diff"] = compare(model, out, input_name)
    return info


def compare(model, path, input_name, batch=8, seed=0):
    """onnxruntime があれば、ランダムな 0・1 の特徴で PyTorch と出力を比べ、最大の差を返す。無ければ None。"""
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    g = torch.Generator().manual_seed(seed)
    x = (torch.rand((batch, dl_features.NUM_CHANNELS, 9, 9), generator=g) < 0.1).float()
    with torch.no_grad():
        ref = [t.numpy() for t in model(x)]
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    got = sess.run(None, {input_name: x.numpy()})
    return max(float(abs(a - b).max()) for a, b in zip(ref, got))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m shikibu export",
                                description="DL の checkpoint.pt を ONNX に書き出す（入力 55×9×9、出力 policy・value・result）")
    p.add_argument("--checkpoint", required=True, help="DL の学習の checkpoint.pt")
    p.add_argument("--out", required=True, help="書き出す .onnx")
    p.add_argument("--input-name", default="input", help="入力の名前（既定 input）")
    p.add_argument("--output-names", default=",".join(OUTPUTS),
                   help="出力の名前を policy,value,result の順にカンマで（既定 policy,value,result）")
    p.add_argument("--opset", type=int, default=17)
    p.add_argument("--no-check", action="store_true", help="onnxruntime での照合をしない")
    a = p.parse_args(argv)
    names = tuple(n.strip() for n in a.output_names.split(","))
    if len(names) != 3 or not all(names):
        print("エラー: --output-names は 3 つの名前（policy,value,result の順）", file=sys.stderr)
        return 2
    try:
        r = export_onnx(a.checkpoint, a.out, a.input_name, names, a.opset, check=not a.no_check)
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1
    print(f"書き出しました: {r['path']}（{r['network']}、{r['step']} ステップ、opset {r['opset']}）")
    print(f"  入力 {r['input']} (batch, 55, 9, 9) / 出力 {', '.join(r['outputs'])}")
    if r["max_abs_diff"] is None:
        print("  onnxruntime が無いので、PyTorch との照合はしていません")
    else:
        print(f"  PyTorch との最大の差: {r['max_abs_diff']:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
