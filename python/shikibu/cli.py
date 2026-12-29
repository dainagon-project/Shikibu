"""Shikibu の入口（python -m shikibu <コマンド> …。pip install -e . で入れたなら shikibu <コマンド> …）。

  python -m shikibu train    --config X.toml [--resume] [--force-unlock]   学習（NNUE と DL を設定で振り分ける）
  python -m shikibu export   --checkpoint C --out F [--fv-scale N]         重みの書き出し（.shk・nn.bin。DL は ONNX）
  python -m shikibu quantsim --shk F --psv P... [--n N]                    量子化の確認
  python -m shikibu data     stats|estimate-scale|shuffle …                データの統計・尺度の推定・事前シャッフル

コマンドの後ろの引数は、そのまま各モジュールの main に渡す（従来の python -m shikibu.train などと同じ引数）。
従来の入口（python -m shikibu.train・shikibu.train_dl・shikibu.export・shikibu.quantsim、tools/shk_tools.py）も、
そのまま使える。
"""
import sys

# コマンド名 → (説明, main を返す関数)。main は読み込むときに初めて import する（torch などを無駄に読まないため）
COMMANDS = {
    "train": ("学習（model.network が dl_… なら DL、それ以外は NNUE）",
              lambda: __import__("shikibu.train", fromlist=["main"]).main),
    "export": ("checkpoint.pt を .shk（raypair）か nn.bin（halfk…）に、DL（dl_…）なら ONNX に書き出す",
               lambda: export_main),
    "quantsim": ("量子化した .shk と float の差を測る",
                 lambda: __import__("shikibu.quantsim", fromlist=["main"]).main),
    "data": ("PSV の統計（stats）・eval_scale の推定（estimate-scale）・事前シャッフル（shuffle）",
             lambda: __import__("shikibu.data_tools", fromlist=["main"]).main),
}


def _checkpoint_arg(argv):
    for i, a in enumerate(argv):
        if a == "--checkpoint" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--checkpoint="):
            return a.split("=", 1)[1]
    return None


def _is_dl_checkpoint(path):
    import torch
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, ValueError):
        return False  # 読めないときは NNUE の書き出しに任せる（そこで理由を出す）
    return str(ck.get("network", "")).startswith("dl_")


def export_main(argv):
    """export：checkpoint の network が dl_… なら DL の ONNX（export_dl）、それ以外は NNUE（export）。"""
    ck = _checkpoint_arg(argv)
    if ck is not None and _is_dl_checkpoint(ck):
        from shikibu import export_dl
        return export_dl.main(argv)
    from shikibu import export
    return export.main(argv)


def usage():
    lines = ["使い方: python -m shikibu <コマンド> [引数…]（pip install -e . で入れたなら shikibu <コマンド> でもよい）",
             "", "コマンド:"]
    width = max(len(n) for n in COMMANDS)
    for name, (desc, _) in COMMANDS.items():
        lines.append(f"  {name:<{width}}  {desc}")
    lines += ["", "各コマンドの引数は python -m shikibu <コマンド> --help で表示する。"]
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage())
        return 0
    name, rest = argv[0], argv[1:]
    if name not in COMMANDS:
        print(f"エラー: 知らないコマンド: {name}", file=sys.stderr)
        print(usage(), file=sys.stderr)
        return 2
    entry = COMMANDS[name][1]()
    if name == "data":
        return entry(rest, prog="python -m shikibu data")
    return entry(rest)
