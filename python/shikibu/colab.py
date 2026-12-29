"""Colab（または手元の Linux）で、Shikibu を使える状態にする準備（ノートブックの準備のセルの中身）。

ノートブックの最初のセルは、リポジトリを取得してから、これを呼ぶだけにする：

    from shikibu import colab
    colab.setup()                 # Rust の拡張（wheel）と、Python 側（pip install -e）を入れる

- wheel は「Rust のソースの指紋」と「Python の版（cp313 など）」で選ぶ。ソースが変わったか、Python の版が違えば、
  作り直して保存する（古い wheel を黙って使わない）。保存先は WHEEL_DIR（Drive）なので、次のランタイムからは入れるだけ。
- Python 側は pip install -e（依存は入れ直さない。Colab の torch をそのまま使う）。
"""
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import sysconfig

DEFAULT_WHEEL_DIR = "/content/drive/MyDrive/shikibu/wheels"
CRATE = os.path.join("crates", "shk_feat")


def repo_root():
    """このファイルのあるリポジトリの場所（python/shikibu/colab.py の 2 つ上）。"""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def source_hash(repo):
    """Rust の拡張のソースの指紋（Cargo.toml・Cargo.lock・src/*.rs の中身）。先頭 12 文字。"""
    crate = os.path.join(repo, CRATE)
    files = [os.path.join(crate, "Cargo.toml"), os.path.join(crate, "Cargo.lock")]
    files += sorted(glob.glob(os.path.join(crate, "src", "*.rs")))
    h = hashlib.sha256()
    for p in files:
        if os.path.exists(p):
            h.update(os.path.relpath(p, crate).encode())
            with open(p, "rb") as f:
                h.update(f.read())
    return h.hexdigest()[:12]


def python_tag():
    """この Python の wheel の版の印（例：cp313）。"""
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def find_wheel(wheel_dir, digest, tag=None):
    """wheel_dir/<指紋>/ の中で、この Python の版に合う wheel を返す（無ければ None）。"""
    tag = tag or python_tag()
    hits = sorted(glob.glob(os.path.join(wheel_dir, digest, f"shk_feat-*-{tag}-*.whl")), key=os.path.getmtime)
    return hits[-1] if hits else None


def _run(cmd, **kw):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, **kw)


def _cargo_env():
    cargo_bin = os.path.expanduser("~/.cargo/bin")
    env = dict(os.environ, PATH=cargo_bin + os.pathsep + os.environ.get("PATH", ""))
    if shutil.which("cargo", path=env["PATH"]) is None:
        print("Rust が無いので入れます（ランタイムごとに 1 回、数分）", flush=True)
        subprocess.run("curl -sSf https://sh.rustup.rs | sh -s -- -y", shell=True, check=True)
    return env


def build_wheel(repo, out_dir):
    """maturin で wheel を作り、out_dir に置いて、そのパスを返す。"""
    env = _cargo_env()
    _run([sys.executable, "-m", "pip", "install", "-q", "maturin"])
    os.makedirs(out_dir, exist_ok=True)
    before = set(glob.glob(os.path.join(out_dir, "*.whl")))
    _run([sys.executable, "-m", "maturin", "build", "--release", "-m", os.path.join(CRATE, "Cargo.toml"),
          "-i", sys.executable, "-o", out_dir], cwd=repo, env=env)
    new = sorted(set(glob.glob(os.path.join(out_dir, "*.whl"))) - before, key=os.path.getmtime)
    if not new:
        raise RuntimeError(f"wheel が作られなかった（{out_dir}）")
    return new[-1]


def setup(wheel_dir=DEFAULT_WHEEL_DIR, repo=None, editable=True):
    """Rust の拡張と Python 側を入れる。返り値：{"wheel", "built", "digest", "repo"}。

    wheel_dir：wheel の保存先（Drive に置けば、次のランタイムからはビルド不要）。
    editable：True なら Python 側を pip install -e で入れる（PYTHONPATH が要らなくなる）。
    """
    repo = repo or repo_root()
    digest = source_hash(repo)
    wheel = find_wheel(wheel_dir, digest)
    built = wheel is None
    if built:
        print(f"この版の wheel が無いので作ります（指紋 {digest}、{python_tag()}）", flush=True)
        wheel = build_wheel(repo, os.path.join(wheel_dir, digest))
    _run([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall", "--no-deps", wheel])
    if editable:
        _run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", repo])
    # 入れた拡張を、別のプロセスで確かめる（このプロセスは古いものを読み込んでいることがある）
    check = subprocess.run([sys.executable, "-c", "import shikibu_feat; print(shikibu_feat.__file__)"],
                           capture_output=True, text=True)
    if check.returncode != 0:
        raise RuntimeError("shikibu_feat を読み込めない: " + check.stderr[-500:])
    print(("wheel を作って保存しました: " if built else "保存済みの wheel を入れました: ") + wheel, flush=True)
    return {"wheel": wheel, "built": built, "digest": digest, "repo": repo}


def describe_runtime():
    """GPU・論理コア数・Python の版を 1 行で返す（ノートブックの表示用）。"""
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "なし"
        tv = torch.__version__
    except ImportError:
        gpu, tv = "不明（torch が無い）", "なし"
    return (f"GPU: {gpu} / 論理コア数: {os.cpu_count()} / Python {sys.version.split()[0]}"
            f"（{sysconfig.get_platform()}） / torch {tv}")


# ---------- 学習の場所（Drive の runs/<名前>/config.toml）----------

DEFAULT_RUNS_DIR = "/content/drive/MyDrive/shikibu/runs"
NNUE_TEMPLATE = os.path.join("configs", "colab_v0.toml")
DL_TEMPLATE = os.path.join("configs", "colab_dl.toml")


def _set_key(text, key, value):
    """ひな形の `key = …` の行（ちょうど 1 つ）を value に置き換える。"""
    import json
    import re
    if isinstance(value, bool):
        lit = "true" if value else "false"
    elif isinstance(value, str):
        lit = json.dumps(value, ensure_ascii=False)
    else:
        lit = repr(value)
    new, n = re.subn(rf"^{re.escape(key)} = .*$", lambda m: f"{key} = {lit}", text, flags=re.M)
    if n != 1:
        raise ValueError(f"ひな形に {key} の行が 1 つだけ無い（{n} 個）")
    return new


def _network_name(network):
    from shikibu import dl_networks
    return dl_networks.PRESETS.get(network, network)


def check_config(path):
    """設定ファイルを学習器と同じ手順で読み、確かめる（何も書かない）。返り値：(DL か, 解決した設定)。"""
    from shikibu import train, train_common, train_dl
    is_dl = train_common.is_dl_config(path)
    mod = train_dl if is_dl else train
    cfg = mod.load_config(path)
    if is_dl:
        train_common.check_placeholders(cfg, train_dl.DL_PLACEHOLDER_KEYS)
    else:
        train_common.check_placeholders(cfg)
    train_common.resolve_auto(cfg, path)
    mod.validate(cfg)
    return is_dl, cfg


def new_run_config(path, network, data_glob, val_path="", repo=None):
    """ひな形から、学習の設定ファイルを path に作る。out_dir は空（= 設定ファイルのフォルダ）にする。"""
    repo = repo or repo_root()
    name = _network_name(network)
    is_dl = name.strip().lower().startswith("dl_")
    with open(os.path.join(repo, DL_TEMPLATE if is_dl else NNUE_TEMPLATE), encoding="utf-8") as f:
        text = f.read()
    text = _set_key(text, "train_glob", data_glob)
    text = _set_key(text, "val_path", val_path)
    text = _set_key(text, "out_dir", "")
    text = _set_key(text, "network", name)
    if not is_dl:
        text = _set_key(text, "ft_width", 0)  # 0 = 構造の名前の W（従来の名前なら 128）
    head = ("# shikibu.colab.new_run_config で作った設定。値はこのファイルを直接書き換えてよい（ノートブックは触らない）。\n"
            "# out_dir が空なので、出力（checkpoint.pt・log.jsonl）はこのファイルと同じフォルダに書く。\n")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(head + text)
    return path


def prepare_run(run, network="", data_glob="", val_path="", runs_dir=DEFAULT_RUNS_DIR, repo=None):
    """runs_dir/<run>/config.toml を返す。無ければ network と data_glob からひな形で作る。
    どちらの場合も、学習器と同じ検査を通してから返す（ひな形の目印や不正な値は、ここで止まる）。"""
    path = os.path.join(runs_dir, run, "config.toml")
    if os.path.exists(path):
        print("既存の設定を使います（ノートブックの NETWORK・DATA_GLOB は使いません）:", path)
    else:
        if not network or not data_glob:
            raise ValueError(f"{path} が無いので、新しく作るには NETWORK と DATA_GLOB を入れてください")
        new_run_config(path, network, data_glob, val_path, repo)
        print("新しい設定を作りました:", path)
    is_dl, cfg = check_config(path)
    out = cfg["output"]["out_dir"]
    files = (sorted(glob.glob(cfg["data"]["train_glob"])) if cfg["data"]["train_glob"]
             else list(cfg["data"].get("train_paths") or []))
    print(f"  構造: {cfg['model']['network']}（{'DL' if is_dl else 'NNUE'}）")
    print(f"  学習データ: {len(files)} ファイル" + (f"（組 {len(cfg['data'].get('sources') or [])} 個）"
                                                    if cfg["data"].get("sources") else ""))
    print(f"  出力先: {out} / checkpoint: {'あり（続きから）' if os.path.exists(os.path.join(out, 'checkpoint.pt')) else 'なし（最初から）'}")
    return path


def _export_dl(out):
    """DL の checkpoint を out/export/model.onnx に書き出す。onnx が無ければ入れる（Colab のランタイムに）。"""
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=True)
    from shikibu import export_dl
    os.makedirs(os.path.join(out, "export"), exist_ok=True)
    path = os.path.join(out, "export", "model.onnx")
    r = export_dl.export_onnx(os.path.join(out, "checkpoint.pt"), path)
    diff = "照合なし" if r["max_abs_diff"] is None else f"PyTorch との最大の差 {r['max_abs_diff']:.2e}"
    print(f"書き出しました: {path}（{r['network']}、{r['step']} ステップ、{diff}）")
    print("  入力 input (batch, 55, 9, 9) / 出力 policy (batch, 2187)・value (batch, 1)・result (batch, 1)")
    return r


def export_run(config_path, quick=False):
    """学習の結果を書き出す（NNUE：構造に合わせて nn.bin か .shk。DL はまだ書き出せない）。"""
    from shikibu import lab
    is_dl, cfg = check_config(config_path)
    out = cfg["output"]["out_dir"]
    if quick:
        out = os.path.join(out, "quick")
    if is_dl:
        return _export_dl(out)
    r = lab.export_run(out)
    if r["format"] is None:
        print("この構造はまだ書き出せません:", r["reason"])
    else:
        print(f"書き出しました（{r['format']}）: {r['path']}")
        for k in ("fv_scale", "yo_edition"):
            if r.get(k) is not None:
                print(f"  {k}: {r[k]}")
    return r
