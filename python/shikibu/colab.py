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
