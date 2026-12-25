# Colab の準備（shikibu.colab.setup）の確認。変更禁止ではない。
#
# ■ Rust のソースの指紋は、ソースが同じなら同じで、1 文字変われば変わる
# ■ wheel は「指紋のフォルダ」と「Python の版」が合うものだけを選ぶ
# ■ 合う wheel があればビルドせずに入れ、無ければビルドしてから入れる
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from shikibu import colab  # noqa: E402


def _fake_repo(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(os.path.join(ROOT, colab.CRATE), repo / colab.CRATE,
                    ignore=shutil.ignore_patterns("target"))
    return str(repo)


def test_source_hash_tracks_rust_sources(tmp_path):
    repo = _fake_repo(tmp_path)
    a = colab.source_hash(repo)
    assert a == colab.source_hash(repo) == colab.source_hash(ROOT)
    p = os.path.join(repo, colab.CRATE, "src", "lib.rs")
    with open(p, "a", encoding="utf-8") as f:
        f.write("\n")
    assert colab.source_hash(repo) != a


def test_find_wheel_matches_digest_and_python(tmp_path):
    d = tmp_path / "wheels"
    (d / "abc").mkdir(parents=True)
    (d / "old").mkdir()
    (d / "abc" / "shk_feat-0.1.0-cp312-cp312-linux_x86_64.whl").write_bytes(b"")
    (d / "old" / "shk_feat-0.1.0-cp313-cp313-linux_x86_64.whl").write_bytes(b"")
    assert colab.find_wheel(str(d), "abc", "cp313") is None
    good = d / "abc" / "shk_feat-0.1.0-cp313-cp313-linux_x86_64.whl"
    good.write_bytes(b"")
    assert colab.find_wheel(str(d), "abc", "cp313") == str(good)


def _stub(monkeypatch, calls, build_result=None):
    monkeypatch.setattr(colab, "_run", lambda cmd, **kw: calls.append(cmd))

    class R:
        returncode = 0
        stdout = "ok"
        stderr = ""

    monkeypatch.setattr(colab.subprocess, "run", lambda *a, **k: R())
    if build_result is not None:
        monkeypatch.setattr(colab, "build_wheel", lambda repo, out: (calls.append(["build", out]), build_result)[1])


def test_setup_uses_saved_wheel(tmp_path, monkeypatch):
    repo = _fake_repo(tmp_path)
    digest = colab.source_hash(repo)
    w = tmp_path / "wheels" / digest / f"shk_feat-0.1.0-{colab.python_tag()}-{colab.python_tag()}-linux_x86_64.whl"
    w.parent.mkdir(parents=True)
    w.write_bytes(b"")
    calls = []
    _stub(monkeypatch, calls, build_result="never")
    r = colab.setup(wheel_dir=str(tmp_path / "wheels"), repo=repo)
    assert r["built"] is False and r["wheel"] == str(w)
    assert not any(c[0] == "build" for c in calls)
    assert any(str(w) in c for c in calls)
    assert any("-e" in c and repo in c for c in calls)


def test_setup_builds_when_missing(tmp_path, monkeypatch):
    repo = _fake_repo(tmp_path)
    calls = []
    _stub(monkeypatch, calls, build_result=str(tmp_path / "built.whl"))
    r = colab.setup(wheel_dir=str(tmp_path / "wheels"), repo=repo)
    assert r["built"] is True
    assert ["build", os.path.join(str(tmp_path / "wheels"), colab.source_hash(repo))] in calls
