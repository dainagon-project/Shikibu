# pip install -e . で入れられること（pyproject.toml）の確認。変更禁止ではない。
#
# ■ pyproject.toml の package-dir が python/ を指し、shikibu のパッケージが入る
# ■ shikibu コマンドの入口（shikibu.cli:main）が実在する
# ■ 依存に、変更禁止の範囲（tests/ など）にしか要らないものを入れていない（cshogi などは dev だけ）
import importlib
import os
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _pyproject():
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        return tomllib.load(f)


def test_package_dir_points_to_python():
    st = _pyproject()["tool"]["setuptools"]
    assert st["package-dir"] == {"": "python"}
    assert st["packages"] == ["shikibu"]
    assert os.path.isfile(os.path.join(ROOT, "python", "shikibu", "__init__.py"))


def test_console_script_exists():
    target = _pyproject()["project"]["scripts"]["shikibu"]
    mod, _, attr = target.partition(":")
    assert callable(getattr(importlib.import_module(mod), attr))


def test_runtime_dependencies_are_minimal():
    p = _pyproject()["project"]
    assert set(p["dependencies"]) == {"numpy", "torch"}
    assert {"pytest", "cshogi", "maturin"} <= set(p["optional-dependencies"]["dev"])
