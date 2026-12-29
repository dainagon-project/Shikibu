# save_every_minutes = 0 は「時間では保存しない」（以前は毎ステップ保存になっていた）。変更禁止ではない。
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from test_train_loop import Fake  # noqa: E402


def test_zero_minutes_saves_only_at_the_end():
    f = Fake(6, save_every_minutes=0.0)
    f.run()
    assert f.saves == [(6, "final")]


def test_zero_minutes_with_steps():
    f = Fake(6, save_every_minutes=0.0, save_every_steps=4)
    f.run()
    assert f.saves == [(4, "periodic"), (6, "final")]
