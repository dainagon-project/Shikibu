# 周回しながら読む共通の部品（train_common.EpochReader）の確認。変更禁止ではない。
#
# ■ 周回 e の順番は epoch_perm(ファイル数, perm_seed(e), e)。1 周終わると次の周回の順番で作り直す
# ■ 閉じたローダーで飛ばした数を足していく。作り直すたびに on_open を呼ぶ
# ■ position() は最後に返したバッチの直後の位置（周回・順番・ローダーの位置）
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from shikibu.train_common import EpochReader, epoch_perm  # noqa: E402


class FakeLoader:
    def __init__(self, paths, n_batches, skip):
        self.items = [(tuple(paths), k) for k in range(n_batches)]
        self.i = 0
        self.skip = skip

    def __iter__(self):
        return self

    def __next__(self):
        if self.i >= len(self.items):
            raise StopIteration
        self.i += 1
        return self.items[self.i - 1]

    def state(self):
        return {"i": self.i}

    def skipped(self):
        return self.skip


def test_rotates_epochs_with_the_same_perm_rule():
    paths = [f"f{k}" for k in range(5)]
    made, opened = [], []

    def make(ordered, epoch, state):
        made.append((ordered, epoch, state))
        return FakeLoader(ordered, 2, skip=3)

    r = EpochReader(paths, make, lambda e: 7, on_open=lambda: opened.append(1))
    assert made[0][0] == [paths[j] for j in epoch_perm(5, 7, 0)]
    got = [r.next() for _ in range(5)]
    assert all(g is not None for g in got)
    assert [m[1] for m in made] == [0, 1, 2]
    assert made[1][0] == [paths[j] for j in epoch_perm(5, 7, 1)]
    assert len(opened) == 3
    assert r.skipped() == 9  # 閉じた 2 つ（3 ずつ）と今の 1 つ
    pos = r.position()
    assert pos["epoch"] == 2 and pos["perm"] == epoch_perm(5, 7, 2) and pos["loader_state"] == {"i": 1}


def test_resume_position_and_empty_data():
    paths = ["a", "b"]
    seen = []

    def make(ordered, epoch, state):
        seen.append(state)
        return FakeLoader(ordered, 0, skip=0)

    r = EpochReader(paths, make, lambda e: e, epoch=4, perm=[1, 0], state={"i": 9})
    assert seen == [{"i": 9}] and r.epoch == 4 and r.perm == [1, 0]
    assert r.next() is None  # 次の周回でも 1 つも読めない
    r.close()
    assert r.loader is None
