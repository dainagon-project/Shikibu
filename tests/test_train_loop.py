# 学習を回す共通の枠（train_common.TrainLoop）の確認。変更禁止ではない。学習器の中身の代わりに、数えるだけの偽物を使う。
#
# ■ max_steps まで回し、終わりに保存して end 行（stopped_by = "max_steps"）を書く
# ■ max_minutes で止まる（stopped_by = "max_minutes"）
# ■ save_every_steps ごとに保存する。検証は val_every_steps ごと、FINAL_VALIDATE なら終わりにも
# ■ 次のバッチは、今のステップを積む前に読む（max_steps の最後の 1 回は読まない）
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from shikibu.train_common import TrainLoop  # noqa: E402


class Log:
    def __init__(self):
        self.rows = []

    def write(self, rec):
        self.rows.append(rec)

    def close(self):
        pass


class Status:
    def enter(self, name, log=None):
        pass

    def progress(self, *a):
        pass


class Fake(TrainLoop):
    def __init__(self, max_steps, final=False, **train):
        self.FINAL_VALIDATE = final
        self.t = {"max_steps": max_steps, "log_every_steps": 1, "progress_every_sec": 1000.0,
                  "val_every_steps": 3, "save_every_minutes": 1000.0, **train}
        self.log, self.status = Log(), Status()
        self.step, self.saved_step, self.timing = 0, -1, {}
        self.t0 = self.last_save = time.monotonic()
        self.pos_since_log = self.pos_since_print = 0
        self.bad_records, self.device, self.val = 0, torch.device("cpu"), object()
        self.fetched, self.saves, self.vals = 0, [], []

    cur_epoch = 0

    def _first_fetch(self):
        return self._fetch()

    def _fetch(self):
        self.fetched += 1
        return (None, None, None)

    def _train_step(self, x, ev, meta):
        self.step += 1
        return 0.5

    def _train_fields(self, out):
        return {"loss": out}

    def _startup_fields(self):
        return {}

    def _validate(self):
        self.vals.append(self.step)

    def save(self, reason):
        self.saves.append((self.step, reason))
        self.saved_step, self.last_save = self.step, time.monotonic()

    def _close_readers(self):
        pass


def test_runs_to_max_steps():
    f = Fake(7, save_every_steps=2)
    f.run()
    assert f.step == 7 and f.fetched == 7
    assert [s for s, r in f.saves if r == "periodic"] == [2, 4, 6] and f.saves[-1] == (7, "final")
    assert f.vals == [3, 6]
    end = f.log.rows[-1]
    assert end["type"] == "end" and end["stopped_by"] == "max_steps"
    trains = [r for r in f.log.rows if r["type"] == "train"]
    assert len(trains) == 7 and all("data_wait_frac" in r and "eta_sec" in r for r in trains)


def test_final_validate_and_max_minutes():
    f = Fake(7, final=True)
    f.run()
    assert f.vals == [3, 6, 7]
    g = Fake(10**9, max_minutes=1e-9)
    g.run()
    assert g.step <= 1 and g.log.rows[-1]["stopped_by"] == "max_minutes"
