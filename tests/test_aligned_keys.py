# NNUE と DL で設定をそろえたことの確認。変更禁止ではない。
#
# ■ 両方の学習器が max_minutes・save_every_steps・val_at_end を持つ（片方にしか無かったもの）
# ■ DL は λ を lam（NNUE と同じ名前）でも value_mix_lambda（従来の名前）でも書ける。両方あって違えば止める
import copy
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

from shikibu import train, train_dl  # noqa: E402


def test_both_trainers_have_the_same_keys():
    for key in ("max_minutes", "save_every_steps", "save_every_minutes", "val_at_end", "val_every_steps", "lam"):
        assert key in train.DEFAULTS["train"], key
        assert key in train_dl.DEFAULTS["train"], key


def _dl_cfg(**train_over):
    cfg = copy.deepcopy(train_dl.DEFAULTS)
    cfg["data"]["train_glob"] = "/x/*.psv"
    cfg["output"]["out_dir"] = "/o"
    cfg["model"]["network"] = "dl_32_HT_H_H"
    cfg["train"].update(total_steps=10, max_steps=10, **train_over)
    return cfg


@pytest.mark.parametrize("over,expect", [({}, 0.5), ({"lam": 0.3}, 0.3), ({"value_mix_lambda": 0.7}, 0.7),
                                         ({"lam": 0.4, "value_mix_lambda": 0.4}, 0.4)])
def test_dl_lam_alias(over, expect):
    cfg = _dl_cfg(**over)
    train_dl.validate(cfg)
    assert cfg["train"]["lam"] == cfg["train"]["value_mix_lambda"] == expect


def test_dl_lam_conflict_stops():
    with pytest.raises(ValueError, match="lam"):
        train_dl.validate(_dl_cfg(lam=0.3, value_mix_lambda=0.6))
