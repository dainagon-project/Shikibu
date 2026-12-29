"""log.jsonl のどの行にも type と同じ値の kind が入る（NNUE・DL で同じ形）。変更禁止ではない。"""
import json

from shikibu.train_common import JsonlLog


def test_every_row_gets_kind(tmp_path):
    p = tmp_path / "log.jsonl"
    log = JsonlLog(str(p))
    log.write({"type": "train", "step": 1})
    log.write({"type": "val", "kind": "val", "step": 1})  # DL のように両方あるときはそのまま
    log.write({"type": "phase", "name": "train"})
    log.close()
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    assert [r["kind"] for r in rows] == ["train", "val", "phase"]
    assert all(r["kind"] == r["type"] for r in rows)
