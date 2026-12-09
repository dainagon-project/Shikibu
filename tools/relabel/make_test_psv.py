#!/usr/bin/env python3
"""
make_test_psv.py - スモークテスト用の小規模 PSV を生成する。

初期局面からランダムな合法手を指し続け、各手番の局面を PSV レコード
(40 バイト、docs/FORMATS.md §1) として書き出す。

- 0-31: PackedSfen (cshogi の to_psfen)
- 32-33: score (ダミー: -1500〜1500 の乱数。付け替えで差し替わる)
- 34-35: move (実際に指した手。cshogi.move16_to_psv で PSV 形式に変換)
- 36-37: gamePly (手数)
- 38: game_result (手番側から見て 勝 1・引分 0・負 -1。対局結果から決める)
- 39: padding (0)

使い方:
    python make_test_psv.py --output-dir <dir> [--games 6] [--seed 42]
"""

import argparse
import os
import random
import struct

import numpy as np
import cshogi

RECORD_SIZE = 40


def gen_game(rng, max_plies=400):
    """ランダム対局 1 局分を返す。

    戻り値は (レコードのリスト, 先手から見た結果 1/0/-1)。
    レコードの結果バイトは、手番側視点に直して書き込む段階で決めるため、
    ここでは (局面, 指し手, 手数, 手番) を集める。
    """
    cb = cshogi.Board()
    played = []
    while len(played) < max_plies:
        legal = list(cb.legal_moves)
        if not legal:
            # 詰まされた側 (手番側) の負け
            result_black = -1 if cb.turn == cshogi.BLACK else 1
            return played, result_black
        if cb.is_draw():
            return played, 0
        buf = np.zeros(32, dtype=np.uint8)
        cb.to_psfen(buf)
        move = rng.choice(legal)
        played.append((bytes(buf), cshogi.move16_to_psv(cshogi.move16(move)),
                       len(played) + 1, cb.turn))
        cb.push(move)
    return played, 0  # 長すぎる対局は引分扱い


def gen_records(rng, games):
    records = []
    for _ in range(games):
        played, result_black = gen_game(rng)
        for psfen, mv, ply, turn in played:
            r_stm = result_black if turn == cshogi.BLACK else -result_black
            score = rng.randint(-1500, 1500)
            rec = (psfen
                   + struct.pack('<h', score)
                   + struct.pack('<H', mv)
                   + struct.pack('<H', ply)
                   + struct.pack('<b', r_stm)
                   + struct.pack('<B', 0))
            assert len(rec) == RECORD_SIZE
            records.append(rec)
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--games", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    records = gen_records(rng, args.games)
    rng.shuffle(records)

    os.makedirs(args.output_dir, exist_ok=True)
    half = len(records) // 2
    for name, chunk in (("test_a.psv", records[:half]),
                        ("test_b.psv", records[half:])):
        with open(os.path.join(args.output_dir, name), "wb") as f:
            for rec in chunk:
                f.write(rec)
        print(f"{name}: {len(chunk)} records")
    print(f"total: {len(records)} records")


if __name__ == "__main__":
    main()
