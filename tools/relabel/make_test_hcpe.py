#!/usr/bin/env python3
"""
make_test_hcpe.py - スモークテスト用の小規模 hcpe を生成する。

初期局面からランダムな合法手を指し続け、各手番の局面を hcpe レコード
(38バイト) として書き出す。評価値・指し手はダミー値で、付け替えで
差し替わることを検証できるよう、結果バイト (36) と用途未確認バイト
(37) には識別しやすい値を入れる。

使い方:
    python make_test_hcpe.py --output-dir <dir> [--games 6] [--seed 42]
"""

import argparse
import os
import random
import struct

import numpy as np
import cshogi

RECORD_SIZE = 38
DUMMY_SCORE = 12345
RESULT_BYTE = 2       # 検証用に固定値
BYTE37 = 0xAB         # 検証用に固定値


def gen_records(rng, games, max_plies=120):
    records = []
    for _ in range(games):
        cb = cshogi.Board()
        for _ply in range(max_plies):
            legal = list(cb.legal_moves)
            if not legal:
                break
            buf = np.zeros(32, dtype=np.uint8)
            cb.to_hcp(buf)
            move = rng.choice(legal)
            rec = (bytes(buf)
                   + struct.pack('<h', DUMMY_SCORE)
                   + struct.pack('<H', cshogi.move16(move))
                   + struct.pack('<B', RESULT_BYTE)
                   + struct.pack('<B', BYTE37))
            assert len(rec) == RECORD_SIZE
            records.append(rec)
            cb.push(move)
            over = cb.is_game_over() if callable(cb.is_game_over) else cb.is_game_over
            if over:
                break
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
    for name, chunk in (("test_a.hcpe", records[:half]),
                        ("test_b.hcpe", records[half:])):
        with open(os.path.join(args.output_dir, name), "wb") as f:
            for rec in chunk:
                f.write(rec)
        print(f"{name}: {len(chunk)} records")
    print(f"total: {len(records)} records")


if __name__ == "__main__":
    main()
