#!/usr/bin/env python3
"""
verify_relabel.py - 付け替え出力の検証。

使い方:
    python verify_relabel.py --input-dir <元hcpe dir> --output-dir <付け替え後 dir>

検証項目:
  (a) レコード数・ファイルサイズが一致する
  (b) 局面バイト (0-31) と結果・未確認バイト (36-37) が無変更
  (c) 評価値・指し手が再パース可能 (set_hcp が通り、move16 が復号できる)
  (d) 書き出された指し手が、その局面の合法手である
  参考: 評価値・指し手が元のダミー値から変わったレコードの割合も出す
"""

import argparse
import glob
import os
import struct
import sys

import numpy as np
import cshogi

RECORD_SIZE = 38


def read_records(path):
    with open(path, "rb") as f:
        data = f.read()
    assert len(data) % RECORD_SIZE == 0, f"{path}: サイズが38の倍数でない"
    return [data[i:i + RECORD_SIZE] for i in range(0, len(data), RECORD_SIZE)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    cb = cshogi.Board()
    total = 0
    changed_score = 0
    changed_move = 0
    white_records = 0
    failures = []

    for in_path in sorted(glob.glob(os.path.join(args.input_dir, "*.hcpe"))):
        name = os.path.basename(in_path)
        out_path = os.path.join(args.output_dir, name)
        if not os.path.exists(out_path):
            failures.append(f"{name}: 出力ファイルがない")
            continue
        in_recs = read_records(in_path)
        out_recs = read_records(out_path)

        # (a) レコード数・サイズ
        if len(in_recs) != len(out_recs) or \
                os.path.getsize(in_path) != os.path.getsize(out_path):
            failures.append(f"{name}: レコード数/サイズ不一致 "
                            f"({len(in_recs)} vs {len(out_recs)})")
            continue

        for idx, (ri, ro) in enumerate(zip(in_recs, out_recs)):
            total += 1
            # (b) 無変更バイト
            if ri[:32] != ro[:32] or ri[36:38] != ro[36:38]:
                failures.append(f"{name}#{idx}: コピー領域 (0-31, 36-37) が変化")
                continue
            # (c) 再パース
            try:
                cb.set_hcp(np.frombuffer(ro[:32], dtype=np.uint8).copy())
                score = struct.unpack('<h', ro[32:34])[0]
                move16 = struct.unpack('<H', ro[34:36])[0]
                move = cb.move_from_move16(move16)
                usi = cshogi.move_to_usi(move16)
            except Exception as e:  # noqa: BLE001
                failures.append(f"{name}#{idx}: 再パース失敗: {e}")
                continue
            if cb.turn == cshogi.WHITE:
                white_records += 1
            # (d) 合法手か
            if move not in list(cb.legal_moves):
                failures.append(f"{name}#{idx}: 指し手 {usi} が合法手でない "
                                f"(turn={'white' if cb.turn == cshogi.WHITE else 'black'})")
            if ri[32:34] != ro[32:34]:
                changed_score += 1
            if ri[34:36] != ro[34:36]:
                changed_move += 1

    print(f"検証レコード数: {total} (うち後手番 {white_records})")
    if total:
        print(f"評価値が変化: {changed_score}/{total} ({changed_score / total:.1%})")
        print(f"指し手が変化: {changed_move}/{total} ({changed_move / total:.1%})")
    if failures:
        print(f"FAIL: {len(failures)} 件")
        for msg in failures[:20]:
            print("  -", msg)
        return 1
    print("OK: (a) サイズ一致 / (b) コピー領域無変更 / (c) 再パース可能 / (d) 全指し手が合法手")
    return 0


if __name__ == "__main__":
    sys.exit(main())
