#!/usr/bin/env python3
"""
verify_relabel.py - 付け替え出力の検証 (PSV / hcpe 両対応)。

使い方:
    python verify_relabel.py --input-dir <元データ dir> --output-dir <付け替え後 dir>
                             [--keep-move]

検証項目:
  (a) レコード数・ファイルサイズが一致する
  (b) コピー領域が無変更
      psv: 局面 (0-31) と 手数・結果・padding (36-39)
      hcpe: 局面 (0-31) と 結果・未確認バイト (36-37)
  (c) 評価値・指し手が再パース可能 (局面を復元でき、指し手が復号できる)
  (d) 書き出された指し手が、その局面の合法手である
      (合法手が無い局面では、レコード全体が元のままであること)
  --keep-move のときは、指し手バイトが全レコードで無変更なことも確かめる。
  入力自体が読み解けないレコードは、出力が元のままコピーされていることだけ確かめる。
  参考: 評価値・指し手が元の値から変わったレコードの割合も出す。
"""

import argparse
import glob
import os
import struct
import sys

import numpy as np
import cshogi

RECORD_SIZES = {"psv": 40, "hcpe": 38}
COPY_TAIL = {"psv": (36, 40), "hcpe": (36, 38)}


def read_records(path, recsize):
    with open(path, "rb") as f:
        data = f.read()
    assert len(data) % recsize == 0, f"{path}: サイズが{recsize}の倍数でない"
    return [data[i:i + recsize] for i in range(0, len(data), recsize)]


def set_position(cb, rec, fmt):
    if fmt == "psv":
        cb.set_psfen(np.frombuffer(rec[:32], dtype=np.uint8).copy())
    else:
        cb.set_hcp(np.frombuffer(rec[:32], dtype=np.uint8).copy())


def output_move(cb, rec, fmt):
    """出力レコードの指し手を cshogi の move に直す。"""
    move16 = struct.unpack('<H', rec[34:36])[0]
    if fmt == "psv":
        move16 = cshogi.move16_from_psv(move16)
    return cb.move_from_move16(move16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--keep-move", action="store_true",
                    help="指し手バイトが無変更であることも検証する")
    args = ap.parse_args()

    cb = cshogi.Board()
    total = 0
    changed_score = 0
    changed_move = 0
    white_records = 0
    copied_records = 0
    failures = []

    in_paths = sorted(glob.glob(os.path.join(args.input_dir, "*.psv"))
                      + glob.glob(os.path.join(args.input_dir, "*.hcpe")))
    for in_path in in_paths:
        name = os.path.basename(in_path)
        fmt = "psv" if name.lower().endswith(".psv") else "hcpe"
        recsize = RECORD_SIZES[fmt]
        tail_lo, tail_hi = COPY_TAIL[fmt]
        out_path = os.path.join(args.output_dir, name)
        if not os.path.exists(out_path):
            failures.append(f"{name}: 出力ファイルがない")
            continue
        in_recs = read_records(in_path, recsize)
        out_recs = read_records(out_path, recsize)

        # (a) レコード数・サイズ
        if len(in_recs) != len(out_recs) or \
                os.path.getsize(in_path) != os.path.getsize(out_path):
            failures.append(f"{name}: レコード数/サイズ不一致 "
                            f"({len(in_recs)} vs {len(out_recs)})")
            continue

        for idx, (ri, ro) in enumerate(zip(in_recs, out_recs)):
            total += 1
            # (b) 無変更バイト
            if ri[:32] != ro[:32] or ri[tail_lo:tail_hi] != ro[tail_lo:tail_hi]:
                failures.append(f"{name}#{idx}: コピー領域が変化")
                continue
            if args.keep_move and ri[34:36] != ro[34:36]:
                failures.append(f"{name}#{idx}: --keep-move なのに指し手が変化")
                continue
            # 入力が読み解けないレコードは、丸ごとコピーが正解
            try:
                set_position(cb, ri, fmt)
            except Exception:  # noqa: BLE001
                if ri != ro:
                    failures.append(f"{name}#{idx}: 読み解けない入力なのに出力が変化")
                else:
                    copied_records += 1
                continue
            # (c) 再パース
            try:
                set_position(cb, ro, fmt)
                move = output_move(cb, ro, fmt)
                usi = cshogi.move_to_usi(move)
            except Exception as e:  # noqa: BLE001
                failures.append(f"{name}#{idx}: 再パース失敗: {e}")
                continue
            if cb.turn == cshogi.WHITE:
                white_records += 1
            # (d) 合法手か
            legal = list(cb.legal_moves)
            if not legal:
                if ri != ro:
                    failures.append(f"{name}#{idx}: 合法手が無いのにレコードが変化")
                    continue
            elif move not in legal:
                failures.append(f"{name}#{idx}: 指し手 {usi} が合法手でない "
                                f"(turn={'white' if cb.turn == cshogi.WHITE else 'black'})")
            if ri[32:34] != ro[32:34]:
                changed_score += 1
            if ri[34:36] != ro[34:36]:
                changed_move += 1

    print(f"検証レコード数: {total} (うち後手番 {white_records}, コピー {copied_records})")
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
