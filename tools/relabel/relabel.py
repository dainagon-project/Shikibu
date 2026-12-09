#!/usr/bin/env python3
"""
relabel.py - Dainagon 教師データ付け替えツール

hcpe 教師データの各局面について Dainagon (ChunagonNetV3) に推論させ、
評価値 (score_cp) と指し手 (move16) を Dainagon の出力で付け替えた
新しい hcpe を書き出す。局面バイト・結果バイトは無変更でコピーする。

設計の正: 同じディレクトリの DESIGN.md

使い方:
    python relabel.py --input <hcpeファイル or ディレクトリ> \
                      --output <出力ディレクトリ> \
                      --model <checkpoint.pt> \
                      [--scale 600] [--batch 256] [--device cpu] \
                      --dainagon-dir <Dainagon リポジトリのルート> [--force]

- --model を省略するとランダム初期化の重みで動く（パイプライン検証専用。
  その出力の評価値・指し手に棋力上の意味はない）。
- --scale は 勝率→評価値変換の係数 (score_cp = logit(勝率) * scale)。
  既定 600 は Dainagon 学習時の定数に一致する。
- --estimate-scale を付けると、入力 hcpe の既存評価値と対局結果から
  Shikibu の estimate_eval_scale と同じ方法で評価値スケールを推定し、
  それを --scale の代わりに使う（入力教師データのスケールに出力を揃える）。
- --jobs N (N>=2) でファイル単位のマルチプロセス並列処理をする。
  各ファイルの出力は単一プロセス時とバイト単位で一致する。
- SCORE_CUTLINE は無効（Harumichi 2026-12-09 決定）。全レコードを残す。
- 再開可能: 出力ディレクトリの relabel_progress.json に処理済みファイルを
  記録し、再実行時はそれらをスキップする (--force で無効化)。
"""

import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import struct
import sys
import time

import numpy as np
import cshogi
import torch

RECORD_SIZE = 38
LOGIT_CLAMP = 50.0  # 学習側 (train.py) のクランプに合わせる

_TBL_NUM = str.maketrans("123456789", "987654321")
_TBL_ALP = str.maketrans("abcdefghi", "ihgfedcba")


# ---------------------------------------------------------------------------
# 指し手変換 (dainagon/train/train.py の usi_to_action / _rotate_move をそのまま移植)
# ---------------------------------------------------------------------------
def usi_to_action(usi):
    """USI文字列(例: 7g7f)を、[27方向 × 81マス = 2187次元]のインデックスに変換する"""
    if usi[1] == '*':  # 持ち駒の打ち込み
        piece_type = usi[0]
        drop_dict = {'P': 0, 'L': 1, 'N': 2, 'S': 3, 'G': 4, 'B': 5, 'R': 6}
        dir_idx = 20 + drop_dict[piece_type]

        to_file = int(usi[2])
        to_rank = ord(usi[3]) - ord('a')
        to_x = 9 - to_file
        to_y = to_rank
    else:  # 盤上の移動
        from_file = int(usi[0])
        from_rank = ord(usi[1]) - ord('a')
        to_file = int(usi[2])
        to_rank = ord(usi[3]) - ord('a')

        from_x = 9 - from_file
        from_y = from_rank
        to_x = 9 - to_file
        to_y = to_rank

        dx = to_x - from_x
        dy = to_y - from_y

        # 移動方向の特定 (0~9)
        if dy < 0 and dx == 0:
            dir_idx = 0
        elif dy < 0 and dx < 0 and dy == dx:
            dir_idx = 1
        elif dy < 0 and dx > 0 and -dy == dx:
            dir_idx = 2
        elif dy == 0 and dx < 0:
            dir_idx = 3
        elif dy == 0 and dx > 0:
            dir_idx = 4
        elif dy > 0 and dx == 0:
            dir_idx = 5
        elif dy > 0 and dx < 0 and dy == -dx:
            dir_idx = 6
        elif dy > 0 and dx > 0 and dy == dx:
            dir_idx = 7
        elif dy == -2 and dx == -1:
            dir_idx = 8
        elif dy == -2 and dx == 1:
            dir_idx = 9
        else:
            raise ValueError(f"Invalid move direction: {usi}")

        # 成る場合は +10
        if len(usi) == 5 and usi[4] == '+':
            dir_idx += 10

    to_sq = to_y * 9 + to_x
    return dir_idx * 81 + to_sq


def rotate_move(move_usi):
    """後手番用に USI を180度回転する (train.py の _rotate_move と同一)。"""
    if "*" in move_usi:
        return move_usi[0] + "*" + move_usi[2:].translate(_TBL_NUM).translate(_TBL_ALP)
    return move_usi[:2].translate(_TBL_NUM).translate(_TBL_ALP) + \
        move_usi[2:4].translate(_TBL_NUM).translate(_TBL_ALP) + move_usi[4:]


# ---------------------------------------------------------------------------
# モデル読み込み
# ---------------------------------------------------------------------------
class OnnxModel:
    """onnxruntime の薄いラッパ。torch のモデルと同じ (policy, value) を返す。

    Dainagon の train/exportonnx.py の出力形式を想定する:
    入力 'input' [B, 55, 9, 9]、出力 'policy' (2187 logits) と
    'value' (sigmoid 済みの勝率。eval モードで書き出されるため)。
    """

    def __init__(self, model_path, device):
        import onnxruntime as ort  # ONNX を使うときだけ必要

        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                     if str(device).startswith("cuda") else ["CPUExecutionProvider"])
        self.session = ort.InferenceSession(model_path, providers=providers)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        # FP16 で書き出されたモデル (exportonnx.py --fp16) は入力も FP16 を要求する
        self.input_dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
        # バッチ数が固定のモデル (static64 など) は、その数でしか推論できない
        self.fixed_batch = inp.shape[0] if isinstance(inp.shape[0], int) else None
        print(f"[model] ONNX loaded: {model_path} (providers: {self.session.get_providers()})")

    def _run(self, x_np):
        return self.session.run(["policy", "value"], {self.input_name: x_np})

    def __call__(self, x):
        x_np = x.detach().float().cpu().numpy().astype(self.input_dtype, copy=False)
        if self.fixed_batch and x_np.shape[0] != self.fixed_batch:
            # 固定バッチに満たない分はゼロ埋めして推論し、余分な出力は捨てる
            ps, vs = [], []
            for s in range(0, x_np.shape[0], self.fixed_batch):
                chunk = x_np[s:s + self.fixed_batch]
                if chunk.shape[0] < self.fixed_batch:
                    pad = np.zeros((self.fixed_batch - chunk.shape[0],) + chunk.shape[1:],
                                   dtype=chunk.dtype)
                    chunk = np.concatenate([chunk, pad], axis=0)
                p, v = self._run(chunk)
                ps.append(p)
                vs.append(v)
            policy = np.concatenate(ps, axis=0)[:x_np.shape[0]]
            value = np.concatenate(vs, axis=0)[:x_np.shape[0]]
        else:
            policy, value = self._run(x_np)
        return (torch.from_numpy(np.asarray(policy, dtype=np.float32)),
                torch.from_numpy(np.asarray(value, dtype=np.float32)))


def load_model(model_path, dainagon_dir, device, seed):
    if model_path and model_path.endswith(".onnx"):
        return OnnxModel(model_path, device)
    sys.path.insert(0, os.path.join(dainagon_dir, "train"))
    from network.network_chunagon_v28 import ChunagonNetV3  # noqa: E402

    model = ChunagonNetV3()
    if model_path:
        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict):
            for key in ("state_dict", "model", "model_state_dict"):
                if key in ckpt and isinstance(ckpt[key], dict):
                    ckpt = ckpt[key]
                    break
        model.load_state_dict(ckpt)
        print(f"[model] checkpoint loaded: {model_path}")
    else:
        torch.manual_seed(seed)
        model = ChunagonNetV3()
        print("[model] WARNING: --model 未指定。ランダム初期化の重みで推論します。")
        print("[model] WARNING: この出力はパイプライン検証専用で、棋力上の意味はありません。")
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 評価値スケールの推定 (Shikibu python/shikibu/train_dl.py の
# estimate_scale_from_samples をそのまま移植)
# ---------------------------------------------------------------------------
def estimate_scale_from_samples(score, result):
    """|score| >= 30000 を除き、BCE(sigmoid(score / S), r) を log S について
    黄金分割探索（範囲 [50, 5000]）で最小化する。r は勝 1・引分 0.5・負 0。"""
    keep = np.abs(score) < 30000
    s = score[keep].astype(np.float64)
    r = result[keep].astype(np.float64)
    if len(s) == 0:
        raise RuntimeError("尺度の推定に使える局面が無い")

    def loss(log_scale):
        p = 1.0 / (1.0 + np.exp(-s / np.exp(log_scale)))
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return float(-np.mean(r * np.log(p) + (1 - r) * np.log(1 - p)))

    lo, hi = np.log(50.0), np.log(5000.0)
    g = (np.sqrt(5.0) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    fa, fb = loss(a), loss(b)
    while hi - lo > 1e-4:
        if fa < fb:
            hi, b, fb = b, a, fa
            a = hi - g * (hi - lo)
            fa = loss(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + g * (hi - lo)
            fb = loss(b)
    return float(np.exp((lo + hi) / 2))


def estimate_scale_for_input(files, sample):
    """入力 hcpe 群から先頭 sample レコードまでを読み、既存評価値のスケールを推定する。

    hcpe の評価値は手番側から見た値、結果バイト (36) は 0=引分・1=先手勝・
    2=後手勝（絶対表記）なので、手番と突き合わせて手番側の勝敗 (1/0.5/0) に
    直してから推定する。結果バイトが範囲外のレコードは推定に使わない。
    """
    scores = []
    results = []
    cb = cshogi.Board()
    for fp in files:
        if len(scores) >= sample:
            break
        with open(fp, "rb") as f:
            data = f.read()
        for i in range(len(data) // RECORD_SIZE):
            if len(scores) >= sample:
                break
            rec = data[i * RECORD_SIZE:(i + 1) * RECORD_SIZE]
            game_result = rec[36]
            if game_result not in (0, 1, 2):
                continue
            cb.set_hcp(np.frombuffer(rec[:32], dtype=np.uint8).copy())
            if game_result == 0:
                r = 0.5
            else:
                stm_won = (game_result == 1) == (cb.turn == cshogi.BLACK)
                r = 1.0 if stm_won else 0.0
            scores.append(struct.unpack('<h', rec[32:34])[0])
            results.append(r)
    if not scores:
        raise RuntimeError("尺度の推定に使えるレコードが無い（結果バイトが全て範囲外）")
    est = estimate_scale_from_samples(np.array(scores), np.array(results))
    return est, len(scores)


# ---------------------------------------------------------------------------
# マルチプロセス並列処理 (--jobs)。ワーカーごとにモデルを1つ持つ。
# ---------------------------------------------------------------------------
_W = {}


def _worker_init(model_path, dainagon_dir, device, seed, scale, batch_size, threads):
    torch.set_num_threads(threads)
    sys.path.insert(0, os.path.join(dainagon_dir, "train"))
    import features as features_mod  # noqa: E402  (dainagon/train/features.py)
    _W["model"] = load_model(model_path, dainagon_dir, device, seed)
    _W["features"] = features_mod
    _W["scale"] = scale
    _W["batch"] = batch_size
    _W["device"] = device


def _worker_process(task):
    in_path, out_path = task
    n = relabel_file(in_path, out_path, _W["model"], _W["features"],
                     cshogi, torch, _W["scale"], _W["batch"], _W["device"])
    return os.path.basename(in_path), n


# ---------------------------------------------------------------------------
# 1ファイル分の付け替え
# ---------------------------------------------------------------------------
def relabel_file(in_path, out_path, model, features_mod, cshogi, torch,
                 scale, batch_size, device):
    with open(in_path, "rb") as f:
        data = f.read()
    n_records = len(data) // RECORD_SIZE
    if n_records == 0:
        # 空ファイルはそのままコピーして完了扱いにする
        with open(out_path, "wb") as f:
            f.write(data)
        return 0

    cb = cshogi.Board()
    out_records = [None] * n_records

    # バッチ単位で処理する
    for start in range(0, n_records, batch_size):
        end = min(start + batch_size, n_records)
        feats = []
        legal_info = []  # (合法手move16リスト, 対応するaction indexリスト)
        for i in range(start, end):
            rec = data[i * RECORD_SIZE:(i + 1) * RECORD_SIZE]
            hcp = np.frombuffer(rec[:32], dtype=np.uint8).copy()
            cb.set_hcp(hcp)
            is_white = (cb.turn == cshogi.WHITE)
            feats.append(features_mod.make_features_v16_fast(cb, is_white))

            move16s, action_idxs = [], []
            for m in cb.legal_moves:
                usi = cshogi.move_to_usi(m)
                label = rotate_move(usi) if is_white else usi
                try:
                    action_idxs.append(usi_to_action(label))
                except ValueError:
                    continue
                move16s.append(cshogi.move16(m))
            legal_info.append((move16s, action_idxs))

        x = torch.from_numpy(np.stack(feats)).to(device)
        with torch.no_grad():
            policy_logits, value_prob = model(x)
        policy_logits = policy_logits.float().cpu().numpy()
        value_prob = value_prob.float().cpu().numpy().reshape(-1)

        for j, i in enumerate(range(start, end)):
            rec = data[i * RECORD_SIZE:(i + 1) * RECORD_SIZE]
            move16s, action_idxs = legal_info[j]
            if not move16s:
                # 合法手がない（詰み等）局面は元のレコードをそのまま残す
                out_records[i] = rec
                continue
            idx_arr = np.array(action_idxs, dtype=np.int64)
            best_pos = int(np.argmax(policy_logits[j][idx_arr]))
            chosen_move16 = move16s[best_pos]

            p = float(min(max(value_prob[j], 1e-7), 1.0 - 1e-7))
            logit = math.log(p / (1.0 - p))
            logit = max(min(logit, LOGIT_CLAMP), -LOGIT_CLAMP)
            score_cp = int(round(logit * scale))
            score_cp = max(min(score_cp, 32767), -32768)

            out_records[i] = (rec[:32]
                              + struct.pack('<h', score_cp)
                              + struct.pack('<H', chosen_move16)
                              + rec[36:38])

    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as f:
        for rec in out_records:
            f.write(rec)
    os.replace(tmp_path, out_path)
    return n_records


def main():
    ap = argparse.ArgumentParser(description="Dainagon hcpe 付け替えツール")
    ap.add_argument("--input", required=True, help="hcpeファイル or *.hcpe を含むディレクトリ")
    ap.add_argument("--output", required=True, help="出力ディレクトリ")
    ap.add_argument("--model", default=None, help="チェックポイント (.pt の state_dict、または exportonnx.py で書き出した .onnx) のパス。省略時はランダム初期化（検証専用）")
    ap.add_argument("--scale", type=float, default=600.0, help="勝率→評価値変換の Scale (既定 600)")
    ap.add_argument("--batch", type=int, default=256, help="推論バッチサイズ")
    ap.add_argument("--device", default="cpu", help="cpu / cuda")
    ap.add_argument("--dainagon-dir", default=None,
                    help="Dainagon リポジトリのルート (features / network の import 元。必須)")
    ap.add_argument("--seed", type=int, default=0, help="ランダム初期化時のシード")
    ap.add_argument("--force", action="store_true", help="処理済みファイルも再処理する")
    ap.add_argument("--jobs", type=int, default=1,
                    help="ファイル単位の並列プロセス数 (既定 1 = 従来動作)")
    ap.add_argument("--estimate-scale", action="store_true",
                    help="入力hcpeの既存評価値と対局結果から Scale を推定して使う (--scale より優先)")
    ap.add_argument("--scale-sample", type=int, default=20000,
                    help="--estimate-scale で推定に使う最大レコード数 (既定 20000)")
    args = ap.parse_args()
    if not args.dainagon_dir:
        print("[error] --dainagon-dir が必要です (Dainagon リポジトリのルートを指定)")
        return 1

    if os.path.isdir(args.input):
        files = sorted(glob.glob(os.path.join(args.input, "*.hcpe")))
    else:
        files = [args.input]
    if not files:
        print("[error] 入力hcpeが見つかりません:", args.input)
        return 1

    scale = args.scale
    if args.estimate_scale:
        scale, n_sample = estimate_scale_for_input(files, args.scale_sample)
        print(f"[scale] 入力データから推定: scale={scale:.1f} "
              f"(サンプル {n_sample} レコード, --scale {args.scale} は不使用)")

    os.makedirs(args.output, exist_ok=True)
    manifest_path = os.path.join(args.output, "relabel_progress.json")
    done = []
    if os.path.exists(manifest_path) and not args.force:
        with open(manifest_path) as f:
            done = json.load(f).get("done", [])
    done_set = set(done)

    todo = []
    for fp in files:
        name = os.path.basename(fp)
        if name in done_set:
            print(f"[skip] {name} (処理済み)")
        else:
            todo.append(fp)
    print(f"[run] scale={scale} batch={args.batch} device={args.device} "
          f"jobs={args.jobs} files={len(files)} todo={len(todo)}")

    total = 0
    t0 = time.time()

    def record_done(name, n, dt):
        nonlocal total
        total += n
        done.append(name)
        done_set.add(name)
        with open(manifest_path, "w") as f:
            json.dump({"done": done}, f, indent=1)
        print(f"[done] {name}: {n} records ({dt:.1f}s)", flush=True)

    if args.jobs >= 2 and len(todo) >= 2:
        threads = max(1, (os.cpu_count() or 1) // args.jobs)
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=args.jobs, initializer=_worker_init,
                      initargs=(args.model, args.dainagon_dir, args.device,
                                args.seed, scale, args.batch, threads)) as pool:
            tasks = [(fp, os.path.join(args.output, os.path.basename(fp)))
                     for fp in todo]
            for name, n in pool.imap_unordered(_worker_process, tasks):
                record_done(name, n, time.time() - t0)
    elif todo:
        sys.path.insert(0, os.path.join(args.dainagon_dir, "train"))
        import features as features_mod  # noqa: E402  (dainagon/train/features.py)
        torch.set_num_threads(os.cpu_count() or 1)
        model = load_model(args.model, args.dainagon_dir, args.device, args.seed)
        for fp in todo:
            t1 = time.time()
            n = relabel_file(fp, os.path.join(args.output, os.path.basename(fp)),
                             model, features_mod, cshogi, torch,
                             scale, args.batch, args.device)
            record_done(os.path.basename(fp), n, time.time() - t1)

    elapsed = time.time() - t0
    rate = f", {total / elapsed:.0f} records/s" if elapsed > 0 and total else ""
    print(f"[finish] total {total} records, {elapsed:.1f}s{rate}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
