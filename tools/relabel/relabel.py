#!/usr/bin/env python3
"""
relabel.py - Dainagon 教師データ付け替えツール (v3)

教師データ (PSV / hcpe) の各局面について Dainagon (ChunagonNetV3) に推論させ、
評価値 (score) と指し手 を Dainagon の出力で付け替えた新しいファイルを書き出す。
局面バイト・結果など、それ以外のバイトは無変更でコピーする。
付け替えた教師データは Shikibu の学習に使う想定。

設計の正: 同じディレクトリの DESIGN.md

v2 の変更点 (PR #21 レビュー対応):
- PSV (40 バイト) に対応した。hcpe (38 バイト) と形式を自動判定する。
  PSV の score は手番側視点・game_result も手番側視点 (1/0/-1) で、
  hcpe の gameResult (0 引分・1 先手勝・2 後手勝、絶対表記) とは解釈が違う。
- 特徴量は Shikibu 本体の高速経路に乗せた: Rust の shikibu_feat.dl_record /
  dl_record_hcpe で局面を詰め、shikibu.dl_features.expand で 55 チャンネルに
  展開する (Dainagon の make_features_v16_fast とビット単位で一致することを
  受け入れテストで確認済み)。特徴量のために Dainagon リポジトリを借りる
  必要はなくなった (--dainagon-dir は .pt 読み込み時のネットワーク定義にだけ使う)。
- 合法手の列挙は cshogi のまま (shikibu_feat に合法手生成が無いため)。
  起動時にその旨をログに出す。
- ストリーミング化: ファイル全体をメモリに載せず、一定件数ずつ
  読んで・推論して・書く。
- 再開は件数単位: --progress-every 件ごとに進捗 (出力ファイル横の
  <名前>.progress.json) を記録し、ファイル途中から再開できる。
  出力は追記方式で、再開時は進捗に記録されたバイト数まで出力を切り詰めてから
  続けるので、途中まで書けた出力と進捗がずれても壊れない。
- --keep-move: 指し手は元のまま残し、評価値だけ付け替える。
  合法手の列挙を丸ごと省けるので速い (NNUE の学習は PSV の指し手欄を使わない)。
- 品質ログ: 一定件数ごとに、元の評価値との相関と、評価値の符号と勝敗の
  一致率を [quality] 行で出す。

v3 の変更点 (PR #21 レビュー細部4点):
- --amp: .pt 推論を torch.autocast("cuda", dtype=torch.float16) で包む
  (GPU のときだけ有効。既定・CPU・ONNX では従来どおり)。
- 完了印 <出力>.done.json: 完了時に設定フィンガープリントを書き、
  同じ設定での再実行はスキップ、設定が違えば警告して止める (--force で再処理)。
  完了印が無い既存出力は v2 の従来挙動 (進捗サイドカー／サイズ一致スキップ)。
- --network-module: .pt 読み込み時のネットワーク定義モジュールを指定できる
  (既定 network.network_chunagon_v28)。

使い方:
    python relabel.py --input <psv/hcpeファイル or ディレクトリ> \
                      --output <出力ディレクトリ> \
                      --model <checkpoint.pt or .onnx> \
                      --dainagon-dir <Dainagon リポジトリのルート (.pt のとき必須)> \
                      [--scale 600] [--batch 256] [--device cpu] [--force]

- --model を省略するとランダム初期化の重みで動く (パイプライン検証専用。
  その出力の評価値・指し手に棋力上の意味はない)。
- --scale は 勝率→評価値変換の係数 (score_cp = logit(勝率) * scale)。
  既定 600 は Dainagon 学習時の定数に一致する。
- --estimate-scale を付けると、入力データの既存評価値と対局結果から
  Shikibu の estimate_eval_scale と同じ方法で評価値スケールを推定し、
  それを --scale の代わりに使う (入力教師データのスケールに出力を揃える)。
- --jobs N (N>=2) でファイル単位のマルチプロセス並列処理をする。
  各ファイルの出力は単一プロセス時とバイト単位で一致する。
- SCORE_CUTLINE は無効 (Harumichi 2026-12-09 決定)。全レコードを残す。
- 読み解けないレコードは、元のままコピーして件数を数える (学習ローダーは
  飛ばすが、付け替えは入力と出力のレコード数を一致させる必要があるため)。
"""

import argparse
import contextlib
import importlib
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

# Shikibu 本体の python パッケージ (shikibu.dl_features) を、このファイルの
# 位置 (tools/relabel/) から辿って import できるようにする。
_HERE = os.path.dirname(os.path.abspath(__file__))
_PYDIR = os.path.normpath(os.path.join(_HERE, "..", "..", "python"))
if os.path.isdir(_PYDIR) and _PYDIR not in sys.path:
    sys.path.insert(0, _PYDIR)

try:
    import shikibu_feat
    from shikibu.dl_features import expand as _expand_features
except ImportError as _e:  # 起動時に分かりやすく止める
    shikibu_feat = None
    _IMPORT_ERROR = _e

LOGIT_CLAMP = 50.0  # 学習側 (train.py) のクランプに合わせる

# 形式ごとのレコード長。psv: docs/FORMATS.md §1、hcpe: §9。
RECORD_SIZES = {"psv": 40, "hcpe": 38}

DEFAULT_NETWORK_MODULE = "network.network_chunagon_v28"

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
    出力が3つあるモデル (policy / value / result) でも policy と value だけを読む。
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


def _import_network_class(dainagon_dir, network_module):
    """--network-module で指定されたモジュールから ChunagonNetV3 を import する。

    モジュールが無い／クラスが無い場合は、指定値と探索元を示して ValueError で止める。
    """
    train_dir = os.path.join(dainagon_dir, "train")
    if train_dir not in sys.path:
        sys.path.insert(0, train_dir)
    try:
        mod = importlib.import_module(network_module)
    except ImportError as e:
        raise ValueError(
            f"--network-module {network_module!r} を import できません "
            f"({train_dir} 配下を探しました): {e}") from e
    cls = getattr(mod, "ChunagonNetV3", None)
    if cls is None:
        raise ValueError(
            f"--network-module {network_module!r} に ChunagonNetV3 がありません")
    return cls


def load_model(model_path, dainagon_dir, device, seed,
               network_module=DEFAULT_NETWORK_MODULE):
    if model_path and model_path.endswith(".onnx"):
        return OnnxModel(model_path, device)
    # .pt (と省略時のランダム初期化) はネットワーク定義が要る
    if not dainagon_dir:
        raise ValueError("--dainagon-dir が必要です (.pt の読み込みには Dainagon の"
                         "ネットワーク定義を使うため。ONNX なら不要)")
    ChunagonNetV3 = _import_network_class(dainagon_dir, network_module)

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


def _record_score_result(rec, fmt):
    """1 レコードから (元の評価値, 手番側の勝敗 1/0.5/0) を取り出す。推定用。

    psv: score は手番側視点、game_result (38) も手番側視点 (1/0/-1) なので
    そのまま (result + 1) / 2 にする。範囲外は None。
    hcpe: dl_record_hcpe が (評価値, 手番側の勝敗 0・0.5・1) を返す。
    読み解けないレコードは None。
    """
    if fmt == "psv":
        r = struct.unpack_from('<b', rec, 38)[0]
        if r not in (-1, 0, 1):
            return None
        return struct.unpack_from('<h', rec, 32)[0], (r + 1) / 2.0
    try:
        _b, _h, _c, _mv, score, result = shikibu_feat.dl_record_hcpe(rec)
    except Exception:
        return None
    return int(score), float(result)


def estimate_scale_for_input(files, sample):
    """入力ファイル群の先頭から sample レコードまでを読み、既存評価値のスケールを推定する。

    files は (パス, 形式) のリスト。形式ごとに結果バイトの解釈が違うので
    _record_score_result で手番側の勝敗にそろえてから推定する。
    """
    scores = []
    results = []
    for fp, fmt in files:
        if len(scores) >= sample:
            break
        recsize = RECORD_SIZES[fmt]
        with open(fp, "rb") as f:
            while len(scores) < sample:
                data = f.read(recsize * 8192)
                if not data:
                    break
                for i in range(len(data) // recsize):
                    if len(scores) >= sample:
                        break
                    sr = _record_score_result(data[i * recsize:(i + 1) * recsize], fmt)
                    if sr is not None:
                        scores.append(sr[0])
                        results.append(sr[1])
    if not scores:
        raise RuntimeError("尺度の推定に使えるレコードが無い（読み解けない／結果が範囲外）")
    est = estimate_scale_from_samples(np.array(scores), np.array(results))
    return est, len(scores)


# ---------------------------------------------------------------------------
# 形式の判定
# ---------------------------------------------------------------------------
def detect_format(path):
    """ファイルの形式 (psv / hcpe) を拡張子→サイズの順で判定する。判定できなければ ValueError。"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".psv":
        return "psv"
    if ext == ".hcpe":
        return "hcpe"
    size = os.path.getsize(path)
    by40 = size % 40 == 0
    by38 = size % 38 == 0
    if by40 and not by38:
        return "psv"
    if by38 and not by40:
        return "hcpe"
    raise ValueError(f"形式を判定できません（拡張子が .psv / .hcpe でなく、サイズ {size} からも"
                     "決められない）: " + path)


def collect_files(input_path):
    """入力 (ファイル or ディレクトリ) から (パス, 形式) のリストを作る。"""
    if os.path.isdir(input_path):
        paths = sorted(glob.glob(os.path.join(input_path, "*.psv"))
                       + glob.glob(os.path.join(input_path, "*.hcpe"))
                       + glob.glob(os.path.join(input_path, "*.PSV"))
                       + glob.glob(os.path.join(input_path, "*.HCPE")))
    else:
        paths = [input_path]
    files = []
    for p in paths:
        files.append((p, detect_format(p)))
    return files


# ---------------------------------------------------------------------------
# 品質の記録 (元の評価値との相関、符号と勝敗の一致率)
# ---------------------------------------------------------------------------
class QualityStats:
    """付け替えたレコードについての (旧評価値, 新評価値, 手番側の勝敗) の集計。

    相関は Pearson。符号の一致は、勝敗が付いた (引分でない) レコードについて、
    勝ちなら新評価値 > 0、負けなら新評価値 < 0 の割合 (0 は不一致として数える)。
    """

    def __init__(self):
        self.n = 0
        self.sx = self.sy = self.sxy = self.sxx = self.syy = 0.0
        self.decided = 0
        self.agree = 0

    def add(self, old_score, new_score, result_stm):
        """result_stm は手番側の勝敗 (1 勝・0.5 引分・0 負)。"""
        self.n += 1
        x, y = float(old_score), float(new_score)
        self.sx += x
        self.sy += y
        self.sxy += x * y
        self.sxx += x * x
        self.syy += y * y
        if result_stm == 1.0:
            self.decided += 1
            if new_score > 0:
                self.agree += 1
        elif result_stm == 0.0:
            self.decided += 1
            if new_score < 0:
                self.agree += 1

    def merge(self, other):
        self.n += other.n
        self.sx += other.sx
        self.sy += other.sy
        self.sxy += other.sxy
        self.sxx += other.sxx
        self.syy += other.syy
        self.decided += other.decided
        self.agree += other.agree

    def corr(self):
        if self.n < 2:
            return float("nan")
        vx = self.sxx - self.sx * self.sx / self.n
        vy = self.syy - self.sy * self.sy / self.n
        if vx <= 0 or vy <= 0:
            return float("nan")
        return (self.sxy - self.sx * self.sy / self.n) / math.sqrt(vx * vy)

    def summary(self):
        agree = f"{self.agree / self.decided:.3f}" if self.decided else "n/a"
        c = self.corr()
        corr = f"{c:.4f}" if c == c else "n/a"  # 旧評価値が定数だと相関は定義できない
        return (f"n={self.n} corr(old,new)={corr} "
                f"sign_agree={agree} (decided={self.decided})")


# ---------------------------------------------------------------------------
# 1 サブバッチ分の付け替え
# ---------------------------------------------------------------------------
def _legal_actions(cb, rec, fmt):
    """局面の合法手を列挙し、(出力形式の指し手コードのリスト, action 番号のリスト) を返す。

    合法手の生成は cshogi が担う (shikibu_feat に合法手生成が無いため)。
    psv は set_psfen、hcpe は set_hcp で局面を復元する。
    出力の指し手コードは、psv なら PSV の 16 ビット形式 (cshogi.move16_to_psv)、
    hcpe なら cshogi の 16 ビット形式。
    """
    if fmt == "psv":
        cb.set_psfen(np.frombuffer(rec[:32], dtype=np.uint8).copy())
    else:
        cb.set_hcp(np.frombuffer(rec[:32], dtype=np.uint8).copy())
    is_white = (cb.turn == cshogi.WHITE)
    codes, idxs = [], []
    for m in cb.legal_moves:
        usi = cshogi.move_to_usi(m)
        label = rotate_move(usi) if is_white else usi
        try:
            idx = usi_to_action(label)
        except ValueError:
            continue
        if fmt == "psv":
            code = cshogi.move16_to_psv(cshogi.move16(m))
            if code == 0:  # 変換できない (Rust の cshogi_move_to_psv と同じ規則)
                continue
        else:
            code = cshogi.move16(m)
        codes.append(code)
        idxs.append(idx)
    return codes, idxs


def process_subbatch(records, fmt, model, device, scale, keep_move, cb, amp=False):
    """レコードのリストを付け替える。

    戻り値は (出力バイト列, QualityStats, コピーした (付け替えなかった) 件数)。
    手順: Rust で詰める → (必要なら) 合法手列挙 → expand で 55ch 化 → 推論 →
    評価値と指し手を差し替えて組み直す。
    """
    n = len(records)
    out = [None] * n
    quality = QualityStats()
    copied = 0

    # 1) Rust で詰める。読み解けないレコードは元のままコピーする。
    boards = bytearray()
    hands = bytearray()
    checks = []
    feat_row = [-1] * n  # レコード番号 → 特徴の行番号
    old_scores = [0] * n
    results_stm = [0.5] * n
    for i, rec in enumerate(records):
        try:
            if fmt == "psv":
                b, h, c, _mv = shikibu_feat.dl_record(rec)
                sr = _record_score_result(rec, fmt)
                if sr is None:  # dl_record が通したのに結果が範囲外、は起きないはず
                    raise ValueError("result out of range")
                old_scores[i], results_stm[i] = sr
            else:
                b, h, c, _mv, sc, rs = shikibu_feat.dl_record_hcpe(rec)
                old_scores[i], results_stm[i] = int(sc), float(rs)
        except Exception:
            out[i] = rec
            copied += 1
            continue
        feat_row[i] = len(checks)
        boards += b
        hands += h
        checks.append(c)

    # 2) 合法手の列挙 (--keep-move では丸ごと省く)。
    legal = [None] * n  # レコード番号 → (codes, idxs)。None は「列挙していない」
    if not keep_move:
        for i, rec in enumerate(records):
            if out[i] is not None:
                continue
            codes, idxs = _legal_actions(cb, rec, fmt)
            if not codes:
                # 合法手がない (詰み等) 局面は元のレコードをそのまま残す (従来どおり)
                out[i] = rec
                copied += 1
            else:
                legal[i] = (codes, idxs)

    # 3) 推論する行だけを集めて 55 チャンネルに展開し、推論する。
    infer_rows = [i for i in range(n) if out[i] is None]
    if infer_rows:
        rows = [feat_row[i] for i in infer_rows]
        board_arr = np.frombuffer(bytes(boards), dtype=np.uint8).reshape(-1, 81)
        hand_arr = np.frombuffer(bytes(hands), dtype=np.uint8).reshape(-1, 14)
        check_arr = np.array(checks, dtype=np.uint8)
        bt = torch.from_numpy(board_arr[rows].copy())
        ht = torch.from_numpy(hand_arr[rows].copy())
        ct = torch.from_numpy(check_arr[rows].copy())
        if str(device) != "cpu":
            bt, ht, ct = bt.to(device), ht.to(device), ct.to(device)
        x = _expand_features(bt, ht, ct)
        # --amp は .pt (torch モデル) を GPU で回すときだけ効く。
        # CPU / ONNX / --amp 無しでは従来と全く同じ経路 (バイト一致を保つ)。
        use_amp = amp and str(device).startswith("cuda") \
            and not isinstance(model, OnnxModel)
        amp_ctx = (torch.autocast("cuda", dtype=torch.float16)
                   if use_amp else contextlib.nullcontext())
        with torch.no_grad(), amp_ctx:
            policy_logits, value_prob = model(x)
        policy_logits = policy_logits.float().cpu().numpy()
        value_prob = value_prob.float().cpu().numpy().reshape(-1)

        for j, i in enumerate(infer_rows):
            rec = records[i]
            p = float(min(max(value_prob[j], 1e-7), 1.0 - 1e-7))
            logit = math.log(p / (1.0 - p))
            logit = max(min(logit, LOGIT_CLAMP), -LOGIT_CLAMP)
            score_cp = int(round(logit * scale))
            score_cp = max(min(score_cp, 32767), -32768)

            new = bytearray(rec)
            struct.pack_into('<h', new, 32, score_cp)
            if not keep_move:
                codes, idxs = legal[i]
                idx_arr = np.array(idxs, dtype=np.int64)
                best_pos = int(np.argmax(policy_logits[j][idx_arr]))
                struct.pack_into('<H', new, 34, codes[best_pos])
            out[i] = bytes(new)
            quality.add(old_scores[i], score_cp, results_stm[i])

    return b"".join(out), quality, copied


# ---------------------------------------------------------------------------
# 進捗 (再開) の管理
#
# 出力ファイルごとに <出力名>.progress.json を置く:
#   {"version": 2, "input_size": ..., "format": ..., "total": N, "done": k,
#    "config": {"model": ..., "scale": ..., "keep_move": ...}}
# 不変条件: done=k が記録されている時点で、出力の先頭 k レコード分は確定している。
# 進捗の更新は、出力への書き込みと fsync の後にだけ行う。再開時は:
#   - 出力が k レコードより長い → 進捗の位置まで切り詰める (書きかけの尻尾を捨てる)
#   - 出力が k レコードより短い → 記録と実物が合わないので、そのファイルは最初から
#   - 設定 (モデル・scale・keep-move) や入力サイズが違う → 最初から
# 完了したら進捗ファイルは消す。進捗が無く、出力サイズが入力と一致すれば完了扱い。
# ---------------------------------------------------------------------------
def _sidecar_path(out_path):
    return out_path + ".progress.json"


def _load_sidecar(out_path):
    try:
        with open(_sidecar_path(out_path)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _save_sidecar(out_path, data):
    tmp = _sidecar_path(out_path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, _sidecar_path(out_path))


def _config_fingerprint(model_path, scale, keep_move):
    return {"model": os.path.abspath(model_path) if model_path else None,
            "scale": scale, "keep_move": bool(keep_move)}


# ---------------------------------------------------------------------------
# 完了印 (<出力>.done.json)
#
# 処理が完了した出力ごとに、設定フィンガープリントを書く:
#   {"version": 1, "model": 絶対パス, "scale": 値,
#    "scale_mode": "fixed" | "estimate", "keep_move": bool,
#    "format": "psv" | "hcpe", "total": 総件数,
#    "amp": bool, "network_module": モジュール名}
# (amp / network_module も出力の数値を変えうるので含める。)
# 再実行時: 完了印があり設定が一致すればスキップ、設定が違えば警告して止め
# --force を促す (黙って上書きも黙ってスキップもしない)。
# 完了印が無い既存出力は v2 の従来挙動 (進捗サイドカー／サイズ一致スキップ)。
# ---------------------------------------------------------------------------
def _done_path(out_path):
    return out_path + ".done.json"


def _load_done(out_path):
    """(内容 or None, エラー文字列 or None) を返す。ファイルが無ければ (None, None)。"""
    try:
        with open(_done_path(out_path)) as f:
            return json.load(f), None
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError) as e:
        return None, str(e)


def _save_done(out_path, fingerprint):
    tmp = _done_path(out_path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(fingerprint, f, indent=1, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, _done_path(out_path))


def _check_done(out_path, done_fp, input_size, name):
    """完了印を照合する。一致して出力も揃っていれば "skip"、完了印が無ければ
    (または出力が無く処理すべきなら) None、設定違い等は RuntimeError。"""
    done_data, done_err = _load_done(out_path)
    if done_err is not None:
        raise RuntimeError(
            f"{name}: 完了印 {_done_path(out_path)} を読めません ({done_err})。"
            "再処理するなら --force を付けてください")
    if done_data is None:
        return None
    if done_data != done_fp:
        raise RuntimeError(
            f"{name}: 完了印の設定が今回と違います。黙って上書き／スキップはしません。"
            f"\n  完了印: {done_data}\n  今回:   {done_fp}"
            "\n再処理するなら --force を付けてください")
    if os.path.exists(out_path) and os.path.getsize(out_path) == input_size:
        return "skip"
    if os.path.exists(out_path):
        raise RuntimeError(
            f"{name}: 完了印は一致しますが出力サイズが入力と一致しません "
            f"({os.path.getsize(out_path)} != {input_size})。"
            "再処理するなら --force を付けてください")
    print(f"[done] {name}: 完了印はありますが出力が無いため処理します", flush=True)
    return None


def _done_fingerprint(cfg, fmt, total):
    return {"version": 1,
            "model": os.path.abspath(cfg["model_path"]) if cfg["model_path"] else None,
            "scale": cfg["scale"],
            "scale_mode": cfg.get("scale_mode", "fixed"),
            "keep_move": bool(cfg["keep_move"]),
            "format": fmt, "total": total,
            "amp": bool(cfg.get("amp", False)),
            "network_module": cfg.get("network_module", DEFAULT_NETWORK_MODULE)}


# ---------------------------------------------------------------------------
# 1 ファイル分の付け替え (ストリーミング + 件数単位の再開)
# ---------------------------------------------------------------------------
def relabel_file(in_path, fmt, out_path, cfg):
    """cfg は dict: model, scale, batch, device, keep_move, progress_every,
    force, scale_mode, amp, network_module。

    戻り値は (状態, 処理したレコード数, QualityStats, コピー件数)。
    状態は "done" (今回処理した) か "skip" (完了済みだった)。
    """
    recsize = RECORD_SIZES[fmt]
    input_size = os.path.getsize(in_path)
    if input_size % recsize != 0:
        raise ValueError(f"ファイルサイズ {input_size} がレコード長 {recsize} の倍数でない: {in_path}")
    total = input_size // recsize
    name = os.path.basename(in_path)
    fp_cfg = _config_fingerprint(cfg["model_path"], cfg["scale"], cfg["keep_move"])
    done_fp = _done_fingerprint(cfg, fmt, total)

    if not cfg["force"]:
        if _check_done(out_path, done_fp, input_size, name) == "skip":
            return "skip", total, QualityStats(), 0
    start = 0
    if not cfg["force"]:
        sc = _load_sidecar(out_path)
        if sc is not None:
            if (sc.get("version") == 2 and sc.get("input_size") == input_size
                    and sc.get("format") == fmt and sc.get("config") == fp_cfg
                    and os.path.exists(out_path)):
                start = int(sc.get("done", 0))
                out_size = os.path.getsize(out_path)
                if out_size < start * recsize:
                    print(f"[resume] {name}: 出力が進捗より短いため最初からやり直します",
                          flush=True)
                    start = 0
                elif out_size > start * recsize:
                    with open(out_path, "r+b") as f:
                        f.truncate(start * recsize)
                    print(f"[resume] {name}: 書きかけの尻尾を切り詰めました", flush=True)
                if start:
                    print(f"[resume] {name}: {start}/{total} 件から再開", flush=True)
            else:
                print(f"[resume] {name}: 進捗の条件が合わないため最初から処理します", flush=True)
                start = 0
        elif os.path.exists(out_path) and os.path.getsize(out_path) == input_size:
            return "skip", total, QualityStats(), 0

    # これから (再) 処理するので、古い完了印は先に消す。
    # 途中で落ちても進捗サイドカーで再開でき、古い完了印で誤スキップしない。
    try:
        os.remove(_done_path(out_path))
    except OSError:
        pass
    quality = QualityStats()
    copied = 0
    cb = cshogi.Board()
    read_chunk = 65536  # 1 回に読む件数 (メモリはこの大きさで頭打ち)
    done = start
    next_progress = start + cfg["progress_every"]

    with open(in_path, "rb") as fin, \
            open(out_path, "ab" if start else "wb") as fout:
        fin.seek(start * recsize)
        while done < total:
            want = min(read_chunk, total - done)
            data = fin.read(want * recsize)
            if len(data) < want * recsize:
                raise IOError(f"入力を読み切れませんでした: {in_path}")
            records = [data[i * recsize:(i + 1) * recsize] for i in range(want)]
            for s in range(0, want, cfg["batch"]):
                sub = records[s:s + cfg["batch"]]
                out_bytes, q, cp = process_subbatch(
                    sub, fmt, cfg["model"], cfg["device"], cfg["scale"],
                    cfg["keep_move"], cb, amp=cfg.get("amp", False))
                fout.write(out_bytes)
                quality.merge(q)
                copied += cp
                done += len(sub)
                if done >= next_progress or done == total:
                    fout.flush()
                    os.fsync(fout.fileno())
                    _save_sidecar(out_path, {
                        "version": 2, "input_size": input_size, "format": fmt,
                        "total": total, "done": done, "config": fp_cfg})
                    print(f"[progress] {name}: {done}/{total} "
                          f"({100.0 * done / total:.1f}%)", flush=True)
                    print(f"[quality] {name}: {quality.summary()}", flush=True)
                    next_progress = done + cfg["progress_every"]
        fout.flush()
        os.fsync(fout.fileno())

    if os.path.getsize(out_path) != input_size:
        raise IOError(f"出力サイズが入力と一致しません: {out_path}")
    try:
        os.remove(_sidecar_path(out_path))
    except OSError:
        pass
    _save_done(out_path, done_fp)
    return "done", total, quality, copied


# ---------------------------------------------------------------------------
# マルチプロセス並列処理 (--jobs)。ワーカーごとにモデルを1つ持つ。
# 進捗ファイルはファイルごとに分かれているので、ワーカー同士で競合しない。
# ---------------------------------------------------------------------------
_W = {}


def _worker_init(model_path, dainagon_dir, device, seed, scale, batch,
                 keep_move, progress_every, force, threads,
                 amp=False, network_module=DEFAULT_NETWORK_MODULE,
                 scale_mode="fixed"):
    torch.set_num_threads(threads)
    _W["cfg"] = {"model": load_model(model_path, dainagon_dir, device, seed,
                                     network_module),
                 "model_path": model_path, "scale": scale, "batch": batch,
                 "device": device, "keep_move": keep_move,
                 "progress_every": progress_every, "force": force,
                 "amp": amp, "network_module": network_module,
                 "scale_mode": scale_mode}


def _worker_process(task):
    in_path, fmt, out_path = task
    cfg = dict(_W["cfg"])
    state, n, quality, copied = relabel_file(in_path, fmt, out_path, cfg)
    return os.path.basename(in_path), state, n, quality, copied


def main():
    ap = argparse.ArgumentParser(description="Dainagon 教師データ付け替えツール (PSV / hcpe)")
    ap.add_argument("--input", required=True,
                    help="psv / hcpe ファイル、またはそれらを含むディレクトリ")
    ap.add_argument("--output", required=True, help="出力ディレクトリ")
    ap.add_argument("--model", default=None,
                    help="チェックポイント (.pt の state_dict、または exportonnx.py で書き出した .onnx) のパス。省略時はランダム初期化（検証専用）")
    ap.add_argument("--scale", type=float, default=600.0, help="勝率→評価値変換の Scale (既定 600)")
    ap.add_argument("--batch", type=int, default=256,
                    help="推論バッチサイズ (GPU では 1024〜4096 くらいが目安)")
    ap.add_argument("--device", default="cpu", help="cpu / cuda")
    ap.add_argument("--dainagon-dir", default=None,
                    help="Dainagon リポジトリのルート (.pt の読み込みに使うネットワーク定義の import 元。.pt のとき必須、ONNX では不要)")
    ap.add_argument("--seed", type=int, default=0, help="ランダム初期化時のシード")
    ap.add_argument("--force", action="store_true", help="処理済み・途中まで処理したファイルも最初から処理する")
    ap.add_argument("--jobs", type=int, default=1,
                    help="ファイル単位の並列プロセス数 (既定 1 = 従来動作)")
    ap.add_argument("--estimate-scale", action="store_true",
                    help="入力データの既存評価値と対局結果から Scale を推定して使う (--scale より優先)")
    ap.add_argument("--scale-sample", type=int, default=20000,
                    help="--estimate-scale で推定に使う最大レコード数 (既定 20000)")
    ap.add_argument("--keep-move", action="store_true",
                    help="指し手は元のまま残し、評価値だけ付け替える (合法手の列挙を省くので速い)")
    ap.add_argument("--amp", action="store_true",
                    help=".pt 推論を torch.autocast(cuda, float16) で包む "
                         "(GPU のときだけ有効。CPU / ONNX では効果なし)")
    ap.add_argument("--network-module", default=DEFAULT_NETWORK_MODULE,
                    help=".pt 読み込み時のネットワーク定義モジュール "
                         f"(既定 {DEFAULT_NETWORK_MODULE}。--dainagon-dir/train 配下から import)")
    ap.add_argument("--progress-every", type=int, default=1000000,
                    help="進捗を記録して再開可能にする間隔と、品質ログの間隔 (レコード数。既定 1000000)")
    args = ap.parse_args()

    if shikibu_feat is None:
        print(f"[error] shikibu_feat / shikibu.dl_features を import できません: {_IMPORT_ERROR}")
        print("[error] Shikibu の venv (shikibu_feat をビルド済みの環境) で実行してください")
        return 1
    if args.progress_every < 1:
        print("[error] --progress-every は 1 以上にしてください")
        return 1
    is_onnx = bool(args.model) and args.model.endswith(".onnx")
    if not is_onnx and not args.dainagon_dir:
        print("[error] --dainagon-dir が必要です (.pt の読み込みには Dainagon の"
              "ネットワーク定義を使うため。ONNX なら不要)")
        return 1
    if is_onnx and args.network_module != DEFAULT_NETWORK_MODULE:
        print("[run] --network-module は ONNX では使われません (無視します)")
    if args.amp and (is_onnx or not str(args.device).startswith("cuda")):
        print("[run] --amp は .pt を GPU (cuda) で回すときだけ有効です。"
              "今回の構成では効果はありません")
    if not is_onnx:
        # 不正なモジュールは処理を始める前に分かりやすく止める
        try:
            _import_network_class(args.dainagon_dir, args.network_module)
        except ValueError as e:
            print(f"[error] {e}")
            return 1

    try:
        files = collect_files(args.input)
    except ValueError as e:
        print(f"[error] {e}")
        return 1
    if not files:
        print("[error] 入力ファイルが見つかりません:", args.input)
        return 1

    scale = args.scale
    scale_mode = "estimate" if args.estimate_scale else "fixed"
    if args.estimate_scale:
        scale, n_sample = estimate_scale_for_input(files, args.scale_sample)
        print(f"[scale] 入力データから推定: scale={scale:.1f} "
              f"(サンプル {n_sample} レコード, --scale {args.scale} は不使用)")

    os.makedirs(args.output, exist_ok=True)
    print("[run] 特徴量: shikibu_feat.dl_record / dl_record_hcpe + shikibu.dl_features.expand"
          " (Shikibu 本体の高速経路)")
    print("[run] 合法手の列挙: cshogi (shikibu_feat に合法手生成が無いため)"
          + (" / --keep-move のため列挙しません" if args.keep_move else ""))
    print(f"[run] scale={scale} ({scale_mode}) batch={args.batch} device={args.device} "
          f"jobs={args.jobs} keep_move={args.keep_move} amp={args.amp} "
          f"network_module={args.network_module} "
          f"progress_every={args.progress_every} files={len(files)}")

    total = 0
    total_copied = 0
    all_quality = QualityStats()
    t0 = time.time()

    def record_result(name, state, n, quality, copied, dt):
        nonlocal total, total_copied
        total += n
        total_copied += copied
        all_quality.merge(quality)
        tag = "skip" if state == "skip" else "done"
        extra = f", copied {copied}" if copied else ""
        print(f"[{tag}] {name}: {n} records ({dt:.1f}s{extra})", flush=True)

    tasks = [(fp, fmt, os.path.join(args.output, os.path.basename(fp)))
             for fp, fmt in files]
    if not args.force:
        # 完了印の設定違いは、どのファイルも処理し始める前に止める
        # (--jobs でも一部だけ進んでしまわないように)。
        fp_base = {"model_path": args.model, "scale": scale,
                   "scale_mode": scale_mode, "keep_move": args.keep_move,
                   "amp": args.amp, "network_module": args.network_module}
        try:
            for fp, fmt, out_path in tasks:
                input_size = os.path.getsize(fp)
                _check_done(out_path,
                            _done_fingerprint(fp_base, fmt,
                                              input_size // RECORD_SIZES[fmt]),
                            input_size, os.path.basename(fp))
        except RuntimeError as e:
            print(f"[error] {e}")
            return 1
    if args.jobs >= 2 and len(tasks) >= 2:
        threads = max(1, (os.cpu_count() or 1) // args.jobs)
        ctx = mp.get_context("fork")
        try:
            with ctx.Pool(processes=args.jobs, initializer=_worker_init,
                          initargs=(args.model, args.dainagon_dir, args.device,
                                    args.seed, scale, args.batch, args.keep_move,
                                    args.progress_every, args.force, threads,
                                    args.amp, args.network_module,
                                    scale_mode)) as pool:
                for name, state, n, quality, copied in pool.imap_unordered(_worker_process, tasks):
                    record_result(name, state, n, quality, copied, time.time() - t0)
        except RuntimeError as e:
            print(f"[error] {e}")
            return 1
    elif tasks:
        torch.set_num_threads(os.cpu_count() or 1)
        try:
            model = load_model(args.model, args.dainagon_dir, args.device,
                               args.seed, args.network_module)
            cfg = {"model": model, "model_path": args.model, "scale": scale,
                   "batch": args.batch, "device": args.device,
                   "keep_move": args.keep_move,
                   "progress_every": args.progress_every, "force": args.force,
                   "amp": args.amp, "network_module": args.network_module,
                   "scale_mode": scale_mode}
            for fp, fmt, out_path in tasks:
                t1 = time.time()
                state, n, quality, copied = relabel_file(fp, fmt, out_path, cfg)
                record_result(os.path.basename(fp), state, n, quality, copied,
                              time.time() - t1)
        except (RuntimeError, ValueError) as e:
            print(f"[error] {e}")
            return 1

    elapsed = time.time() - t0
    rate = f", {total / elapsed:.0f} records/s" if elapsed > 0 and total else ""
    copied_note = f", copied {total_copied}" if total_copied else ""
    print(f"[finish] total {total} records, {elapsed:.1f}s{rate}{copied_note}")
    if all_quality.n:
        print(f"[quality] total: {all_quality.summary()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
