"""学習器の共通部品（train.py と train_dl.py の両方から使う足場）。

設定の読み込み・数値の検査・引数の解釈・main の枠（SIGTERM の扱い、設定やデータの
エラーを 1 で返す、ロックの解放）と、乱数・デバイス・進捗表示などの小さな部品を置く。
学習の中身（損失・ネットワーク・評価）は、ここには置かない（train / train_dl 側）。
"""
import argparse
import hashlib
import json
import math
import os
import random
import signal
import sys
import time
import tomllib

import numpy as np
import torch

PSV_BYTES = 40
SCALE_BLOCK = 10_000  # eval_scale の推定に使う局面を取り出す連続ブロックの長さ（局面数）


# ---------- 設定 ----------

def load_config(path, defaults):
    """設定ファイル（TOML）を読み、defaults と重ねて返す。知らないセクション・キーは止める。"""
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    unknown = set(raw) - set(defaults)
    if unknown:
        raise ValueError(f"未知のセクション: {sorted(unknown)}")
    cfg = {}
    for sec, sec_defaults in defaults.items():
        extra = set(raw.get(sec, {})) - set(sec_defaults)
        if extra:
            raise ValueError(f"[{sec}] に未知のキー: {sorted(extra)}")
        cfg[sec] = {**sec_defaults, **raw.get(sec, {})}
    return cfg


def check_num(section, key, minimum, label=None):
    """section[key] が minimum 以上の数でなければ止める。label はメッセージに出す名前（省略時は key）。"""
    v = section[key]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < minimum:
        raise ValueError(f"{key if label is None else label} は {minimum} 以上の数: {v!r}")


PLACEHOLDER_KEYS = [("data", "train_paths"), ("data", "train_glob"), ("data", "val_path"),
                    ("data", "cache_dir"), ("output", "out_dir")]


def check_placeholders(cfg, keys=None):
    """パスに "<…>" の目印が残っていたら、ひな形のまま使おうとしているので止める（何も書かない）。
    keys を省略したら PLACEHOLDER_KEYS（NNUE の学習器の従来の検査）。"""
    found = []
    for sec, key in (PLACEHOLDER_KEYS if keys is None else keys):
        v = cfg[sec][key]
        for s in (v if isinstance(v, list) else [v]):
            if isinstance(s, str) and "<" in s and ">" in s:
                found.append(f"{sec}.{key} = {s}")
    if found:
        raise ValueError("設定のひな形のまま（<…> の目印が残っている）です。自分の環境に合わせて書き換えてから使ってください: "
                         + "; ".join(found))


def is_dl_config(path):
    """設定の model.network が dl_ で始まるか（大文字・小文字を問わない）。読めないときは False
    （そのときは NNUE の学習器に任せ、そちらの検査でエラーを出す）。
    学習の入口（python -m shikibu train・python -m shikibu.train）と、監視ツール（tools/shk_monitor.py）が
    同じこの関数で NNUE と DL を振り分ける。"""
    try:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        name = raw["model"]["network"]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return isinstance(name, str) and name.strip().lower().startswith("dl_")


def eval_scale_setting(v):
    """設定の eval_scale を解釈する。"auto" なら None、数値なら float。"""
    if v == "auto":
        return None
    if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
        return float(v)
    raise ValueError(f'eval_scale は "auto" か正の数: {v!r}')


def epoch_perm(n, seed, epoch):
    """周回ごとのファイルの並べ方（0〜n−1 の順列）。seed + 周回番号 で決まる。"""
    perm = list(range(n))
    random.Random(seed + epoch).shuffle(perm)
    return perm


# ---------- 部品 ----------

CHECKPOINT_NAME = "checkpoint.pt"


def checkpoint_path(out_dir):
    return os.path.join(out_dir, CHECKPOINT_NAME)


def open_checkpoint(path, resume, required=()):
    """再開の判断と checkpoint の読み込み（NNUE・DL 共通）。

    - checkpoint があって --resume が無ければ、上書きしないために止める（FileExistsError）
    - --resume があって checkpoint が無ければ、知らせて最初から（None を返す）
    - 読めない・required のキーが欠けている checkpoint は、トレースバックではなく理由を出して止める（RuntimeError）
    返り値：読んだ dict か None（最初から）。
    """
    if not os.path.exists(path):
        if resume:
            print("checkpoint.pt が無いので最初から学習します", file=sys.stderr)
        return None
    if not resume:
        raise FileExistsError(f"{path} がある。続けるなら --resume を付ける（上書きはしない）")
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:  # 書きかけ・壊れたファイル。種類を問わず、学習を始める前に止める
        raise RuntimeError(f"{path} を読めない（壊れている可能性がある）: {type(e).__name__}: {e}") from e
    if not isinstance(ck, dict):
        raise RuntimeError(f"{path} の中身が checkpoint の形ではない")
    missing = [k for k in required if k not in ck]
    if missing:
        raise RuntimeError(f"{path} に必要な項目が無い（壊れているか、別の学習器のもの）: {missing}")
    return ck


def save_checkpoint(path, state):
    """checkpoint を書く。一時ファイルに書いてから改名するので、途中で切れても古い checkpoint が残る。
    返り値：かかった秒数。"""
    tmp = path + ".tmp"
    t0 = time.monotonic()
    torch.save(state, tmp)
    os.replace(tmp, path)
    return time.monotonic() - t0


# ---------- 再開のときのデータの確かめ（NNUE・DL 共通）----------

def data_fingerprint(paths):
    """再開のときに同じデータかを確かめる印：ファイルの名前（パスの最後）と大きさ（バイト）を、設定の並びで。
    Drive の再同期で変わりうる更新時刻と、置き場所（パス全体）は使わない。"""
    return [[os.path.basename(p), os.path.getsize(p)] for p in paths]


def check_resume_data(saved, current, enabled, what="学習データ"):
    """checkpoint に書いた印（saved）と今のデータの印（current）を比べ、違えば理由を書いて止める。
    saved が無い（前の版の checkpoint）か、enabled が False（data.resume_data_check = false）なら確かめない。"""
    if not enabled or saved is None or [list(x) for x in saved] == [list(x) for x in current]:
        return
    old = {n: s for n, s in saved}
    new = {n: s for n, s in current}
    diffs = [f"無くなった {n}" for n in old if n not in new]
    diffs += [f"増えた {n}" for n in new if n not in old]
    diffs += [f"大きさが違う {n}（{old[n]} → {new[n]} バイト）" for n in old if n in new and old[n] != new[n]]
    if not diffs:
        diffs = ["ファイルの並びが違う"]
    more = f" ほか {len(diffs) - 3} 件" if len(diffs) > 3 else ""
    raise ValueError(f"{what}が、checkpoint を作ったときと違う（{'、'.join(diffs[:3])}{more}）。"
                     "同じデータに戻して再開するか、別の out_dir で新しく始める。"
                     "違うと分かったうえで、読み込み位置から続けるなら data.resume_data_check = false")


# ---------- 開始前の確認の結果の保存（data.check_cache。NNUE・DL 共通）----------

CHECK_CACHE_NAME = "shikibu_check_cache.json"  # データのフォルダに置く（*.psv には当たらない名前）
CHECK_CACHE_KEEP = 8


def check_key(paths, d, t):
    """確認の結果の鍵：ファイルの名前・大きさ・更新時刻と、確認の設定。どれかが変われば作り直す（M9）。"""
    sig = {"v": 1,
           "files": [[os.path.realpath(p), os.path.getsize(p), os.stat(p).st_mtime_ns] for p in paths],
           "mode": d["check_mode"], "probe_records": d["probe_records"], "probe_files": d["probe_files"],
           "scale_sample": t["scale_sample"], "seed": t["seed"]}
    return hashlib.sha256(json.dumps(sig, sort_keys=True).encode("utf-8")).hexdigest()


def check_cache_path(paths):
    return os.path.join(os.path.dirname(os.path.realpath(paths[0])), CHECK_CACHE_NAME)


def read_check_cache(path):
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}  # 無い・壊れている・読めないときは、無かったものとして作り直す


def write_check_cache(path, key, entry):
    """確認の結果を書く（一時ファイル→改名）。書けなくても学習は続ける。"""
    data = read_check_cache(path)
    data.pop(key, None)
    data[key] = entry
    while len(data) > CHECK_CACHE_KEEP:
        data.pop(next(iter(data)))
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, path)
        return True
    except OSError as e:
        print(f"確認の結果を保存できなかった（学習は続ける）: {e}", file=sys.stderr, flush=True)
        return False


def sample_scale_positions(paths, limit, seed, out_path):
    """勝敗の確認と eval_scale の推定に使う局面を取り出す（§S4）。

    全ファイルから、ファイルの大きさに比例した数の「ランダムな位置の連続ブロック」を取る。
    局面数が limit 以下なら全部使う（ファイルをそのまま渡す）。
    返り値：(使うファイルのリスト, 局面数)。抜き出したときは out_path に書く。
    """
    sizes = [os.path.getsize(p) // PSV_BYTES for p in paths]
    total = sum(sizes)
    if total <= limit:
        return list(paths), total
    rng = np.random.default_rng(seed)
    count = 0
    with open(out_path, "wb") as out:
        for p, n in zip(paths, sizes):
            quota = limit * n // total
            if quota == 0:
                continue
            nb = -(-quota // SCALE_BLOCK)  # ブロック数（切り上げ）
            lens = [quota // nb] * nb
            lens[-1] += quota - sum(lens)
            with open(p, "rb") as f:
                for ln in lens:
                    start = int(rng.integers(0, n - ln + 1))
                    f.seek(start * PSV_BYTES)
                    out.write(f.read(ln * PSV_BYTES))
                    count += ln
    return [out_path], count


class EpochReader:
    """1 組の学習ファイルを、周回しながら読む（NNUE・DL 共通）。

    - 周回 e のファイルの順番は epoch_perm(ファイル数, perm_seed(e), e)。1 周読み終えたら、次の周回の順番で
      ローダーを作り直す（今の checkpoint の file_perm・epoch・loader_state と同じ決め方）
    - make(順番に並べたパス, 周回, 再開位置) が BatchLoader を作る（組ごとのバッチの大きさ・シャッフル・キャッシュなど）
    - 閉じたローダーで飛ばしたレコードの数を足していく（skipped）
    - ローダーを作り直すたびに on_open() を呼ぶ（キャッシュの記録の読み位置を 0 に戻すため）
    - position() は「最後に返したバッチの直後」の読み位置。学習器は、そのバッチを学習し終えてから checkpoint に書く
    """

    def __init__(self, paths, make, perm_seed, epoch=0, perm=None, state=None, on_open=None):
        self.paths = list(paths)
        self.make = make
        self.perm_seed = perm_seed
        self.on_open = on_open
        self.loader = None
        self.bad_closed = 0
        if perm is None:
            perm = epoch_perm(len(self.paths), perm_seed(epoch), epoch)
        self.open(epoch, perm, state)

    def open(self, epoch, perm, state=None):
        if self.loader is not None:
            self.bad_closed += self.loader.skipped()  # 閉じるローダーで飛ばした数を残す（M8.1）
        self.loader = None  # 前のローダーを止めてからでないと、キャッシュ先を作り直せない
        self.epoch, self.perm = epoch, list(perm)
        self.loader = self.make([self.paths[j] for j in self.perm], epoch, state)
        if self.on_open is not None:
            self.on_open()

    def next(self):
        """次のバッチ。1 周終わったら次の周回へ進む。次の周回でも 1 つも読めなければ None。"""
        b = next(self.loader, None)
        if b is None:
            e = self.epoch + 1
            self.open(e, epoch_perm(len(self.paths), self.perm_seed(e), e))
            b = next(self.loader, None)
        return b

    def position(self):
        return {"epoch": self.epoch, "perm": list(self.perm), "loader_state": dict(self.loader.state())}

    def skipped(self):
        return self.bad_closed + (self.loader.skipped() if self.loader is not None else 0)

    def close(self):
        if self.loader is not None:
            self.bad_closed += self.loader.skipped()
        self.loader = None


def pick_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def rng_state():
    st = {"torch": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def restore_rng(st):
    torch.set_rng_state(st["torch"])
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def lr_factor(step, warmup_steps, total_steps, min_lr_ratio):
    """ウォームアップ＋コサイン減衰の倍率。step は 0 始まりの更新回数。"""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    p = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))


def step_timing(wait_sec, interval_sec, device):
    """train 行に足す、時間の内訳（どこが律速かの目安）。

    data_wait_sec：直前の train 行から、学習の主スレッドがローダー（次のバッチ）を待った秒数
    data_wait_frac：その割合（0〜1）。大きいほど、GPU（または CPU の計算）がデータを待っている。小さければ計算が律速
    gpu_mem_gb：CUDA のとき、これまでの GPU メモリの最大の使用量（GB）
    """
    row = {"data_wait_sec": round(wait_sec, 4),
           "data_wait_frac": round(min(1.0, wait_sec / interval_sec), 4) if interval_sec > 0 else None}
    if device.type == "cuda":
        row["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 3)
    return row


def fmt_sec(s):
    """残り秒数を「1時間02分」「2分05秒」の形にする。不明なら「--」。"""
    if s is None:
        return "--"
    h, rem = divmod(int(s), 3600)
    m, sec = divmod(rem, 60)
    return f"{h}時間{m:02d}分" if h else f"{m}分{sec:02d}秒"


class Status:
    """out_dir/status.json に、今の段階と進み具合を書く（一時ファイル→改名）。監視ツールが読む。"""

    def __init__(self, out_dir):
        self.path = os.path.join(out_dir, "status.json")
        self.phase = None
        self.history = []
        self.step, self.max_steps, self.eta_sec = 0, 0, None

    def enter(self, name, log=None):
        self.phase = name
        self.history.append(name)
        if log is not None:
            log.write({"type": "phase", "name": name})
        self.write()

    def progress(self, step, max_steps, eta_sec):
        self.step, self.max_steps, self.eta_sec = step, max_steps, eta_sec
        self.write()

    def write(self):
        data = {"phase": self.phase, "history": self.history, "step": self.step, "max_steps": self.max_steps,
                "progress": self.step / self.max_steps if self.max_steps else 0.0,
                "eta_sec": self.eta_sec, "updated": time.time()}
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, self.path)


class JsonlLog:
    """log.jsonl を 1 行ずつ書く。どの行にも "type" と "kind"（同じ値）を入れる（NNUE・DL で同じ形）。"""

    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")

    def write(self, rec):
        if "type" in rec and "kind" not in rec:
            rec = {**rec, "kind": rec["type"]}
        self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.f.flush()

    def close(self):
        self.f.close()


# ---------- 学習を回す枠（NNUE・DL 共通）----------

class TrainLoop:
    """学習を回す枠。NNUE（train.Trainer）と DL（train_dl.DLTrainer）が継ぎ、次だけを持つ：

    - _first_fetch()：最初のバッチを読む（シャッフルバッファの充填）。(x, ev, meta) を返す
    - _fetch()：次のバッチを読み、device へ送り始める。(x, ev, meta) を返す
    - _train_step(x, ev, meta)：1 ステップ学習し、損失などを返す（_train_fields に渡す）
    - _train_fields(out)：train 行に足す項目（loss・lr など）
    - _startup_fields()：startup 行の項目
    - _validate()：検証して val 行を書く
    - save(reason)：checkpoint を書く
    - _close_readers()：ローダーを閉じる
    - cur_epoch：train 行・end 行に書く周回（学習済みの位置の周回）
    - FINAL_VALIDATE：学習の終わりにも検証するかの既定（設定の train.val_at_end があれば、そちら）

    枠が持つもの：先読み（次のバッチを、今のステップを積む前に読む）、train 行（時間の内訳を含む）、
    画面の進捗と status.json、定期の検証、定期の保存（save_every_steps・save_every_minutes）、
    止め方（max_steps・max_minutes）、終わりの保存と end 行。
    """

    FINAL_VALIDATE = False

    def _emit(self, rec):
        """log.jsonl に 1 行を書く。rec は "type" を持つ。"""
        self.log.write(rec)

    def _eta(self, now):
        """残り秒数の見込み。この実行の train 段階の平均速度から求める（0 以上）。"""
        done = self.step - self.step_train0
        if done <= 0:
            return None
        return max(0.0, (self.t["max_steps"] - self.step) * (now - self.t_train0) / done)

    def _progress_due(self, now):
        pe = self.t["progress_every_sec"]
        if pe > 0:
            return now - self.last_print >= pe
        return self.step % self.t["log_every_steps"] == 0

    def _report(self, now):
        """画面に進捗を1行出し、status.json を書く。"""
        t = self.t
        eta = self._eta(now)
        pps = self.pos_since_print / max(now - self.last_print, 1e-9)
        pct = 100.0 * self.step / t["max_steps"]
        print(f"[{pct:5.1f}%] step {self.step:,} / {t['max_steps']:,}  残り {fmt_sec(eta)}  {pps / 1e4:.1f}万局面/秒",
              flush=True)
        self.status.progress(self.step, t["max_steps"], eta)
        self.last_print, self.pos_since_print, self.printed_step = now, 0, self.step

    def _time_up(self):
        mm = float(self.t.get("max_minutes", 0) or 0)
        return mm > 0 and time.monotonic() - self.t0 >= mm * 60.0

    def _save_due(self):
        """定期の保存の時。save_every_steps・save_every_minutes とも、0 なら その決め方では保存しない
        （以前は save_every_minutes = 0 が「毎ステップ保存」になっていた）。終わりの保存は、どちらでも行う。"""
        se = self.t.get("save_every_steps", 0) or 0
        sm = float(self.t["save_every_minutes"])
        by_steps = se > 0 and self.step % se == 0
        by_time = sm > 0 and time.monotonic() - self.last_save >= sm * 60.0
        return by_steps or by_time

    def run(self):
        t = self.t
        t_fill = time.monotonic()
        self.pending = self._first_fetch()
        self.timing["first_batch"] = time.monotonic() - t_fill
        self._emit({"type": "startup", "seconds": {k: round(v, 3) for k, v in self.timing.items()},
                    **self._startup_fields()})
        self.status.enter("train", self.log)
        self.t_train0, self.step_train0 = time.monotonic(), self.step
        # 時間の内訳は train 段階から数える（シャッフルバッファの充填は startup 行の first_batch にある）
        self.wait_sec, self.last_log = 0.0, self.t_train0
        self.last_print, self.printed_step = self.t_train0, None
        while self.step < t["max_steps"] and not self._time_up():
            cur, self.pending = self.pending, None
            if self.step + 1 < t["max_steps"]:
                # 次のバッチを、今のステップの計算を積む前に読んで送り始める（読み込みと計算を重ねる）
                self.pending = self._fetch()
            out = self._train_step(*cur)
            now = time.monotonic()
            if self.step % t["log_every_steps"] == 0:
                self._emit({
                    "type": "train", "step": self.step, "epoch": self.cur_epoch, **self._train_fields(out),
                    "bad_records": self.bad_records, "progress": self.step / t["max_steps"],
                    "eta_sec": self._eta(now),
                    "positions_per_sec": self.pos_since_log / max(now - self.last_log, 1e-9),
                    "elapsed_sec": now - self.t0,
                    **step_timing(self.wait_sec, now - self.last_log, self.device),
                })
                self.last_log, self.pos_since_log, self.wait_sec = now, 0, 0.0
            if self._progress_due(now):
                self._report(now)
            if self.val is not None and t["val_every_steps"] > 0 and self.step % t["val_every_steps"] == 0:
                self._validate()
            if self._save_due():
                self.save("periodic")
        if self.printed_step != self.step:
            self._report(time.monotonic())
        if self.t.get("val_at_end", self.FINAL_VALIDATE) and self.val is not None and (
                t["val_every_steps"] == 0 or self.step % t["val_every_steps"] != 0):
            self._validate()
        if self.saved_step != self.step:
            self.save("final")
        self._emit({"type": "end", "step": self.step, "epoch": self.cur_epoch,
                    "elapsed_sec": time.monotonic() - self.t0,
                    "stopped_by": "max_steps" if self.step >= t["max_steps"] else "max_minutes"})
        self.log.close()
        self._close_readers()
        self.status.progress(self.step, t["max_steps"], 0.0)
        self.status.enter("done")


# ---------- main の枠 ----------

def make_parser(prog, force_unlock_help):
    """学習器の共通の引数（--config・--resume・--force-unlock・--quick）の解釈器を作る。"""
    p = argparse.ArgumentParser(prog=prog)
    p.add_argument("--config", required=True, help="設定ファイル（TOML）")
    p.add_argument("--resume", action="store_true", help="checkpoint.pt から続ける")
    p.add_argument("--force-unlock", action="store_true", help=force_unlock_help)
    p.add_argument("--quick", action="store_true",
                   help="お試し：短い学習で動くことを確かめる（出力は <out_dir>/quick。設定ファイルは書き換えない）")
    return p


# ---------- 自動の値とお試し ----------

def auto_threads():
    """num_threads = 0 のときのスレッド数：論理コア数 − 1（主スレッドの分を残す。最低 1）。"""
    return max(1, (os.cpu_count() or 2) - 1)


def resolve_auto(cfg, config_path):
    """設定の「自動」の値を、実際の値に置き換える（cfg をその場で書き換えて返す）。

    - output.out_dir が空なら、設定ファイルのあるフォルダ（設定ファイルを出力フォルダに置く使い方）
    - data.num_threads が 0 なら、論理コア数 − 1
    置き換えた後の値が log.jsonl の start 行と checkpoint の config に残る。
    """
    o, d = cfg["output"], cfg["data"]
    if not o["out_dir"]:
        o["out_dir"] = os.path.dirname(os.path.abspath(config_path))
    if d["num_threads"] == 0:
        d["num_threads"] = auto_threads()
    return cfg


def apply_quick(cfg, overrides):
    """お試し（--quick）の上書き。overrides は {"train.max_steps": 5000, …}。
    shuffle_buffer は小さくするだけ（元が小さければそのまま）。出力は <out_dir>/quick に分ける。"""
    for k, v in overrides.items():
        sec, _, key = k.partition(".")
        if key == "shuffle_buffer":
            v = min(cfg[sec][key], v)
        cfg[sec][key] = v
    cfg["output"]["out_dir"] = os.path.join(cfg["output"]["out_dir"], "quick")
    return cfg


def _on_term(signum, frame):
    raise SystemExit(128 + signum)  # 後始末（ロックの解放）を通すため、例外として抜ける


class MainContext:
    """run_guarded の本体が、作った Status とロックを入れる場所。"""

    def __init__(self):
        self.status = None
        self.lock = None


def run_guarded(body):
    """学習器 main の共通の枠。本体は body(ctx) に書く。

    - SIGTERM を SystemExit に変え、後始末（ロックの解放）を通す。
    - 設定やデータの問題（ValueError・RuntimeError・FileExistsError）は、内容を表示して 1 で終わる。
      段階に入っていたら status.json を error にする。
    - 最後に、ctx.lock があれば解放する。
    - body の返り値が None でなければ、それをそのまま返す（DL の学習器への振り分け用）。
    """
    signal.signal(signal.SIGTERM, _on_term)
    ctx = MainContext()
    try:
        result = body(ctx)
    except (ValueError, RuntimeError, FileExistsError) as e:
        # 設定やデータの問題は、学習を始める前に分かるものだけ。エラーの内容を表示して 1 で終わる。
        if ctx.status is not None and ctx.status.history:  # 段階に入っていたら status.json を error にする
            ctx.status.enter("error")
        print(f"エラー: {e}", file=sys.stderr)
        return 1
    finally:
        if ctx.lock is not None:
            ctx.lock.release()
    return 0 if result is None else result
