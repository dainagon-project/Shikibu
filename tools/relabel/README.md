# Dainagon 教師データ付け替えツール

hcpe 教師データの各局面について Dainagon (ChunagonNetV3) に推論させ、
**評価値 (score_cp) と指し手 (move16) を Dainagon の出力で付け替えた**
新しい hcpe を書き出すツール。付け替えた教師データは Shikibu の学習に使う想定。

設計の正は同じディレクトリの `DESIGN.md`（設計メモ）。本ツールはその実装。
Shikibu のデータローダーが読み込む hcpe を作る前処理として、Shikibu リポジトリの
`tools/relabel/` に置く。推論側の特徴量・ネットワーク定義は Dainagon リポジトリから
借りる（`--dainagon-dir`）。

> ⚠️ **本番の付け替えには実チェックポイントが必要です。**
> 開発環境の Dainagon / Shikibu 両 clone 内には重みファイル (.pt 等) が存在しないため、
> 本ツールの検証はランダム初期化のダミー重みで行った。
> ダミー出力の評価値・指し手に棋力上の意味はない。

## ファイル

| ファイル | 内容 |
|---|---|
| `relabel.py` | 本体 |
| `make_test_hcpe.py` | スモークテスト用 hcpe 生成（ランダム対局） |
| `verify_relabel.py` | 出力検証 (a) サイズ一致 (b) コピー領域無変更 (c) 再パース (d) 合法手 |

## セットアップ

venv を作って依存を入れる（torch は使う環境に合わせて CPU / CUDA / ROCm 版を選ぶ）:

```bash
python3 -m venv .venv
.venv/bin/pip install numpy cshogi
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
# ONNX を使う場合のみ: .venv/bin/pip install onnxruntime
```

検証時のバージョン: torch 2.15.0+cpu / numpy 1.26.4 / Python 3.12.3。

## 使い方

```bash
python relabel.py \
  --input <hcpeファイル or *.hcpe のあるディレクトリ> \
  --output <出力ディレクトリ> \
  --model <checkpoint.pt> \
  --dainagon-dir <Dainagon リポジトリのルート> \
  --scale 600 --batch 256 --device cpu --jobs 4
```

- `--model`: ChunagonNetV3 の state_dict（または `state_dict` / `model` /
  `model_state_dict` キーを含む dict）。Dainagon の `exportonnx.py` で書き出した
  `.onnx` も指定でき、その場合は onnxruntime で推論する（入出力形式は
  input [B, 55, 9, 9] / policy / value、value は sigmoid 済みの勝率）。
  `--fp16` で書き出したモデル（入力が float16）にも対応する。
  **省略するとランダム初期化で動く（検証専用）**。
- `--scale`: 勝率→評価値変換の係数。`score_cp = logit(勝率) × scale`。
  既定 600 は Dainagon 学習時 (`train.py`) の定数と一致。ネットワークを
  変えたら合わせて変えること。
- `--estimate-scale`: 入力 hcpe の既存評価値と対局結果から評価値スケールを
  推定し、`--scale` の代わりに使う。推定方法は Shikibu の
  `estimate_eval_scale` と同一（|score| ≥ 30000 を除き、
  BCE(sigmoid(score / S), 手番側の勝敗) を S について黄金分割探索）。
  入力教師データのスケールに出力を揃えたいときに使う。
  サンプル数は `--scale-sample`（既定 20000 レコード）。
- `--jobs N`: ファイル単位のマルチプロセス並列処理（既定 1）。
  各ファイルの出力は単一プロセス時とバイト単位で一致する（検証済み）。
  この VM (4 vCPU) では 1920 レコードで 117.5 秒 → 66.1 秒（約 1.8 倍）。
- `--dainagon-dir`: Dainagon リポジトリのルート（features / network の import 元）。**必須**。
- **再開可能**: 出力先の `relabel_progress.json` に処理済みファイルを記録し、
  再実行時はスキップする。VM が途中で置き換わってもファイル単位で再開できる。
  強制再処理は `--force`。
- 出力は一時ファイルに書いてから rename するので、中断しても壊れた
  hcpe が残らない。

## 仕様（設計メモ準拠＋ Harumichi 2026-12-09 決定）

- hcpe レコード 38 バイト: 0–31（局面）と 36–37（結果・未確認バイト）は
  無変更コピー、32–33（評価値 int16 LE）と 34–35（move16）だけ差し替え。
- **SCORE_CUTLINE 無効**: |評価値| の大きい局面も含め全レコードを残す。
- 推論は `model.eval()`（価値は sigmoid 勝率）。勝率は logit に戻し、
  学習側と同じく ±50 でクランプしてから × Scale、int16 範囲に収める。
- 方策は **argmax の単一手のみ**。2187 次元の逆変換は一意でないため、
  合法手を列挙 → `usi_to_action` でインデックス化 → 合法手の範囲内だけで
  argmax を取る（`train.py` の方式をそのまま移植）。
- 後手番は学習時と同様に指し手を 180 度回転してからインデックス化する
  （回転し忘れると後手の指し手が全部ずれる）。
- 合法手のない局面（詰み等）は元のレコードをそのまま残す。
- 指し手の書き出しは `cshogi.move16()` で 16 ビット化する
  （cshogi の内部 move 表現はそのままでは u16 に収まらない）。

## 検証結果（2026-12-09、ダミー重み）

生成した小規模 hcpe（ランダム対局 720 レコード、先手・後手各 360）で実施:

| 経路 | 結果 |
|---|---|
| ランダム初期化（`--model` 省略） | (a)–(d) 全て OK。評価値 720/720 変化、指し手 694/720 変化 |
| ダミーチェックポイント読込（`--model dummy_ckpt.pt`） | (a)–(d) 全て OK。評価値 720/720 変化、指し手 697/720 変化 |
| ONNX 読込（同一重みを exportonnx.py 形式で書き出した `--model dummy.onnx`） | (a)–(d) 全て OK。.pt 経路の出力と**バイト単位で完全一致** |
| FP16 ONNX 読込（同一重みを `--fp16` 形式で書き出し） | (a)–(d) 全て OK。FP32 経路との差は評価値 |差| 平均 0.3 cp・最大 1 cp、指し手の相違 1/720 件（ダミー重みでの参考値） |
| 再開（2回目実行） | 処理済み 2 ファイルを正しくスキップ |

指し手が「変化しなかった」残り数 % は、元のダミー手（ランダム）と
ネットワークの argmax が偶然一致したもので、異常ではない。
後手番 360 件全てで合法手が選ばれており、180 度回転の処理が正しいことを確認した。

CPU 推論の速度は概ね 20–55 レコード/秒（この VM、バッチ 256）。
大規模データの本番実行は Colab 等の GPU 環境の利用を推奨する。

## 改良の検証結果（2026-12-09、ダミー重み）

Harumichi の自由裁量枠で追加した改良分:

| 改良 | 検証 | 結果 |
|---|---|---|
| `--jobs 4` 並列化 | 1920 レコード (4 ファイル) で逐次実行と出力をバイト比較 | 全ファイル完全一致。117.5 秒 → 66.1 秒（約 1.8 倍、16 → 29 レコード/秒） |
| `--jobs` 後の出力検証 | `verify_relabel.py` を並列出力に実施 | (a)–(d) 全て OK（後手番 960 件含む） |
| `--estimate-scale` | Shikibu 本体 `estimate_scale_from_samples` と同一入力で比較 | 完全一致（差 0） |
| 同上 | 既知スケール (300 / 900 / 1500) の合成データで復元 | 誤差 0.8–1.3% |
| 同上 | hcpe 経由（結果バイトと手番の変換込み、真値 800） | 推定 867（誤差 8.4%。レコード単位の抽選ノイズ範囲内） |
| 進捗・サマリ | `[finish]` 行に処理速度 (records/s) を追加 | — |

`--estimate-scale` は入力データの既存評価値のスケールを推定するもので、
ネットワーク出力の校正ではない。ダミーデータ（評価値・結果が定数）では
推定値は意味を持たない。

## 実モデルでの確認（2026-12-09）

実チェックポイント `chunagon_v38_main_static64_fp16.onnx`（FP16、バッチ64固定、
出力は policy / value / result の3つ）で 720 レコードを処理し、(a)–(d) 全て OK。
評価値の分布は平均 +753・標準偏差 1766・範囲 約 ±3100 で、飽和や異常値はなし。

このモデルに合わせて、バッチ数が固定の ONNX への対応を入れた:
入力バッチを固定数ごとに区切り、足りない分はゼロ埋めして推論し、
余分な出力は捨てる。出力が3つあるモデルでも policy / value だけを読む。
