# Dainagon付け替えツール 設計メモ

作成: 2026-12-08（Harumichiとの2026-12-08 12:54–13:00 JSTの会話を受けて）
状態: 設計は引ける状態。残る判断は末尾の「決めること」4点。
方針: リファクタ（train.py / train_dl.pyの共通化）は一時停止し、こちらを優先する（Harumichiの指示）。

## やりたいこと

教師データ（hcpe）の各局面について、Dainagon自身に推論させて、
**評価値と指し手（方策）をDainagonの出力で付け替えた新しいhcpe**を作る。
付け替えた教師データはShikibuの学習に使う。

- 入力: 既存のhcpeファイル群
- 出力: 同じ形式のhcpeファイル群（局面はそのまま、評価値と指し手を差し替え）
- dlshogi系には同種の再ラベリング実績があるが、Dainagonは入力表現が独自のため新規に書く必要がある（Harumichi指摘）。

## 決まっていること（コードで確認済み）

### 入力表現: 55チャンネル × 9×9（DainagonとShikibuで共通）

- `train/features.py` の `make_features_v16_fast(cshogi.Board, 後手視点かどうか)` が55chテンソルを作る。
  内訳: 盤上の駒（自他×駒種）、持ち駒、大駒の利き、玉の周辺、王手フラグ、筋・段のランプ。
- Shikibu側のDL学習も「55チャンネルへの展開」なので、入力表現は既に共有されている。
- 特徴抽出は手番側視点ではない。`is_white = (cb.turn == cshogi.WHITE)` を渡す。

### ネットワーク出力: ChunagonNetV3 v28

- `train/network/network_chunagon_v28.py` の `forward`:
  - 方策: 2187次元のロジット（そのまま、`view(-1, 2187)`）
  - 価値: 学習時は生のロジット、**推論時（`model.eval()`）はsigmoidを通した勝率 0.0〜1.0**。
    C++エンジンが確率を待つ仕様のためsigmoidは必須、とコメントにある。
- 付け替え時は必ず `model.eval()` で回す（学習モードだと価値がロジット＋MAE出力になる）。

### hcpeレコード: 38バイト（読み書きの共通通貨）

`train/train.py` の `MultiFileHCPEDataset`（`RECORD_SIZE = 38`）より:

| バイト | 内容 |
|---|---|
| 0–31 | 局面（Huffman符号化hcp、`cb.set_hcp(hcp)` で復元） |
| 32–33 | 評価値 score_cp（int16, リトルエンディアン） |
| 34–35 | 指し手 move16（`cshogi.move_to_usi(move16)` でUSI化） |
| 36 | 対局結果（学習では現在未使用） |
| 37 | 用途未確認（1バイト） |

- 書き出し時は **0–31バイト目と36–37バイト目をそのままコピーし、32–35バイト目だけ差し替える**。37バイト目の意味は未確認のため、触らない。
- ShikibuはM11.1でhcpe読み込みに対応済み。hcpeが両者の共通形式。

### 2187次元の指し手対応: 解決済み（残課題だった部分）

`train/train.py` の `usi_to_action(usi)`（dlshogi 2187次元方式）がそのまま使える。
新規に調べ直す必要はない。

- 方向 dir_idx（0–9）: 8方向の移動（0:上、1:左上、2:右上、3:左、4:右、5:下、6:左下、7:右下）＋桂馬跳ね（8:左桂、9:右桂）。
- 成る場合は **+10**。
- 持ち駒の打ち込みは **20–26**（P:20, L:21, N:22, S:23, G:24, B:25, R:26）。
- インデックス = `dir_idx * 81 + to_sq`、ただし `to_sq = to_y * 9 + to_x`（to_x = 9 − 筋、to_y = 段 − 1 の0始まり）。
- **逆向き（インデックス → 指し手）は一意に定まらない**。滑る駒は方向と着手マスだけでは移動距離が決まらないため。
  解決策は「合法手の列挙で引く」: `cb.legal_moves()` の各合法手を `usi_to_action` に通し、
  そのインデックス集合だけを有効として argmax を取る。合法手以外はマスク（−inf）する。
  これで曖昧さは消えるし、move16の書き出しも合法手そのものから取れるので、
  USI→move16の変換関数が別途要らない。

### 後手番の回転: 見落とし注意

学習時のラベル処理（`_process_record` と `_rotate_move`）より:

- 後手（WHITE）の手番では、指し手USIを180度回転させてから `usi_to_action` に通している
  （筋 `123456789` → `987654321`、段 `abcdefghi` → `ihgfedcba` の置換）。
- つまり後手番の局面では、ネットワークの方策インデックス空間は**回転後の座標系**。
- 付け替え時も同じ処理が要る: 後手番なら各合法手を回転させてからインデックス化し、
  argmaxで選んだ合法手（回転前の元のUSI）を書き出す。回転し忘れると後手番の指し手が全部ずれる。

### 評価値の変換: 勝率 → logit → ×Scale → 評価値

学習時の対応（`train.py`）: `target_logit = score_cp / 600.0`（スケール定数 600）、
評価時は `t_v_prob = sigmoid(score_cp / 600.0)`。よって逆変換は:

```
score_cp = logit(v_prob) * Scale   # logit(p) = log(p / (1-p))
```

- **Scaleは引数で設定可能にする**（Harumichiの指示。使うネットワークが未定のため固定しない）。
- 既定値は **600** が自然。学習時の定数と一致するので、付け替えた評価値が従来の教師データと同じ尺度になる。
- Shikibu側には `estimate_eval_scale` というScale推定ツールがある。将来的に「推定して自動で決める」拡張が可能。
- クランプ必須: score_cpはint16（±32767）なので、logitが発散しないよう勝率をクリップする
  （学習側も `±50.0` でlogitをクランプしている）。`v_prob` が0.0/1.0ちょうどの扱いにも注意。

## パイプライン（Pythonのみ、C++エンジンは介さない）

1. hcpeを38バイトずつ読む。`cb.set_hcp(hcp)` で局面復元。
2. `make_features_v16_fast(cb, is_white)` で55ch化（バッチ化して推論）。
3. ChunagonNetV3（v28、または指定のチェックポイント）で推論。`model.eval()`。
4. 方策: 合法手を列挙 → 後手番なら回転 → `usi_to_action` でインデックス化 → その集合上でargmax → 選んだ合法手のmove16を採用。
5. 価値: `v_prob → logit → × Scale → score_cp`（int16にクランプ）。
6. 新しいhcpeに書き出す（局面・結果バイトはコピー、評価値・指し手だけ差し替え）。

## CLIの素案

```
relabel.py --input <hcpe dir> --output <hcpe dir> \
  --model <checkpoint .pt> --scale 600 \
  --device cuda|cpu --batch 256
```

- `--scale` は必須の引数（既定600）。ネットワークを変えたら変える。
- 進捗表示と、途中までの出力ファイルを残す設計にする（下のVM注意と関係）。

## VMでの実行上の注意

- このVMはGPUなし・4 vCPU。推論はCPUバッチで回す。局面数が多い場合は時間がかかる。
- **VMは約1.5時間おきに置き換わる実測あり**（2026-12-08朝のブートログ: 一晩で7回置き換わり）。
  長時間ジョブはチェックポイント付き・再開可能にする。hcpeはファイル単位・レコード単位で
  途中再開しやすいので、処理済みファイル一覧を残して再実行時にスキップする設計にする。
- 実行環境（torch / cshogi 等）はまだこのVMにない。始める前に仮想環境の構築が要る。
  （リファクタ案のときと同じ制約。`cshogi` はこのVMに未インストールのため、
  `legal_moves()` のAPI名は実行時に確認すること。ただし `move_to_usi` / `set_hcp` は
  train.py内で使われている実績のあるAPIで、合法手列挙はcshogiの標準機能。）

## 決めること（Harumichiへの確認事項）

1. **SCORE_CUTLINEの扱い**: `train.py` は100000（実質カットなし）、
   `train_rocm.py` は3000（int16上限の注釈付き）で食い違っている。
   付け替え時に |score_cp| > 3000 の局面を落とすか、残すか。
2. **使うネットワークのチェックポイント**: v28でよいか、別のものか。
   Scaleの既定600はv28前提の値でもある。
3. **方策の書き出し方**: hcpeには指し手が1手しか入らないので argmax の1手を書く想定。
   上位N手や分布そのものを残したい場合は別フォーマットが必要（今は対象外）。
4. **入力データ**: どのhcpe群を付け替えるか（ファイル指定）。
   PSV入力はShikibuのRust側に解読があるが、hcpeが共通形式なのでhcpe入力で十分な想定。

## 参考にしたファイル

- `~/workspace/dainagon/train/train.py`（`usi_to_action`、`MultiFileHCPEDataset._process_record`、
  `_rotate_move`、`evaluate`、SCORE_CUTLINE）
- `~/workspace/dainagon/train/features.py`（`make_features_v16_fast`）
- `~/workspace/dainagon/train/network/network_chunagon_v28.py`（`forward`）
- `~/workspace/shikibu/python/shikibu/dl_features.py`（hcpe読み込みの検証用コード）
