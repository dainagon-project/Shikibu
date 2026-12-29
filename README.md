# Shikibu（式部）

Shikibu は、将棋の USI 探索エンジン **Nuenagon** が使う評価関数を学習するプログラムです。
評価関数は **RayPair** という特徴量と、NNUE に似た小さなニューラルネットワークで、教師データの評価値と勝敗から学習します。
どの教師データでも、どこに置いても使えるように作っています。学習データ・出力先・Drive のフォルダ構成は、利用者が決めます。

## 関係する開発物

| 名前 | 役割 | このリポジトリとの関係 |
|---|---|---|
| **Shikibu**（式部） | Nuenagon 用の評価関数の学習器（このリポジトリ） | — |
| **Nuenagon** | 独自の評価関数で動く αβ 探索の USI エンジン（C++） | Shikibu が書き出した重み（`.shk`）を読む。盤面・指し手生成は Dainagon のものを流用する |
| **Dainagon** | 深層学習（DL）と MCTS のエンジン | Nuenagon の盤面・指し手生成の元になる |
| **Dajo**（太政） | Dainagon と Nuenagon の合議を行う | 別リポジトリ。本リポジトリの対象外 |

教師データは、評価値と勝敗を持つ PSV（1局面 40 バイト）です。どの教師エンジンのデータでも、同じ形式なら使えます。
評価値の尺度が違う教師のデータを混ぜるときは注意が要ります（`docs/OPERATIONS.md` の 5）。

## できること

- PSV の統計、勝敗が記録されているかの判定、評価値の尺度（eval_scale）の推定
- 事前シャッフルとシャード分割
- Rust による特徴抽出（RayPair、やねうら王と同じ HalfKP・HalfKA 系、玉の周りのブロック）と、並列のバッチ生成（再開・キャッシュ対応）
- PyTorch による学習（定期保存と再開、進捗の表示、同じ出力フォルダでの二重起動の防止）
- 評価関数の構造（特徴・幅・層）を、設定の 1 行で切り替えて学習し、検証の損失（val_loss）で比べる（実験室）
- 重みファイルの書き出しと、書き出し後の読み直しによる確認（RayPair は `.shk`、HalfK 系はやねうら王の `nn.bin`）
- エンジンに渡す前の量子化の確認、エンジン用の正解データの作成
- DL（方策と価値の 2 つの頭を持つネットワーク）の学習（M11）：詰めた局面を Rust で作り、55 チャンネルへの展開を GPU で一括して行う。構造はブロックの登録表（S・L・F・T・H）の名前で試せる。学習の出力は `checkpoint.pt`（書き出しは M11.1 で ONNX として行う予定）

## 構成

```
crates/shk_feat/     Rust：局面の解読、特徴抽出、ローダー、統計（Python からは shikibu_feat）
python/shikibu/      Python：ネットワーク、学習ループ、ロック、書き出し、量子化の確認
tools/               CLI：データ（shk_tools.py。python -m shikibu data と同じ）、Colab の監視（shk_monitor.py）、正解データ（make_engine_golden.py）
configs/             学習の設定のひな形（TOML）。<…> の目印を自分の環境の値に書き換えて使う
notebooks/           Colab のノートブック（学習・速度の確認、構造の比較）。設定セルの変数を書き換えて使う
tests/               受け入れテスト
docs/                設計書と文書（下の一覧）
```

## すぐ始める

### Colab で学習する（コードを書き換えない）

1. `notebooks/colab_run.ipynb` を開き、ランタイムを GPU にする。
2. 節 2 の**フォーム**に、学習の名前（`RUN`）を入れる。新しい学習なら、`NETWORK`（プリセット `A`・`B`・`X2` か構造の名前）と、学習データの場所（`DATA_GLOB`）も入れる。
3. 上から順に実行する。設定は Drive の `shikibu/runs/<学習の名前>/config.toml` にでき、出力も同じフォルダに書く。
   細かい値は、その `config.toml` を Drive 上で書き換える。初めは `QUICK`（お試し）のまま実行して、動くことを確かめる。

NNUE も DL も同じノートブックで動きます。準備（wheel の選択・ビルド・`pip install -e`）は `shikibu.colab.setup()` が行います。

従来のノートブック（`colab_train.ipynb`・`colab_dl.ipynb`・`shikibu_lab.ipynb`）もそのまま使えます。手順は **[docs/GUIDE_COLAB.md](docs/GUIDE_COLAB.md)** にあります。

### 手元の PC で動かす

Linux で動作を確かめています。仮想環境はリポジトリの外に作ることを勧めます。

```
python -m venv ~/venvs/shikibu && . ~/venvs/shikibu/bin/activate
pip install -e ".[dev]"                                   # 学習器（python/shikibu）と、テスト・ビルドに要るもの
maturin develop --release -m crates/shk_feat/Cargo.toml   # Rust の拡張を入れる（仮想環境が必要）
python -m pytest -q tests                                 # 全件が通ることを確認する
```

`pip install -e .` で入れると、`PYTHONPATH=python` を付けなくても、どのフォルダからでも `shikibu <コマンド>`（または `python -m shikibu <コマンド>`）で動きます。
リポジトリを更新すれば、入れ直さなくても新しいコードで動きます（編集可能な形で入るため）。以下の例の `PYTHONPATH=python` は、`pip install -e .` をしていないときに要るものです。

学習は、ひな形の設定をコピーして、`<…>` の目印を手元の値に書き換えたファイルで行います。

```
cp configs/colab_v0.toml my_local.toml   # 書き換えてから使う。<…> が残っていると、学習器は止まる
PYTHONPATH=python python -m shikibu train --config my_local.toml            # 最初から（NNUE も DL も同じ入口）
PYTHONPATH=python python -m shikibu train --config my_local.toml --resume   # checkpoint.pt から続ける
PYTHONPATH=python python -m shikibu export --checkpoint <出力フォルダ>/checkpoint.pt --out model.shk
```

データの統計と eval_scale の推定は、次のコマンドです。

```
PYTHONPATH=python python -m shikibu data stats <PSV のパス>...
PYTHONPATH=python python -m shikibu data estimate-scale <PSV のパス>...
```

入口は `python -m shikibu <コマンド>` の 1 つです（`train`・`export`・`quantsim`・`data`）。`python -m shikibu --help` で一覧が出ます。
`train` は、設定の `model.network` が `dl_…` なら DL の学習器、それ以外は NNUE の学習器で動きます。
従来の入口（`python -m shikibu.train`・`shikibu.train_dl`・`shikibu.export`・`shikibu.quantsim`、`python tools/shk_tools.py`）も、同じ引数でそのまま使えます。

### 構造を比べる（Colab の実験室）

`notebooks/shikibu_lab.ipynb` は、構造を選んで、同じ条件で学習し、val_loss で比べ、良かったものを書き出すまでを 1 本のノートブックで行います。
設定セルの `<…>` の目印を書き換えて、上から実行してください。手順の詳しい説明は、ノートブックの中にあります。

手元で同じことをするには、構造の名前を指定して設定を作ります（`model.network` に構造の名前を書けば、同じ学習器で学習できます）。

```
PYTHONPATH=python python -c "from shikibu import lab; lab.write_config(lab.make_config('halfkp_256x2-32-32_f', train_glob='<学習データ>/*.psv', out_dir='<出力>', val_path='<検証用>.psv'), 'my_lab.toml')"
PYTHONPATH=python python -m shikibu train --config my_lab.toml
PYTHONPATH=python python -m shikibu export --checkpoint <出力>/checkpoint.pt --out nn.bin   # 標準出力に FV_SCALE と EDITION が出る
PYTHONPATH=python python -m shikibu export --checkpoint <DL の出力>/checkpoint.pt --out model.onnx   # DL は ONNX（pip install onnx onnxruntime）
```

### DL を学習する（Colab、M11）

`notebooks/colab_dl.ipynb` を使います（`docs/GUIDE_COLAB.md` の 8）。プリセット `A`・`B`・`X2`、または `dl_…` の名前を、設定セルの `NETWORK` に書きます。
学習は裏のプロセスで走り、1 回の実行は `max_minutes`（既定 8 時間）で保存して終わります。
DL の構造の名前と、新しいブロックの足し方は [docs/DL_BLOCKS.md](docs/DL_BLOCKS.md) を参照してください。

### 構造の名前の読み方

構造の名前は `<特徴>_<W>x2-<L1>-<L2>[_オプション]` と書きます。例：`halfkahm2_512x2-16-32_f`。

| 部分 | 意味 | 例 |
|---|---|---|
| 特徴 | 盤の見方。`raypair0`・`raypair1`（RayPair_v0・v1）、`raypair0k`・`raypair1k`（RayPair ＋ 玉の周りのブロック、独自）、`halfkp`・`halfka1`・`halfka2`・`halfkahm1`・`halfkahm2`（やねうら王と同じ） | `halfkp` |
| W | 第1層の幅（32 の倍数）。広いほど表現できるが、重く、遅く、ファイルも大きい | `512` |
| L1-L2 | 後ろの層の大きさ（8 の倍数） | `16-32` |
| `_f` | 因数分解つき（halfk… だけ）。学習のときだけ、玉に関係ない特徴を足す。書き出すと元に畳み込む | `_f` |
| `_psqt` | 駒の点数を直接足す項（独自） | `_psqt` |
| `_k3k3` | 玉の段（自陣・中段・敵陣）で、層を 9 組から選ぶ（独自） | `_k3k3` |

オプションは、この順（`f` → `psqt` → `k3k3`）に並べます。大文字や並びの違いは、読むときに正規の形に直されます（例：`HalfKAhm2_512X2-16-32_F` → `halfkahm2_512x2-16-32_f`）。
従来の名前（`RayPair_v0Network`・`HalfKPf_256Network` など）も、引き続き使えます。

### 比べ方の注意

- **構造以外を全部そろえる**：データ・検証データ・更新回数・バッチ・学習率・eval_scale・lam・seed。そろえないと、差が構造によるものか分からなくなります。
- **val_loss は「局面をどれだけ当てられるか」の目安**です。強さは対局で確かめてください。val_loss が良くても、対局で強くなるとは限りません。
- 検証データは学習には使いません（`data.val_path` に指定したファイルは、`train_glob` に含まれていても除かれます）。

### やねうら王・Nuenagon で使う

- 書き出しで `halfk…`（psqt・k3k3 なし）を選ぶと、やねうら王の **`nn.bin`** が出ます。どの幅でも書き出せます（幅・層の大きさは、構造の名前どおり）。
- 標準出力の `FV_SCALE=<整数>` を、エンジンの USI オプション `FV_SCALE` に設定してください（省略すると既定値の 16 になり、評価値の尺度が合いません）。`--fv-scale <整数>` で指定することもできます。
- 標準出力の `EDITION=<名前>` は、やねうら王をビルドするときの `YANEURAOU_EDITION` に使う名前です（例：`YANEURAOU_ENGINE_NNUE_HALFKAHM2_512X2_16_32`）。構造に合わせたビルドで読み込めます。
- `raypair0`・`raypair1`（psqt・k3k3 なし）は `.shk` を書きます。Nuenagon が読むのは、この形式です。
- psqt・k3k3・`raypair…k` は、まだ書き出せません（学習と val_loss の比較だけできます）。書き出そうとすると、理由が表示されて終了します。
- この値で、エンジンの cp は学習の値 z × eval_scale にほぼ一致します。特徴と推論の参照実装は、やねうら王の静的評価値と 1 点も違わないことを確かめています（`tests/golden/`）。

## 文書

| 文書 | 内容 | 読む人 |
|---|---|---|
| [docs/GUIDE_COLAB.md](docs/GUIDE_COLAB.md) | Colab で学習を回す手順（最初から） | 学習を回す人 |
| [docs/OPERATIONS.md](docs/OPERATIONS.md) | 運用の注意、切れたときの再開、二重起動の防止、よくあるエラー | 学習を回す人 |
| [docs/CONFIG.md](docs/CONFIG.md) | 設定ファイル（TOML）の全キー、既定値、検査 | 学習を回す人・開発者 |
| [docs/FORMATS.md](docs/FORMATS.md) | PSV、`.shk`、`nn.bin`（HalfK 系）、`checkpoint.pt`、`log.jsonl`、`status.json`、`train.lock` の形式 | 開発者・エンジンの開発者 |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | コードの構成と、データの流れ | 開発者 |
| [docs/DL_BLOCKS.md](docs/DL_BLOCKS.md) | DL のブロックの足し方（クラスの約束、`macs`、登録、試し方） | 開発者 |
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | 開発の進め方、変更禁止ファイル、テスト、マイルストーン、未解決の課題 | 開発者 |
| [docs/DESIGN.md](docs/DESIGN.md) | 設計書（凍結区画の第F部を含む。変更禁止） | 全員 |
| [docs/COLAB.md](docs/COLAB.md) | Colab で回すための方針（変更禁止） | 全員 |
| `REPORT_M1.md` 〜 `REPORT_M11.md` | マイルストーンごとの報告 | 開発者 |

## 変更禁止のファイル

`docs/DESIGN.md`、`docs/COLAB.md`、`tests/`（M5.1 の変更を含む）、`reference/`、`perf/`、`PROTECTED.sha256`、`check_protected.py` は変更できません。
確認は次のコマンドで行い、`OK` と表示されることを確かめてください。

```
python check_protected.py
```

詳しくは [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) の 1 を参照してください。
