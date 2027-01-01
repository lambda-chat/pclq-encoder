# PCLQ Encoder

Polar-Coded Lattice Quantization（PCLQ）を試すための非公式 CPU 参照実装です。16,384 個の重みから 8,192 バイトの 4 bpw パケットを生成し、[Kumiko Runtime](https://github.com/Altena-Works/kumiko-runtime) の C++ 復号器で検証できます。モデルのダウンロードや GPU を使わずに、乱数ベンチマークと行列の往復テストを実行できます。

## まず試す

Git、[mise](https://mise.jdx.dev/)、Make、`-std=c++23` をサポートする C++ コンパイラが必要です。Python と uv は mise が導入します。mise.toml の内容を確認してから、このプロジェクトを信頼してください。

```sh
git clone https://github.com/lambda-chat/pclq-encoder.git
cd pclq-encoder
mise trust mise.toml
./setup.sh
mise run test
mise run benchmark
```

既存のチェックアウトも更新後に同じ手順でセットアップできます。uv はプロジェクト直下の .venv を同期するため、以前の Python 環境や手動追加したパッケージを残したい場合は事前に .venv を退避してください。

### 固定しているもの

| 対象 | 固定方法 |
| --- | --- |
| CPython 3.15.3 / uv 0.14.0 | [mise.toml](mise.toml) と [mise.lock](mise.lock) に OS ごとの配布 URL と SHA-256 を記録。setup.sh が mise install --locked を実行 |
| NumPy 2.6.0 / PyTorch 2.16.0 / safetensors 0.8.0 と間接依存 | [pyproject.toml](pyproject.toml) と [uv.lock](uv.lock) でバージョンと配布物のハッシュを固定。uv sync --locked --no-build で同期 |
| Kumiko Runtime | [固定コミット](https://github.com/Altena-Works/kumiko-runtime/tree/4069692aee320c4e007b87b5269e4024f279851b) を vendor/kumiko に取得し、HEAD と作業ツリーを確認 |
| 4 bpw テーブル | [assets.py](assets.py) の SHA-256 とセットアップ時・読み込み時に照合 |
| Glimmer INT4（任意） | リビジョン、インデックス、全 4 シャードの SHA-256 を記録。必要なファイルだけ検証 |

ロック対象は macOS arm64 と Linux x86_64 です。Linux では PyTorch の CPU wheel を指定しています。macOS arm64 でビルドと実行を確認し、Linux は依存関係の解決を確認しました。mise 自体、Git、Make、C++ コンパイラ、OS SDK はホスト環境に依存します。検証時は mise 2026.12.21、GNU Make 3.81、Apple Clang 21.0.0 を使用しました。共有ライブラリ 3 本は毎回再ビルドします。外部ソースのライセンスと NOTICE は取得先を参照してください。

依存関係を意図的に更新する場合は、mise.toml と pyproject.toml を合わせて変更し、以下でロックを再生成します。差分の URL とハッシュを確認してから再度セットアップし、テストとベンチマークを実行してください。

```sh
mise trust mise.toml
mise lock -p macos-arm64,linux-x64 python uv
mise install --locked python uv
"$(mise which uv)" lock --python "$(mise which python)"
```

### 期待される結果

単体テストは 7 件です。ファイル取得時のハッシュ不一致・検証済みファイルの再利用に加え、Polar 変換の対合性、ゼロ・外れ値・定数などの境界条件、不正な入力、複数タイルの行列変換を検査します。

[ベンチマークの実測値](results/benchmark.json) は NumPy の標準正規乱数をシード 0、1、2 で各 16 ブロック、合計 786,432 要素生成した結果です。リストサイズは 16 です。

| 指標 | 実測値 |
| --- | ---: |
| MSE | 0.00406751 |
| パケットのみの Shannon gap | 0.17704 dB |
| タイルごとの FP16 スケールを含む gap | 0.18292 dB |
| エンコーダー内の復元値と公式復号部品を使った復元値の最大差 | 0 |

gap は全要素の誤差二乗和を信号二乗和で割り、10 log10 を取った値に 20 R log10(2) を加えます。R はパケットのみで 4、スケール込みで 4 + 16/16384 です。行列の補正ベクトルやファイルのメタデータは含みません。テストは復号の完全一致とパケットのみの gap が 0.5 dB 未満であることを確認します。実装や計算環境により末尾の数値は変わり得ます。原論文と同一の評価データを用いた比較ではありません。

## 手元の行列を圧縮する

入力は有限な浮動小数点の NumPy 行列で、形状は [出力次元, 入力次元]、両次元とも 128 の正の倍数です。出力の .pt は新規ファイル名を指定します。

```sh
mkdir -p artifacts
.venv/bin/python -c 'import numpy as np; np.save("artifacts/matrix.npy", np.random.default_rng(0).normal(size=(256,384)))'
.venv/bin/python projection.py artifacts/matrix.npy artifacts/matrix.pt --width 16 --jobs 3
.venv/bin/python restore.py artifacts/matrix.pt artifacts/restored.npy
```

projection.py は保存した投影を読み直し、公式の transcode_proj_to_pclq_rt(verify=True) でアーカイブと推論用形式の FP32 復号値の一致を検査します。さらに独自計算と丸め誤差の範囲で照合し、逆変換した重みと乱数入力 16 件の線形演算を評価します。出力の相対誤差は差分の L2 ノルムを元の L2 ノルムで割った値です。ネイティブ復号には自身で生成した信頼できるファイルのみを渡してください。

## 実モデルの K 投影を再現する（任意）

[Muse Glimmer 1.5 30B INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf) の公開 QAT 重みを展開して再量子化します。配布元の利用条件を確認してください。指定の投影にはインデックスと第 1 シャード（約 5 GiB）が必要です。

```sh
mkdir -p artifacts
mise run glimmer
.venv/bin/python projection.py models/glimmer artifacts/k_proj.pt \
  --name model.language_model.layers.0.self_attn.k_proj --width 16 --jobs 3
.venv/bin/python restore.py artifacts/k_proj.pt artifacts/k_proj.npy
```

mise run glimmer はダウンロードした一時ファイルを検証後に保存します。既存ファイルのハッシュが異なる場合は上書きせず停止します。projection.py も対象のインデックスと使用する各シャードを読み込み前に照合します。任意の行列には上記の .npy 入力を使ってください。

[実測値](results/k_proj.json) は 256 × 6656 の全 104 タイル、公式の二つの復号経路の最大差 0、重みの相対誤差 6.36%、出力の相対誤差 6.30% でした。復号経路どうしの一致と、圧縮による元データからの誤差は異なる指標です。

## 実装の範囲

[原論文](https://github.com/Altena-Works/research/tree/main/pclq) を参考に、以下を独自実装しました。

- [scl.cpp](scl.cpp) は隣接ペアの再帰分割と対数領域の経路評価を使う SCL 探索です。
- [pclq.py](pclq.py) は周期ガウス尤度で 2 段の Polar 符号語を決め、整数商を対称に折り返します。パリティ別の 2 ストリームに分け、G2 ペアと符号付き 8 ビットのエスケープを使ってパケットの両端から格納します。刻み幅はビット数の超過量を使う近似探索です。
- [oracle.cpp](oracle.cpp) と [check.py](check.py) は公式 C++ 復号部品を呼び出す検証用コードです。公式の情報マスク、ディザ、刻み幅テーブル、符号長、Sinkhorn 正規化、直交変換、推論用形式への変換を利用します。

4 bpw の単一投影が対象です。全層変換、分類用アダプターを使う推論環境、CUDA、Fast-SSCL、Hessian 補償は含みません。FP16 スケールの範囲外やパケット探索失敗時は例外を返します。学習済み重みは同梱していません。
