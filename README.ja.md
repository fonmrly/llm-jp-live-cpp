# llm-jp-live-cpp

[English](README.md) · [検証手順と測定結果](TESTING.md) · [出典と利用条件](THIRD_PARTY.md)

[LLM-jp-Live-v1](https://github.com/llm-jp/llm-jp-live-v1) を Apple Silicon 向けに移植した、**非公式・実験段階の C++17 実装**です。80 ms ごとに日本語の音声入力を受け取りながら、応答の文字と音声を生成します。音声ファイルで試すか、別のプロセスから標準入出力を通じて利用できます。

推論は [llama.cpp](https://github.com/ggml-org/llama.cpp)、GGML Metal、mtmd、Accelerate を使い、Mac 上で完結します。Python はモデル変換とテストに使います。追加学習は不要です。初期版にはブラウザ画面、マイク収録、スピーカー再生の機能はありません。

## 最初の実行

Metal 対応の Apple Silicon Mac に Xcode Command Line Tools、Git、curl、CMake、CPython 3.13 を用意し、PATH を通してください。検証環境は M5 Max、ユニファイドメモリ 64 GB、macOS 27.0.1、Apple Clang 21、CMake 3.31.6、Python 3.13.11 です。必要メモリの下限は未確認です。元の重みと変換結果に約 50 GiB、別途ビルドと Python 環境の領域を確保してください。

事前に[各モデルの利用条件](THIRD_PARTY.md#model-downloads)を確認してください。準備時に GitHub、PyPI、Hugging Face に接続し、重みは各配布元から取得します。

```sh
git clone https://github.com/fonmrly/llm-jp-live-cpp.git
cd llm-jp-live-cpp
./build.sh
./setup.sh
./convert.sh

# マイクや音声ファイルなしで、1秒間のテスト信号を送る
.build/venv/bin/python test_stream.py
```

フレーム数と処理時間が表示されます。テスト信号では文字が出ないことがあります。日本語音声で試すには、macOS のシステム音声 Kyoko を用意し、リポジトリ直下で次を実行します。

```sh
.build/venv/bin/python fixtures.py fixtures
mkdir -p results
SEED=42 ./run fixtures/simple.wav results/answer.wav 0
afplay results/answer.wav
```

`simple.wav` は日本の首都を尋ねる合成音声です。出力 WAV は 24 kHz ステレオで、左に入力、右に応答が入ります。端末には生成テキストと処理時間が表示されます。応答の内容は変わることがあり、無言の場合もあります。

## ファイルで使う

```sh
./run input.wav results/reply.wav 3
MODEL=llm-f16.gguf SEED=42 ./run input.wav results/reply-f16.wav 3
```

AudioToolbox が読める入力と、作成済みの出力ディレクトリを指定します。最後の数値は応答を待つために末尾に足す無音秒数です。省略時は3秒です。入力は 16 kHz モノラルに変換し、端数はゼロで埋めます。既定の LLM は Q4_K_M で、文字埋め込みと出力は Q8_0 です。F16 版も音声モデルは共通です。

**同名の出力ファイルは上書きされます。** WAV には入力音声も残ります。`.wav.jsonl` は各フレームの文字・トークン・音声コード・音量・処理時間、`.wav.json` は集計です。私的な音声やログを共有しないよう注意してください。

## ストリーミング API

`./run --stream` をパイプで起動します。動作例は [test_stream.py](test_stream.py) です。

```sh
SEED=42 .build/venv/bin/python test_stream.py fixtures/interrupt.wav
```

1. 初回は 16 kHz モノラルの float32、リトルエンディアンで 1,480 サンプルを書き込み、フラッシュします。振幅の目安は −1〜1 です。先読みの 200 サンプルを含みます。
2. 標準出力から UTF-8 の JSON を1行読みます。`frame` は0始まりで、`token`、`text`、8個の `codes`、`pcm`、処理時間などが入ります。`pcm` が真なら直後の 7,680 バイトを読み切ってください。24 kHz の float32 モノラル、1,920 サンプルです。標準エラーは混ぜないでください。
3. 以降は新しい **1,280 サンプル**を送り、応答を読み切ってから次に進みます。最後の端数と先読み分はゼロで埋め、パケット境界で標準入力を閉じます。不完全なパケットはエラーになります。

前回の意味コードと今回の音響コード7個から復号するため、初回は音声がなく、2回目から直前のフレームに対応する音声が出ます。ファイル出力では時刻をそろえ、応答の最終フレームを無音にします。9,000 ステップ（12分）ごとに言語モデルの履歴をリセットし、再び1フレーム分の空きが生じます。プロセスごとに新しい会話になります。

## 再構築

- `build.sh` は[固定した上流2件](THIRD_PARTY.md#inference-code)を `.build/` に取得します。共有ライブラリを使うためビルド後もこのディレクトリを残してください。llama.cpp の内部 API に依存しています。並列数は `JOBS` で変更できます。
- `setup.sh` は `python3.13` で `.build/venv` を作成し、参照テスト用に Moshi を別途配置します。Python の実行ファイルは `PYTHON` で指定できます。
- `convert.sh` は Live 設定の SHA-256、LFS の SHA-256、通常ファイルの Git blob ID を照合します。224層に rsLoRA を合成し、学習済みの PAD/EPAD 行を反映して `models/` に6個の GGUF を生成します。語彙は生成結果の復号用です。再実行時は元ファイルを照合し、既存の GGUF を再利用します。再生成時は対象を退避してください。F16 を更新するときは Q4 も退避します。
- 保存先を変える場合は `SB`（ビルド）と `MOD`（モデル）を絶対パスで export します。推論にはネイティブビルド、選択した LLM と `encoder.gguf`、`depth.gguf`、`mimi.gguf`、`feedback.gguf` を使います。

## 検証範囲と制約

M5 Max で日本語の合成音声を入力した1回の測定では、ウォームアップ後の1ステップ平均が Q4 で **22.36 ms**、F16 で **48.45 ms** でした。F16 では4回、80 ms を超えました。[検証手順と実測値](TESTING.md)に比較条件と最大値を掲載しています。

物理マイクでの会話、ほかの推論サービスとの同時稼働、異なる Mac での動作は未検証です。応答開始や割り込みへの反応は安定せず、誤った発言や不適切な内容を生成することがあります。音声は同意を得て利用し、なりすましに使わないでください。

## 謝辞とライセンス

モデルと参照実装を公開した [LLM-jp](https://github.com/llm-jp/llm-jp-live-v1)、Hibiki・Moshi 対応に取り組んだ [llama.cpp の開発者](https://github.com/ggml-org/llama.cpp/pull/32491)、Mimi の [Kyutai](https://github.com/kyutai-labs/moshi)、Whisper の [OpenAI](https://huggingface.co/openai/whisper-large-v3) に感謝します。本プロジェクトは独立した非公式移植です。

自作部分は [Apache-2.0](LICENSE) です。MIT の対象部分、Kyutai の重みに関する CC BY 4.0 と研究用途の記述、各モデルの条件は [NOTICE](NOTICE) と[第三者ライセンス情報](THIRD_PARTY.md)をご覧ください。重みは同梱していません。[不具合報告・貢献方法](CONTRIBUTING.md)も用意しています。
