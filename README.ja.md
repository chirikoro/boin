# boin — 音声ファイルを「愛想良い系少女の声 V2」に変換するアプリ

音声ファイル（wav / mp3 / flac / ogg / m4a など）や動画ファイル（mp4 / mov / mkv の音声トラック）を、RVC モデル「愛想良い系少女の声セット V2」の 5 種の声に変換します。
Rust + ONNX Runtime で動作し、**Python や PyTorch のインストールは不要**です。

| 声モデル | ファイル |
|---|---|
| さらさら風味ちゃん（既定） | `V2-AISO-SARASARA` |
| ほわっと風味ちゃん | `V2-AISO-HOWATTO` |
| かっこいい風味ちゃん | `V2-AISO-KAKKOII` |
| しっとり風味ちゃん | `V2-AISO-SITTORI` |
| しゃきっと風味ちゃん | `V2-AISO-SYAKITTO` |

5 モデルはいずれも **ピッチ無し（F0 なし）** の RVC v2 / 40kHz モデルです。声の高さはモデルが決めるため、ピッチ指定はありません。

## フォルダ構成

```
boin/
├── boin-gui(.exe)   # GUI
├── boin(.exe)       # CLI
├── onnxruntime.dll  # Windows のみ: Microsoft 公式 ONNX Runtime（配布 zip に同梱）
├── onnxruntime_providers_shared.dll
├── models/          # V2-AISO-*.pth を置く（初回に同名の .onnx を自動生成）
└── assets/          # 基盤モデル（初回に自動ダウンロード）
```

Windows 版は `onnxruntime.dll` を実行時に読み込みます。exe と同じフォルダに置いてください（環境変数 `ORT_DYLIB_PATH` で場所を指定することもできます）。

## ダウンロード

[Releases](https://github.com/chirikoro/boin/releases) から `boin-windows-x64.zip` または `boin-macos-arm64.zip` を取得してください。
（Actions の Artifact は GitHub の仕様で zip が二重になるため、Release の方を使ってください。）

### 初回起動時の警告について

配布物には署名を付けていないため、OS が「発行元不明」として警告します。アプリ自体の問題ではありません。

- **Windows（SmartScreen）**: 「Windows によって PC が保護されました」→「詳細情報」→「実行」。
- **macOS（Gatekeeper）**: 「"boin-gui" は開いていません」と出たら「完了」を押し、システム設定 → プライバシーとセキュリティ → 「このまま開く」。
  またはターミナルで隔離属性を外します。

  ```sh
  xattr -dr com.apple.quarantine ~/Downloads/boin-macos-arm64
  ```

自分の PC でビルドしたものには警告は出ません。

## 使い方（Windows）

1. zip を展開し、`models/` に `V2-AISO-*.pth`（5 ファイル）をコピーします。
2. `boin-gui.exe` を起動します。初回は「モデルを準備」を押すと
   - ContentVec（特徴抽出モデル、約 378MB）を Hugging Face からダウンロードし SHA-256 を検証
   - `.pth` を純 Rust で `.onnx` に変換（1 モデル 2〜3 秒）
   
   を行います。2 回目以降は不要です。
3. 音声ファイルをウィンドウにドロップ（またはボタンで追加）し、声モデルを選んで「変換開始」。ピッチ付きの追加モデルでは「ピッチ（半音）」スライダーで声の高さを変えられます（同梱の 5 モデルでは効きません）。
4. 変換結果は `元ファイル名_モデル名.wav`（16bit / 40kHz）として、既定では入力と同じフォルダに保存されます。

インターネット接続が無い PC で使う場合は、別の PC で `assets/contentvec_768l12.onnx` と `models/*.onnx` を作って一緒にコピーしてください。ピッチ付き（F0 あり）の追加モデルを使うなら `assets/rmvpe.onnx` も必要です。

### 処理デバイス

- **CPU**（既定）: どの PC でも動きます。目安は実時間の 0.2〜0.5 倍（1 分の音声が 15〜30 秒）。
- **GPU (DirectML)**: 同梱の `onnxruntime.dll` は CPU 版のため、現状は選んでも CPU で動きます（登録失敗時は自動で CPU にフォールバック）。DirectML 対応版の ONNX Runtime（NuGet `Microsoft.ML.OnnxRuntime.DirectML`）の DLL に差し替えると有効になります。
- **GPU (CoreML)**（macOS）: 手元の M4 Pro では CPU より遅かったため、Mac でも CPU 推奨です。

### メモリ使用量

変換中のメモリ使用量の目安（Mac での実測、Windows もほぼ同じ）:

| 入力 | ピッチ無しモデル（同梱 5 種） | ピッチ付きモデル（fem_* など） |
|---|---|---|
| 30 秒 | 約 1.5GB | 約 2.1GB |
| 5 分 | 約 1.9GB | 約 2.8GB |
| 15 分 | 約 2.5GB | 約 3.4GB |

「bad allocation」というエラーは、ONNX Runtime がこのメモリを確保できなかったときに出ます。

- 複数の `boin.exe` を同時に動かすと、この量がプロセス数分かかります。メモリ 8GB の PC では同時実行を避け、16GB でも 2 つまでにしてください。
- `--lite`（int8 版 ContentVec）にするとさらに約 300MB 減りますが、変換は 1 割ほど遅くなります。
- ブラウザなど他の大きなアプリを閉じると改善します。
- 長い音声は数分ごとのファイルに分けて変換すると、1 回あたりの使用量が減ります。
- v0.1.0 では長い音声で 6GB 以上使っていました。現在は ONNX Runtime の作業メモリを 3 つのモデルで共有するなどして上記まで抑えています。もし変換結果や動作がおかしくなった場合は、環境変数 `BOIN_ORT_DEFAULT_MEMORY=1` を付けると ONNX Runtime の既定のメモリ管理に戻せます（使用量は約 3〜4 割増えます）。

## CLI

```powershell
boin.exe setup                       # 初回準備（基盤モデル DL + 5 モデルの ONNX 変換）
boin.exe convert input.wav           # 既定: さらさら、入力と同じ場所に input_sarasara.wav
boin.exe convert *.mp3 -m howatto -o out\   # 一括変換、出力先指定
boin.exe convert input.wav -O result.wav      # 出力ファイル名を直接指定（入力 1 つのとき）
boin.exe convert in.wav --device directml --output-sr 48000 --overwrite
boin.exe models                      # 準備状況
boin.exe doctor                      # 環境診断（ONNX Runtime、デバイス、SHA-256）
boin.exe inspect models\V2-AISO-SARASARA.onnx   # ONNX の入出力表示
```

主なオプション: `-m/--model`（sarasara/howatto/kakkoii/sittori/syakitto）、`-o/--out-dir`、`-O/--output`（出力ファイル名を直接指定、入力 1 つのとき）、`--device cpu|directml|coreml`、`--output-sr`、`--rms-mix-rate 0〜1`（入力の音量エンベロープを混ぜる）、`--lite`（int8 量子化版 ContentVec、約 95MB）、`--threads`、`--seed`。

## 追加モデル（自前で学習した .pth）

`models/` フォルダに RVC v2 の `.pth` を置くと、GUI の声モデル一覧（「再読込」ボタン）と `boin models` にファイル名で現れ、初回選択時に自動で ONNX 化されます。F0 あり（ピッチ付き）のモデルなら `-p`（半音）のピッチ変更も効きます。

F0 ありモデルの初回読込時には RMVPE（`assets/rmvpe.onnx`、約 362MB）を Hugging Face から自動取得します。社内ネットワークなどで外部に出られない PC では取得できず読込が止まるので、別の PC で取得した `assets/rmvpe.onnx` を同じ場所にコピーしてから起動してください（`.pth` と一緒に `models/<名前>.onnx` もコピーすれば ONNX 変換も省けます）。

```powershell
copy fem_blend.pth models\
boin.exe convert input.wav -m fem_blend -p 2
```

Mac（Apple Silicon）で自前の声を学習し、2 つの声を混ぜて架空の声を作る手順は [train/README.md](train/README.md) を参照してください。

## ビルド（開発者向け）

Rust ツールチェーンは `rust-toolchain.toml` で 1.98.1 に固定しています（rustup が自動で取得）。

### macOS / Linux

```sh
cargo build --release            # target/release/boin, boin-gui
cargo test --workspace
```

ONNX Runtime はビルド時に pyke 配布の静的ライブラリを取得してリンクします。

### Windows（MSVC 不要）

Visual Studio や MSVC Build Tools は使いません。GNU ツールチェーン（MinGW-w64、rustup に同梱）でビルドします。

```powershell
# rustup を https://rustup.rs から導入する際に「Customize installation」で
# default host triple を x86_64-pc-windows-gnu にするか、導入後に次を実行:
rustup set default-host x86_64-pc-windows-gnu
rustup toolchain install 1.98.1-x86_64-pc-windows-gnu

cargo build --release            # target\release\boin.exe, boin-gui.exe
```

実行には Microsoft 公式の `onnxruntime.dll` が必要です。
https://github.com/microsoft/onnxruntime/releases/tag/v1.28.0 の `onnxruntime-win-x64-1.28.0.zip` を展開し、`lib\onnxruntime.dll` と `lib\onnxruntime_providers_shared.dll` を exe の隣にコピーしてください。
（SHA-256: zip `abef733dacbe2f571547a7150b479b5cb9cc0df22f96c24983a42cadb1b4f8bc`）

テストを実行する場合は DLL の場所を環境変数で渡します:

```powershell
$env:ORT_DYLIB_PATH = "C:\path\to\onnxruntime.dll"
cargo test --workspace --release
```

### Mac から Windows 版をクロスビルドする

```sh
brew install mingw-w64
rustup target add x86_64-pc-windows-gnu
CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-gcc \
  cargo build --release --workspace --target x86_64-pc-windows-gnu
```

### 配布 zip

GitHub Actions（`.github/workflows/build.yml`）が Windows（GNU ツールチェーン）と macOS の zip を作成します。Windows 版には公式 `onnxruntime.dll` を SHA-256 検証のうえ同梱します。

## 仕組み

1. 入力をデコードし 16kHz モノラルへリサンプル、48Hz ハイパス（RVC 公式と同じ）
2. 長い音声は無音に近い位置で約 12 秒ごとに分割（前後 1 秒の文脈付き）。メモリ使用量を抑えるため RVC 公式の 38 秒より短くしている
3. ContentVec（ONNX）で 768 次元の内容特徴量を抽出
4. `.pth` から生成した生成器（ONNX）で 40kHz の音声を合成
5. 区間を結合し、必要なら指定サンプルレートへ変換して WAV 出力

ピッチ付き（F0 あり）の RVC v2 モデルを `models/` に置いた場合は、RMVPE（約 362MB）を自動取得してピッチ推定も行います。

## ライセンス・クレジット

- 本アプリ: MIT License
- `crates/vc-convert`: [shirohata/vc-rs](https://github.com/shirohata/vc-rs) v0.5.3 の `.pth → .onnx` 変換器（MIT）をベンダリングし、ピッチ無しモデルを受け付けるよう変更
- ContentVec ONNX: [TigreGotico/voiceclonnx-rvc](https://huggingface.co/TigreGotico/voiceclonnx-rvc)（MIT）
- RMVPE ONNX: [lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI)（MIT）
- GUI フォント: BIZ UDPGothic（SIL Open Font License 1.1、`OFL-BIZUDPGothic.txt`）
- 声モデル「愛想良い系少女の声セット V2」は配布元の利用条件に従ってください（本リポジトリには含みません）
