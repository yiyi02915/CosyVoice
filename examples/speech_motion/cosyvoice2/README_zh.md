# CosyVoice2 Stage 1：Speech + Text → Motion

本训练任务建立语音与面部动作的因果对应关系：输入完整文本和按 25 Hz
离散化的 CosyVoice2 speech token，逐帧自回归预测冻结 FSQ tokenizer 的
motion token，最后由冻结的 FSQ decoder 恢复连续动作。

## 1. 模型因果结构

训练序列固定为：

```text
<BOS> text tokens <TASK>
A1 M1 A2 M2 ... AT MT
```

- `A_t` 是已知 speech token，不计算 speech loss。
- `M_t` 是唯一预测目标。
- 模型在 `A_t` 之后预测 `M_t`，可以看到当前语音和历史动作。
- `M_t` 被送回 Qwen2 后才读入 `A_(t+1)`，不存在未来语音泄漏。
- 文本提供语义/情绪条件，但主时间对应关系来自 25 Hz speech token。
- 使用时间错位 5/12/25 帧的负样本同步损失，迫使 speech/motion 同时刻
  表示比错位表示更接近。
- 训练时随机遮蔽 15% 历史 motion 输入，降低模型只复制上一帧而忽略语音的
  风险；验证和推理时不遮蔽。

## 2. 为什么首版使用 FSQ decoder，而不是 Flow Matching/VAE

当前 tokenizer 是因果编码器 + FSQ + 因果 decoder，不是概率 VAE。AR 模型
学习的是离散 token 分类；冻结 FSQ decoder 与这些 token 的语义严格对应，
因此它是第一版最可验证的 decoder。Flow Matching 可以在以后用于连续残差
细化，但会引入第二套生成目标，不能替代 motion-token CE 对音频—动作对应
关系的验证。

## 3. 标准训练记录

```json
{
  "id": "gpt4o_3_angry_verse",
  "text": "The storm clouds GATHERED ferociously over the horizon.",
  "text_token": [1, 2],
  "speech_token": "/path/item.speech_token.npy",
  "motion_token": "/path/item.motion_token.npy",
  "motion_tokenizer_contract_sha256": "..."
}
```

训练过程中不加载 motion tokenizer；token 必须预先生成，并通过包含 config、
checkpoint SHA-256、词表、输入维度、25 FPS 和每帧一 token 的 contract 验证。

## 4. 数据准备

先把服务器当前的 `metadata/{emotion}.jsonl` 转成显式绝对路径，并按情绪
分层、SHA-256 确定性划分 95% train / 5% CV：

```bash
python -m tools.prepare_emovoice_speech_motion_manifest \
  --dataset-root /mnt/data/share/wangkuang/datasets/EmoVoice-Face \
  --output-dir data/emovoice_manifest \
  --cv-ratio 0.05 --seed 1986
```

先用官方 CosyVoice2 tokenizer 生成 text/speech token。24 kHz EmoVoice WAV
会显式重采样到 16 kHz：

```bash
python -m tools.tokenize_speech_motion_audio \
  --onnx-path pretrained_models/CosyVoice2-0.5B/speech_tokenizer_v2.onnx \
  --qwen-token-path pretrained_models/CosyVoice2-0.5B/CosyVoice-BlankEN \
  --input data/emovoice_manifest/train.jsonl \
  --output data/train.speech.jsonl \
  --token-dir data/tokens/speech/train
```

用服务器现有 61D、vocab=1000 的因果 FSQ checkpoint 离线生成 motion token：

```bash
python -m tools.tokenize_emovoice_causal_fsq \
  --input data/train.speech.jsonl \
  --output data/train.tokenized.jsonl \
  --token-dir data/tokens/motion/train \
  --tokenizer-source /path/to/Face_Tokenizer-main \
  --config /path/to/arkit_61d_causal_fsq.yaml \
  --checkpoint /path/to/best.pt \
  --input-dim 61
```

当前 EmoVoice 数据的后 9D 在全部 3,648,184 帧中恒为零；因此这个 checkpoint
只能用于验证 52D 有效表情的 speech→motion 主链路。接入有效头眼数据后必须
重训 tokenizer、生成新 contract 和全部 motion token，禁止混用旧 token。

最终质量门：

```bash
python -m tools.prepare_speech_motion_stage1 \
  --train-input data/train.tokenized.jsonl \
  --cv-input data/val.tokenized.jsonl \
  --motion-tokenizer-contract data/motion_tokenizer_contract.json \
  --output-dir data/speech_motion_stage1
```

speech/motion 只允许差 0 或 1 帧并裁剪到公共长度；超过一帧即拒绝，不允许
用未来帧填补。

完整 EmoVoice 数据也可以使用可断点续跑脚本：

```bash
DATASET_ROOT=/path/to/EmoVoice-Face \
PRETRAINED_MODEL_DIR=/path/to/CosyVoice2-0.5B \
TOKENIZER_SOURCE=/path/to/Face_Tokenizer-main \
TOKENIZER_CONFIG=/path/to/arkit_61d_causal_fsq.yaml \
TOKENIZER_CHECKPOINT=/path/to/best.pt \
EXTRA_PYTHONPATH=/path/to/isolate/tokenizer/dependencies \
PYTHON_BIN=/path/to/python \
bash examples/speech_motion/cosyvoice2/preprocess_emovoice.sh
```

脚本固定使用官方 CosyVoice2 speech tokenizer、25 FPS 单层 FSQ（每帧一个
motion token），最后执行严格的 0–1 帧对齐检查。已存在且通过词表/长度校验
的 `.npy` token 会被复用。

## 5. 训练

```bash
export PRETRAINED_MODEL_DIR=$PWD/pretrained_models/CosyVoice2-0.5B
export PREPARED_DATA_DIR=$PWD/data/speech_motion_stage1
export OUTPUT_DIR=$PWD/exp/speech_motion_stage1
NUM_GPUS=1 bash examples/speech_motion/cosyvoice2/run_local.sh
```

完整 EmoVoice 数据建议使用会保存代码 commit、数据质量报告和 tokenizer
contract 的入口：

```bash
PRETRAINED_MODEL_DIR=/path/to/CosyVoice2-0.5B \
PREPARED_DATA_DIR=/path/to/emovoice_stage1/prepared \
OUTPUT_DIR=exp/emovoice_speech_text_to_motion_stage1 \
PYTHON_BIN=/path/to/python \
bash examples/speech_motion/cosyvoice2/train_emovoice.sh
```

当前 `train.list`/`cv.list` 各只引用一个 JSONL，因此默认
`NUM_WORKERS=0`。官方 `DataList` 在 list entry 数少于 worker 数时会复制 entry；
此处设置多 worker 会让同一个 epoch 重复读取完整 JSONL。只有先把 manifest
切成不少于 worker 数的独立 shard 后，才可提高 `NUM_WORKERS`。

前 2 epoch 冻结 Qwen2 和完整 speech 路径，只训练 motion embedding/head、
control 和 modality embedding；之后打开 Qwen2 rank-16 LoRA。speech tokenizer、
speech embedding/head、FSQ tokenizer 始终冻结。

## 6. 推理

```python
runtime = SpeechTextToMotionRuntime(
    lm=model,
    text_tokenizer=text_tokenizer,
    speech_tokenizer=speech_tokenizer,
    motion_tokenizer=frozen_causal_fsq,
)
for chunk in runtime.generate_motion(wav, text, mode="stream"):
    render(chunk["motion_chunk"], chunk["timestamps"])
```

输出每秒 25 帧。离线模式一次返回完整序列，流式接口按 25 帧分块；当前实现
需要完整 WAV 完成 speech tokenization，真正在线增量 speech tokenizer 可在
主链路验证后接入。
