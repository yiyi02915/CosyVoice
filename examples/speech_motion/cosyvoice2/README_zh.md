# CosyVoice2 Stage 1：Text + Audio → 52D Motion

本任务使用完整文本和 25 Hz 音频条件生成前 52 维 ARKit 表情。现有 61D
因果 FSQ tokenizer 保持冻结；其后 9 维在当前数据中恒为零，因此不参与训练、
评估或输出。

## 1. 因果结构

每三个 40 ms 音频帧构成一个块：

```text
<BOS> text <TASK>
[A1 A2 A3 Q1 Q2 Q3 M1 M2 M3]
[A4 A5 A6 Q1 Q2 Q3 M4 M5 M6] ...
```

- `A` 是已知 CosyVoice2 speech token，并融合冻结 HuBERT 和 prosody。
- `Q1/Q2/Q3` 在一次 Qwen forward 中并行预测当前三枚 FSQ motion token。
- `M1/M2/M3` 只作为下一块的动作历史，不重复计算 loss。
- 最早的动作最多读取两帧未来音频，算法 lookahead 固定为 80 ms。
- 当前块的三个 query 全部位于当前块 motion 之前，不存在未来 motion 泄漏。
- 尾块使用真实长度 mask，不补未来帧。

每帧音频条件为：

```text
CosyVoice speech embedding
+ frozen facebook/hubert-base-ls960 feature
+ [logF0, log-RMS, voiced, delta-RMS]
+ gated full-text semantic vector
```

文本以 30% 概率整体 dropout，音频不 dropout，避免模型只依赖文本。

## 2. 数据契约

原始 EmoVoice 记录仍为：

```json
{
  "key": "gpt4o_3_angry_verse",
  "text": "The storm clouds GATHERED ferociously over the horizon.",
  "emotion": "angry",
  "wav_path": "angry/gpt4o_3_angry_verse.wav",
  "motion_path": "angry/gpt4o_3_angry_verse_25HZ.csv"
}
```

离线准备后的训练记录增加：

```json
{
  "text_token": [1, 2],
  "speech_token": [1553, 1029],
  "motion_token": [267, 458],
  "motion_52": "/path/item.motion52.npy",
  "hubert_feature": "/path/item.hubert.npy",
  "prosody": "/path/item.prosody.npy",
  "loss_scale": 1.5,
  "motion_tokenizer_contract_sha256": "..."
}
```

规则：

- speech、motion token、HuBERT、prosody、motion52 只允许相差一帧并裁剪。
- 差异超过一帧直接拒绝，不进行未来填补。
- 训练随机裁剪 96 帧，并提供最多 24 枚裁剪点之前的 motion history。
- CV 使用确定性的中心裁剪。
- 训练集按 emotion 做逆平方根加权；各情绪动作能量最高四分位再乘 1.5。
- `token_stats.json` 保存完整 1000 类计数，训练 CE 权重限制在 `[0.5,2.0]`。

## 3. 数据准备

以下命令依次完成 manifest、CosyVoice speech token、冻结 FSQ token、HuBERT/
prosody/motion52 缓存和最终质量检查：

```bash
DATASET_ROOT=/path/to/EmoVoice-Face \
PRETRAINED_MODEL_DIR=/path/to/CosyVoice2-0.5B \
TOKENIZER_SOURCE=/path/to/Face_Tokenizer-main \
TOKENIZER_CONFIG=/path/to/arkit_61d_causal_fsq.yaml \
TOKENIZER_CHECKPOINT=/path/to/best.pt \
HUBERT_BACKEND=torchaudio \
PYTHON_BIN=/path/to/python \
bash examples/speech_motion/cosyvoice2/preprocess_emovoice.sh
```

默认使用 `torchaudio.pipelines.HUBERT_BASE`（LS960），从 PyTorch 官方模型站缓存。
如已有 Hugging Face 本地目录，可改用 `HUBERT_BACKEND=transformers` 并通过
`HUBERT_MODEL` 指向该目录。HuBERT 只在离线阶段运行，特征以 float16 `.npy`
缓存；训练过程不加载或更新 HuBERT。FSQ tokenizer 同样只参与离线 token 化和
推理解码，不进入优化器。

如果 speech/motion token 已经准备完成，可跳过重复 token 化，直接缓存特征、验证
manifest 并开始训练：

```bash
TOKENIZED_DATA_DIR=$PWD/data/emovoice_stage1 \
PRETRAINED_MODEL_DIR=$PWD/pretrained_models/CosyVoice2-0.5B \
CHECKPOINT=$PWD/exp/emovoice_speech_text_to_motion_stage1_run2/epoch_19_whole.pt \
OUTPUT_DIR=$PWD/exp/emovoice_block_stage1 \
PYTHON_BIN=/path/to/cosyvoice/bin/python \
TORCH_HOME=/path/to/torch_cache \
bash examples/speech_motion/cosyvoice2/train_from_tokenized.sh
```

## 4. AR 训练

总损失：

```text
weighted token CE
+ 0.5 * 52D Huber
+ 0.25 * velocity L1
+ 0.1 * acceleration L1
+ 0.05 * contextual audio-motion InfoNCE
```

Jaw 和 mouth 相关通道的 Huber 权重为 2；blink 不额外加权。前两 epoch 冻结
Qwen/LoRA，只训练新模块；之后打开 rank-16 LoRA。epoch 16–19 对上一块使用
两遍 forward，将预测历史概率从 5% 线性提高到 20%。

从旧 epoch 19 迁移时必须重置训练 step/epoch；模型权重会迁移，旧优化器进度不会
沿用：

```bash
PRETRAINED_MODEL_DIR=$PWD/pretrained_models/CosyVoice2-0.5B \
PREPARED_DATA_DIR=$PWD/data/emovoice_stage1/prepared \
CHECKPOINT=$PWD/exp/emovoice_speech_text_to_motion_stage1_run2/epoch_19_whole.pt \
OUTPUT_DIR=$PWD/exp/emovoice_block_stage1 \
NUM_GPUS=1 NUM_WORKERS=0 \
bash examples/speech_motion/cosyvoice2/train_emovoice.sh
```

训练使用 AdamW、3% warmup、cosine decay、bf16、gradient clip 1.0。旧 checkpoint
的 Qwen、LoRA、speech/motion embedding 和 motion head 会复用；query、音频融合、
连续头与新同步头从头训练。

## 5. 严格 AR 评估与 Refiner

先用严格 AR 生成 cache。评估工具读取真实 motion52，而不是只和 tokenizer 重建
结果比较：

```bash
python -m tools.evaluate_speech_motion_generation \
  --config examples/speech_motion/cosyvoice2/conf/stage1.yaml \
  --checkpoint exp/emovoice_block_stage1/epoch_19_whole.pt \
  --qwen-pretrain-path pretrained_models/CosyVoice2-0.5B/CosyVoice-BlankEN \
  --manifest data/emovoice_stage1/prepared/cv.jsonl \
  --token-stats-path data/emovoice_stage1/prepared/token_stats.json \
  --tokenizer-source /path/to/Face_Tokenizer-main \
  --tokenizer-config /path/to/arkit_61d_causal_fsq.yaml \
  --tokenizer-checkpoint /path/to/best.pt \
  --refiner-cache-dir exp/emovoice_block_stage1/refiner_cache \
  --output exp/emovoice_block_stage1/strict_ar.json \
  --limit 0
```

冻结 AR 后训练单步因果 TCN refiner：

```bash
python -m cosyvoice.bin.train_speech_motion_refiner \
  --manifest exp/emovoice_block_stage1/refiner_cache/refiner_manifest.jsonl \
  --output exp/emovoice_block_stage1/refiner.pt \
  --steps 5000 --lr 2e-4
```

Refiner 输入 70% 严格 AR 解码结果、30% 真实 token 解码结果，只预测 52D residual。
它不读取未来 decoded motion，也不修改 FSQ tokenizer。

## 6. 推理接口

```python
runtime = SpeechTextToMotionRuntime(
    lm=model,
    text_tokenizer=text_tokenizer,
    speech_tokenizer=speech_tokenizer,
    motion_tokenizer=frozen_fsq,
    audio_feature_extractor=hubert_prosody_extractor,
    motion_refiner=refiner,  # 未通过验证门时设为 None
)

for chunk in runtime.generate_motion(wav, text, mode="stream"):
    # motion_chunk: [N,52], timestamps: N / 25 seconds
    render(chunk["motion_chunk"], chunk["timestamps"])
```

默认 greedy。`top_k=5, temperature=0.8` 仅作为消融，只有动作动态改善且 MAE
退化不超过 5% 时才开放。后 9D 将在独立阶段使用真实头眼数据建模。
