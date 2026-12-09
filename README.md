# MIRD: Multimodal Implicit Reasoning Distillation for Efficient Sarcasm Detection

Sarcasm often hinges on a contradiction between what an image shows and what
the accompanying text says - a judgement that needs pragmatic reasoning rather
than plain feature fusion. This repository distils that reasoning from a large
language model (LLM) into a small language model (SLM), and then reads the
verdict straight out of the SLM's hidden state. **Nothing is generated at
inference time**, which gives state-of-the-art accuracy at roughly **30x lower
latency** than generative LLM-based detectors.

<p align="center">
  <img src="assets/introduction.png" width="80%">
</p>

## How it works

1. **Perception network (stage 1).** CLIP, BERT and an ImageNet ResNet-50 each
   look at a post; several attention blocks interleave the three views into
   one fused vector, which a linear head classifies.
2. **Bridge (stage 2).** A two-layer MLP maps the fused vector into the
   embedding space of the SLM, where it is placed in front of the text as a
   soft prompt.
3. **Rationale tuning (stage 3a).** A LoRA adapter teaches the SLM to write
   the analysis of a post, next to a binary head that classifies from the bare
   prompt.
4. **Preference distillation (stage 3b).** A teacher LLM (GPT-4o-mini) supplies
   a winning chain of thought for every post together with three deliberately
   defective ones: a missing modality, a distorted angle and broken logic. A
   DPO-style loss acts directly on the SLM's implicit reasoning state, so the
   model learns where and why an analysis fails; the three negative kinds are
   weighted by how poorly the model currently ranks them.
5. **Implicit adaptation (stage 4).** A second adapter sees only the prompt and
   is trained to reproduce the last-token state that the stage-3b adapter
   reaches after reading prompt and rationale. A class head on top of that
   state replaces text generation.

<p align="center">
  <img src="assets/framework.png" width="100%">
</p>

## Results

| Model | MMSD Acc (%) | MMSD F1 (%) | MMSD2.0 Acc (%) | MMSD2.0 F1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| Qwen2.5-0.5B | 92.54 | 90.42 | 90.79 | 89.25 |
| **Qwen2.5-7B** | **93.96** | **92.41** | **91.89** | **90.56** |



## Efficiency

Reading a dense reasoning state instead of generating text cuts the inference
time by about **30x** for every backbone size (for Llama-3-8B: 211.5s down to
5.4s per 100 samples on MMSD).

<p align="center">
  <img src="assets/latency.png" width="90%">
</p>

## Getting started

### 1. Environment

```bash
conda create -n sarcasm-distill python=3.10
conda activate sarcasm-distill
pip install -r requirements.txt
```

Everything runs on a single 24 GB GPU (for example an RTX 4090).

### 2. Data

The experiments use the **MMSD**, **MMSD2.0** and **RedEval** benchmarks. Put
the data and the models next to the entry scripts, inside `src/`; images are
named `{id}.jpg` after the ids in the JSON files.

```
src/
├── MMSD2.0dataset/data/
│   ├── text_json_final/
│   │   ├── train.json / valid.json / test.json
│   │   ├── train_reasoning.json / valid_reasoning.json
│   │   └── train_reasoning_with_negatives.json / valid_reasoning_with_negatives.json
│   └── dataset_image/
├── MMSD2.0-main/openai/clip-vit-base-patch32/   # CLIP processor
├── MMSD2.0-main/bert-base-uncased/             # BERT weights and tokenizer
└── qwen_path/                                  # local Qwen2.5-7B (or 0.5B) checkpoint
```

`*_reasoning.json` holds a chain of thought per post (stages 2 and 3a) and
`*_reasoning_with_negatives.json` the preference data - the winning chain of
thought plus the three defective ones written by GPT-4o-mini (stages 3b and 4).

### 3. Code layout

```
src/
├── step1_perception_pretrain.py      # entry script of every stage
├── step2_bridge_alignment.py
├── step3a_rationale_tuning.py
├── step3b_preference_distill.py
├── step4_implicit_adaptation.py
├── step4_test_inference.py
└── sarcasm_distill/
    ├── paths.py          # data locations and artifact names
    ├── prompts.py        # instruction templates and fallback rationales
    ├── options.py        # command line groups shared by the scripts
    ├── settings.py       # dimensions of bridge and LoRA adapters
    ├── datasets.py       # JSON splits and batch collation
    ├── detector.py       # perception network and reasoning detector
    ├── builders.py       # detector assembly around a 4-bit LM
    ├── runtime.py        # logging, seeding, device selection, run tracking
    ├── training.py       # optimiser and schedule
    ├── packing.py        # padding images of different sizes
    └── modules/
        ├── vision.py     # ResNet stages and position encodings
        ├── fusion.py     # attention blocks between the views
        ├── bridge.py     # multimodal vector -> LM embedding space
        ├── heads.py      # heads on top of a pooled LM state
        └── language.py   # LM wrapper, LoRA helpers, text batch preparation
```

### 4. Training

Run the commands from inside `src/`. Each stage reads what the previous ones
wrote and stores its own results in `../output_dir/`.

**Stage 1 - perception pre-training**

```bash
python step1_perception_pretrain.py \
    --gpus 0 \
    --epochs 10 \
    --batch_size 32 \
    --lr 5e-4 \
    --save_dir ../output_dir/step1_perception
```

**Stage 2 - bridge alignment**

```bash
python step2_bridge_alignment.py \
    --gpus 0 \
    --encoder_weights ../output_dir/step1_perception/encoder_best.pth \
    --lm_path /path/to/Qwen2.5-7B \
    --epochs 5 \
    --batch_size 8 \
    --save_dir ../output_dir/step2_bridge
```

**Stage 3a - rationale tuning**

```bash
python step3a_rationale_tuning.py \
    --gpus 0 \
    --encoder_weights ../output_dir/step1_perception/encoder_best.pth \
    --bridge_weights ../output_dir/step2_bridge/bridge_best.pth \
    --lm_path /path/to/Qwen2.5-7B \
    --epochs 5 \
    --batch_size 4 \
    --grad_accum 4 \
    --save_dir ../output_dir/step3a_rationale
```

**Stage 3b - preference distillation**

```bash
python step3b_preference_distill.py \
    --gpus 0 \
    --batch_size 4 \
    --grad_accum 4 \
    --workers 4 \
    --lm_path /path/to/Qwen2.5-7B \
    --rationale_adapter ../output_dir/step3a_rationale/rationale_adapter \
    --encoder_weights ../output_dir/step1_perception/encoder_best.pth \
    --bridge_weights ../output_dir/step2_bridge/bridge_best.pth \
    --train_preference_file ./MMSD2.0dataset/data/text_json_final/train_reasoning_with_negatives.json \
    --valid_preference_file ./MMSD2.0dataset/data/text_json_final/valid_reasoning_with_negatives.json \
    --save_dir ../output_dir/step3b_preference \
    --epochs 5 \
    --beta 0.1
```

**Stage 4 - implicit adaptation**

```bash
python step4_implicit_adaptation.py \
    --gpus 0 \
    --lm_path /path/to/Qwen2.5-7B \
    --epochs 5 \
    --rationale_adapter ../output_dir/step3a_rationale/rationale_adapter \
    --teacher_adapter ../output_dir/step3b_preference/critic_adapter_best \
    --save_dir ../output_dir/step4_implicit
```

To continue an interrupted stage 3a, point `--resume_dir` at its output folder;
the latest epoch checkpoint is picked up automatically.

### 5. Inference

```bash
python step4_test_inference.py \
    --gpus 0 \
    --lm_path /path/to/Qwen2.5-7B \
    --encoder_weights ../output_dir/step1_perception/encoder_best.pth \
    --bridge_weights ../output_dir/step2_bridge/bridge_best.pth \
    --rationale_adapter ../output_dir/step3a_rationale/rationale_adapter \
    --student_adapter ../output_dir/step4_implicit/student_adapter_best \
    --decision_head ../output_dir/step4_implicit/decision_head_best.pth \
    --test_file ./MMSD2.0dataset/data/text_json_final/test.json
```

