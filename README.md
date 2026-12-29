<div align="center">

<h1>DiffusionVL: Translating Any Autoregressive Models into <br> Diffusion Vision Language Models</h1>

**_SOTA dVLM Performance with <5% Data & 2.0× Inference Speedup!_**

[Lunbin Zeng](https://github.com/xiazhi1)<sup>1,\*</sup>, [Jingfeng Yao](https://github.com/JingfengYao)<sup>1,\*</sup>, [Bencheng Liao](https://github.com/LegendBC)<sup>1</sup>, [Hongyuan Tao](https://github.com/Hongyuan-Tao)<sup>1</sup>, [Wenyu Liu](https://scholar.google.com/citations?user=D7jDk7gAAAAJ&hl=en)<sup>1</sup>, [Xinggang Wang](https://xwcv.github.io)<sup>1, :email:</sup>

<sup>1</sup>Huazhong University of Science and Technology

<sup>*</sup>equal contribution, <sup>:email:</sup>corresponding author, xgwang@hust.edu.cn

[![arXiv](https://img.shields.io/badge/arXiv-DiffusionVL-b31b1b.svg)](https://arxiv.org/abs/2512.15713) <a href="https://huggingface.co/collections/hustvl/diffusionvl"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-blue" alt="Hugging Face"></a>

</div>

## 📰 News

- **[2025.12.25]** 🎄 We have completed our release plan ahead of schedule. **DiffusionVL is now fully open-sourced.** Merry Christmas to the community!
- **[2025.12.18]** 🎉 Our paper **DiffusionVL** is released on arXiv! We also release the DiffusionVL models translated from Qwen2.5VL on Hugging Face.

## 🚀 Release Plan
- [x]  Release paper
- [x]  Release DiffusionVL model weights (translated from AR-VLMs)
- [x]  Release DiffusionVL model weights (translated from AR-LMs)
- [x]  Release evaluation code
- [x]  Release training code

## 📄 Introduction

The diffusion paradigm has emerged as a promising alternative to autoregressive (AR) models, offering the potential for efficient parallel decoding. However, existing diffusion vision language models (dVLMs) largely lag behind mainstream autoregressive vision language models in performance, primarily due to the capability limitations of their base diffusion language models.

DiffusionVL bridges this gap by answering a fundamental question: ***Can we directly translate any existing autoregressive models into powerful diffusion vision language models?*** We propose a diffusion finetuning framework that "translates" any pretrained AR model into a diffusion vision language model through a simple paradigm shift and modality shift. Unlike prior dVLMs restricted by fixed generation lengths, DiffusionVL introduces a novel block decoding strategy. This allows for arbitrary-length generation and KV-cache reuse. With this integrated design, despite training with less than 5% of the training data required by previous methods, DiffusionVL translated from AR-VLMs achieves a state-of-the-art performance among exsiting dVLMs and delivers a 2.0× inference speedup.

## ✨ Highlights

- **Universal Translation Framework:** Translate any AR models into dVLMs with a simple yet effective approach.

- **Superior Performance:** Achieve SOTA dVLM performance using <5% training data (738K vs 16.5M samples).

- **2.0× Faster Inference:** Block decoding strategy enables KV-cache reuse and 2.0× speedup over previous dVLMs.

<div align="center">
<img src="assets/benchmark.png" alt="Benchmark Image" width="800">
<img src="assets/framework.png" alt="Framework" width="800">
</div>

## 🚀 Get Started

| Document | Description |
| :--- | :--- |
| [Installation](docs/INSTALLATION.md) | Environment setup, data and model preparation |
| [Training & Evaluation](docs/TRAINING_EVALUATION.md) | Train and evaluate DiffusionVL models |
| [Inference](docs/INFERENCE.md) | Quick inference with pre-trained models |


## 训练、推理与评测全流程

**准备训练数据和自回归模型 → 转换为 DiffusionVL → BD3-LM 微调 → 打包自包含检查点 → 推理与评测。**

以下以 Qwen3-VL 为例。请在仓库根目录执行命令，并将示例路径替换为实际路径。

### 1. 准备环境和数据

```bash
python3 -m venv .venv
source .venv/bin/activate
bash init_env.sh
```

训练数据使用 ShareGPT 格式的 JSON 数组。`IMAGE_FOLDER` 是 JSON 中相对图片路径的基准目录。训练集与评测集应分开准备。

```json
[
  {
    "id": "example-001",
    "image": "images/example.jpg",
    "conversations": [
      {"from": "human", "value": "<image>\n这辆车是什么颜色？"},
      {"from": "gpt", "value": "红色。"}
    ]
  }
]
```

LLaVA 数据集的下载方式和目录结构见[安装指南](docs/INSTALLATION.md)。

### 2. 转换基座模型并微调

```bash
AR_MODEL=/path/to/Qwen3-VL-4B-Instruct
DIFFUSION_BASE=/path/to/Qwen3-VL-4B-DiffusionVL
RUN_NAME=qwen3vl-bd3lm

python scripts/diffusionvl_prepare/convert_qwen3vl_to_diffusionvl.py \
  --source_path "$AR_MODEL" --dest_path "$DIFFUSION_BASE"
```

编辑 [Qwen3-VL 训练脚本](train/scripts/diffusionvl_qwen3vl_finetune.sh)，将 `PRETRAINED_CHECKPOINT` 指向转换后的模型目录，再设置 `DATA_PATH`、`IMAGE_FOLDER` 和 `OUTPUT_DIR`。如果机器的网卡名与脚本配置不同，请同步调整 `NCCL_SOCKET_IFNAME`。

```bash
# 单机 8 张 GPU，扩散块大小为 8
(cd train && bash scripts/diffusionvl_qwen3vl_finetune.sh 1 8 "$RUN_NAME" 8)
```

训练产物保存在 `OUTPUT_DIR/RUN_NAME`。如果该目录下已有 `checkpoint-*`，训练会自动续跑。从头启动时，请使用新的运行名称。

OpenPangu-VL 使用[对应的转换脚本](scripts/diffusionvl_prepare/convert_openpanguvl_to_diffusionvl.py)和[训练脚本](train/scripts/diffusionvl_openpanguvl_finetune_dvlm_distill_20k.sh)。训练脚本支持通过环境变量设置 `PRETRAINED_CHECKPOINT`、`DATA_PATH`、`IMAGE_FOLDER` 和 `OUTPUT_ROOT`。Transformers 5.x 环境和模型专用配置见 [OpenPangu-VL 操作指南](.agents/skills/diffusionvl-train/SKILL.md#openpangu-vl-convert--train--package--infer)。

### 3. 打包训练检查点并推理

将 `CKPT` 指向训练的最终输出目录，或需要评测的某个 `checkpoint-N`。打包会在该目录内补齐模型代码和处理器配置。OpenPangu-VL 使用 `--variant openpangu_vl`。

```bash
CKPT=/path/to/outputs/qwen3vl-bd3lm/checkpoint-1000

python scripts/diffusionvl_prepare/add_self_contained_to_ckpt.py \
  --ckpt_path "$CKPT" --variant qwen3vl --backfill_from "$AR_MODEL"

CUDA_VISIBLE_DEVICES=0 python infer_self_contained.py \
  --model_path "$CKPT" --image_path /path/to/example.jpg \
  --question "请描述这张图片。" --gen_length 128 --steps 8 --temperature 0
```

先用单图推理确认模型能正常生成回答。若要批量生成并保存为 JSONL，运行[批量推理脚本](infer_self_contained_batch.py)，通过 `--data_path` 指定输入 JSON，通过 `--output_path` 指定输出文件。输入中每条样本的 `image` 字段应为字符串。

### 4. 评测打包后的模型

**Qwen3-VL 和 OpenPangu-VL** 的医学评测可通过 MedEvalKit 运行。将 `EVALKIT` 设为本地 MedEvalKit 仓库路径，将 `DATASETS_PATH` 设为已准备好的评测数据根目录。启动脚本使用本仓库的 `.venv/bin/python`。

```bash
EVALKIT=/path/to/MedEvalKit_v2 DATASETS_PATH=/path/to/benchmark-data \
BASE="$PWD/outputs/medeval" RUN_NAME="$RUN_NAME" RUN_DIR="$CKPT" \
GPUS=0 DATASETS="SLAKE" EVAL_MODE=hf EVAL_BATCH_SIZE=1 \
  bash .agents/skills/diffusionvl-train/scripts/openpangu_eval_stage.sh
```

上述命令会生成 `outputs/medeval/eval_<run-name>.yaml`，评测结果保存在 `outputs/medeval/eval_results/<run-name>/`。有空闲 GPU 时，可设 `EVAL_MODE=ragged` 启用连续批处理。比较分数时，请记录检查点、评测后端、数据集和解码参数。

MMMU、ChartQA 等通用基准可参考[训练与评测指南](docs/TRAINING_EVALUATION.md)，其中包含 Qwen2.5-VL、Qwen 和 LLaDA 变体的 lmms-eval 入口。其他模型的转换和推理方式见[全流程指南](README_WORKFLOW.md)。使用 SGLang 进行评测的配置见 [SGLang 指南](sglang_adapter/sg101/README.md)。

## ❤️ Acknowledgements

This repo is mainly built on [Qwen2.5-VL](https://github.com/QwenLM/Qwen3-VL), [LLaDA-V](https://github.com/ML-GSAI/LLaDA-V), [BD3LMs](https://github.com/kuleshov-group/bd3lms) and [SDAR](https://github.com/JetAstra/SDAR), [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval). We thank the authors for their open-source contributions.

## 📝 Citation
If you find our work useful, please cite our paper:
```
@misc{zeng2025diffusionvltranslatingautoregressivemodels,
      title={DiffusionVL: Translating Any Autoregressive Models into Diffusion Vision Language Models},
      author={Lunbin Zeng and Jingfeng Yao and Bencheng Liao and Hongyuan Tao and Wenyu Liu and Xinggang Wang},
      year={2025},
      eprint={2512.15713},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2512.15713},
}
```
