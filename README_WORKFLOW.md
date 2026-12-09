# DiffusionVL 全流程指南:模型转换 → 训练 → 推理 → 评测

本文件描述在本地仓库中把一个 AR 模型(如 Qwen2.5-VL / Qwen3-VL / Qwen3.5)转换为 DiffusionVL(BD3-LM 块扩散)模型,并完成训练、推理、评测的完整流程。

```
AR checkpoint (HuggingFace)
        │  ① scripts/diffusionvl_prepare/convert_*.py   权重重排 → DiffusionVL 布局
        ▼
DiffusionVL 格式 checkpoint
        │  ② train/scripts/*_finetune.sh                BD3-LM 扩散微调
        ▼
训练产出 (trainer 只写权重 + tokenizer)
        │  ③ scripts/diffusionvl_prepare/add_self_contained_to_ckpt.py
        │     或 convert_diffusionvl_to_hf_release.py   补齐自包含推理/发布所需文件
        ▼
可推理 checkpoint ──→ ④ infer*.py 推理 / ⑤ eval/scripts/*.sh lmms-eval 评测
```

## 支持的模型族

| `force_model_type` / model_type | 结构 | 转换脚本 |
| :--- | :--- | :--- |
| `diffusionvl_qwenvl` | Qwen2.5-VL 内置视觉塔 + BD3-LM | `convert_qwen2.5vl_to_diffusionvl.py` |
| `diffusionvl_qwen3vl` | Qwen3-VL 内置视觉塔 + DeepStack + BD3-LM | `convert_qwen3vl_to_diffusionvl.py` |
| `diffusionvl_qwen3_5` | Qwen3.5 混合骨干(Gated DeltaNet + full attention)+ BD3-LM | `convert_qwen3_5_to_diffusionvl.py` |
| `diffusionvl_openpanguvl` | OpenPangu-VL-7B(34 层、biased QKV、交错 MRoPE `[10,27,27]`、双分支 merger 视觉塔)+ BD3-LM | `convert_openpanguvl_to_diffusionvl.py` |
| `diffusionvl_qwen` | 外挂 SigLIP2 + Qwen2.5 + BD3-LM | 无需转换(直接下载 Qwen2.5-7B-Instruct) |
| `llava_llada_bd3lm` | 外挂 SigLIP2 + LLaDA-8B + BD3-LM | 无需转换 |
| `llava_qwen` | SigLIP2 + Qwen2.5(AR 基线) | 无需转换 |

---

## 0. 环境安装

```bash
conda create -n diffusionvl python=3.10 -y
conda activate diffusionvl
bash init_env.sh        # 安装 requirements.txt,并 pip install -e 安装 eval/lmms-eval 与 train
```

- 训练 Qwen3-VL 需要 `transformers >= 4.57.0`(包含 `Qwen3VLForConditionalGeneration`);Qwen3.5 需要 `transformers >= 5.13`(包含 `Qwen3_5ForConditionalGeneration`)。
- NPU(Ascend)训练需要 `DeepSpeed >= 0.16`(旧版在 ZeRO-3 初始化时会因 bf16/fp32 混合布局断言失败)。
- 数据准备(LLaVA-Pretrain / LLaVA-NeXT)见 `docs/INSTALLATION.md`。

---

## 1. 模型转换

转换只做**权重布局重排**,不改数值:把上游 HF checkpoint 的 key 映射到 DiffusionVL 的加载布局,并改写 `config.json`(`model_type`、`architectures`、`mm_*` 字段)。

### 1.1 Qwen2.5-VL → DiffusionVL

```bash
python scripts/diffusionvl_prepare/convert_qwen2.5vl_to_diffusionvl.py \
    --source_path /path/to/Qwen2.5-VL-7B-Instruct \
    --dest_path /path/to/Qwen2.5-VL-7B-Instruct-DiffusionVL
```

- `--source_path` 可为本地目录或 HF repo id(后者自动 `snapshot_download`)。
- 输出为旧版分离布局:`model.safetensors`(语言骨干,已含 visual merger 之外的全部 `model.*`)+ `vision_tower.safetensors` + `projector.safetensors` + `vision_config.json`。
- 自动跳过与 embedding 相tie的 `lm_head.weight`,避免 safetensors 重复张量报错。

### 1.2 Qwen3-VL / Qwen3.5 → DiffusionVL

```bash
python scripts/diffusionvl_prepare/convert_qwen3vl_to_diffusionvl.py \
    --source_path /path/to/Qwen3-VL-4B-Instruct --dest_path /path/to/Qwen3-VL-4B-DiffusionVL
# 可选 --emit-sidecars:额外输出旧版分离布局文件(默认关闭,避免视觉权重存两份)

python scripts/diffusionvl_prepare/convert_qwen3_5_to_diffusionvl.py \
    --source_path /path/to/Qwen3.5 --dest_path /path/to/Qwen3.5-DiffusionVL
```

- 这两个脚本不实例化上游模型,直接读 safetensors 重排 key,显存占用小。
- 输出为**合并分片布局**(与 HF Trainer 保存格式一致,因此"转换得到的 checkpoint"和"微调后的 checkpoint"可互换):
  - `model-00001-of-00002.safetensors`:语言骨干(`model.*` / `lm_head.*`)
  - `model-00002-of-00002.safetensors`:`model.vision_tower.vision_tower.*` + `model.mm_projector.merger.*`
  - `model.safetensors.index.json` + `config.json`(含 `mm_*` 字段)
- Qwen3.5 的 `mtp.*`(多 token 预测头)不迁移;Qwen3-VL 的 DeepStack、`pos_embed`、QK-norm 等新权重原样保留。

### 1.2b OpenPangu-VL → DiffusionVL

```bash
python scripts/diffusionvl_prepare/convert_openpanguvl_to_diffusionvl.py \
    --source_path /path/to/OpenPangu-VL-7B --dest_path /path/to/OpenPangu-VL-7B-AR2Diffusion
```

- 输出布局与 §1.2 相同:语言骨干 `model.*` / `lm_head.*`,视觉塔 `model.vision_tower.vision_tower.*`,投影 `model.mm_projector.merger.fc1.*`(SiLU + Linear(3584→4096, bias))。
- OpenPangu 与 Qwen 的关键差异(训练 / 推理两侧都已处理):
  - **图像格式**:原生为 `[unused18][unused19][unused20]` 三 token 包装,字面量 `<image>` 不是特殊 token。训练与推理统一把每张图展开成 `[45986, -200, 46007]`,并在 `-200` 处拼接视觉特征。
  - **image processor**:`OpenPanguVLImageProcessor` 输出 0–255 的原始 patch(宽 588,temporal_patch_size=1,按 merge 单元排序)+ `image_grid_thw=[1,gh,gw]`;归一化在模型侧做。基座里附带的 `preprocessor_config.json` 是 Qwen2VL 配方,**不能**直接沿用。
  - **token id**:image 46005、video 144208、mask 46014(`[unused21]`)、EOS 45892(`[unused10]`)、pad 2(`</s>`)。tokenizer 须保持 `add_bos_token=False` / `add_eos_token=False`,chat template 已自带 `<s>`。
  - **无 DeepStack / QK-norm / 滑窗**;q/k/v/o 带 bias;MRoPE 的 cos/sin 由 `OpenPanguVLRotaryEmbedding` 预先交错好,可直接用常规 `apply_rotary_pos_emb`。

### 1.3 训练产物的后处理(转换出来的"反向"工具)

| 脚本 | 用途 |
| :--- | :--- |
| `add_self_contained_to_ckpt.py --ckpt_path ... --variant qwen3vl\|qwen3_5\|openpangu_vl` | 给训练 checkpoint 打包成**自包含可推理**目录:拷入三个 `*_diffusionvl_*.py`(configuration/modeling/processing),写 `auto_map`,从基座补 `preprocessor_config.json` 等缺失文件,并把 `mm_vision_tower` 指回 checkpoint 自身。省略 `--variant` 时按 `config.json` 的 `model_type` 自动识别 |
| `convert_diffusionvl_to_hf_release.py --src_checkpoint_dir ... --dest_dir ... --remote_code_source ...` | 打包 HF 发布版:重新分片、去重 tie 的 `lm_head`、重写 config、拷 tokenizer/processor、捆绑 trust_remote_code 文件(Qwen2.5-VL 版) |
| `merge_split_ckpt_for_hf.py --ckpt_path ...` | 把旧版分离布局(4 个 safetensors)迁移到合并分片布局,仅需对旧 checkpoint 使用一次 |

**OpenPangu-VL 打包的额外行为**(`--variant openpangu_vl`):

- OpenPangu 没有 transformers 原生实现,所以除三个自包含文件外,还会把 `train/llava/model/openpangu_remote/` 下的 `configuration_openpangu_vl.py`、`modeling_openpangu_embedded.py`、`modeling_openpangu_vl.py`、`imageprocessor_openpangu_vl.py` **平铺**拷进 checkpoint 根目录(transformers 的动态模块加载器按 checkpoint 根目录解析同级相对 import,嵌套成子包会加载失败)。可用 `--vendor_dir` 指定其他来源。
- 修复旧训练产物的 config:`image_token_id` / `video_token_id` 为 null、`pad_token_id` 为 0 的,改成 46005 / 144208 / 2;`eos_token_id` 缺失时补 45892;`tie_word_embeddings=false`。
- 修复 tokenizer_config:`pad_token` 改回 `</s>`(旧通用流程会把它换成 `<unk>`),并固定 `add_bos_token=False` / `add_eos_token=False`。
- **重新生成** `preprocessor_config.json`(`OpenPanguVLImageProcessor` + `auto_map`),像素上限取自 `config.json` 的 `min_pixels` / `max_pixels`;**不会**从基座拷 Qwen2VL 版本。

---

## 2. 模型训练

### 2.1 数据格式(ShareGPT JSON)

```json
[
  {
    "id": "unique_id",
    "image": "path/to/image.jpg",
    "conversations": [
      {"from": "human", "value": "<image>\nDescribe this image."},
      {"from": "gpt",   "value": "This image shows..."}
    ]
  }
]
```

### 2.2 内置视觉塔系列(QwenVL / Qwen3-VL / Qwen3.5):一步微调

```bash
cd train
# 先编辑脚本头部的 TODO:PRETRAINED_CHECKPOINT / DATA_PATH / IMAGE_FOLDER / OUTPUT_DIR
bash scripts/diffusionvl_qwenvl_finetune.sh      <num_node> <gpu_num> <run_name> [block_size]
bash scripts/diffusionvl_qwen3vl_finetune.sh     <num_node> <gpu_num> <run_name> [block_size]
bash scripts/diffusionvl_qwen3_5_finetune.sh     <num_node> <gpu_num> <run_name> [block_size]
# OpenPangu-VL:脚本内路径指向 OpenPangu-VL-7B-AR2Diffusion,GPU_NUM 默认 4
bash scripts/diffusionvl_openpanguvl_finetune_dvlm_distill_20k.sh <num_node> <gpu_num> <run_name> [block_size] [epochs]
# 例:单机 8 卡,block size 8
bash scripts/diffusionvl_qwen3vl_finetune.sh 1 8 my_run 8
```

多机时在每个节点分别设置 `MASTER_ADDR / MASTER_PORT / RANK` 环境变量后用同一命令启动。

### 2.3 外挂 SigLIP 系列(Qwen / LLaDA-BD3LM / AR 基线):两阶段

```bash
cd train
# 阶段 1:预训练 projector
bash scripts/llava_pretrain.sh   1 8 pretrain_run     # 或 llada_pretrain.sh
# 阶段 2:微调(编辑 LLM_VERSION / VISION_MODEL_VERSION / PRETRAIN_MM_ADAPTER 等)
bash scripts/diffusionvl_qwen_finetune.sh      1 8 my_run
bash scripts/llava_llada_bd3lm_finetune.sh     1 8 my_run
bash scripts/llava_qwen_finetune.sh            1 8 my_run   # AR 基线
```

### 2.4 关键训练参数

| 参数 | 说明 |
| :--- | :--- |
| `--force_model_type` | 强制指定模型族(见上表),checkpoint 路径不含关键字时必需 |
| `--enable_bd3lm` | 开启 BD3-LM 块扩散训练目标 |
| `--bd3lm_block_size` | 块大小(默认 8),需整除 `model_max_length` |
| `--bd3lm_block_aligned_eos` | EOS 与块边界对齐 |
| `--mm_tunable_parts` | 可训练部分,默认 `mm_vision_tower,mm_mlp_adapter,mm_language_model` |
| `--mm_vision_tower_lr` | 视觉塔独立学习率(脚本中 2e-6,LLM 为 1e-5) |
| `--mm_projector_type` | `qwen_merger` / `qwen3_merger` / `qwen3_5_merger` / `openpangu_merger`,与模型族对应 |
| `--min_pixels` / `--max_pixels` | 图像像素范围。OpenPangu 下会同步写到训练用的 patch packer(之前只写进 config 而 packer 仍用默认值),并保存到 `config.json` 供推理沿用;不传 `--min_pixels` 时用默认 147456 |
| `--deepspeed` | 脚本默认 `scripts/zero3.json`(另有 zero2/offload 变体) |

参考配置:4 节点 × 8 卡,全局 batch 256(`per_device_train_batch_size=1` × `grad_accum=8`),lr 1e-5,cosine,1 epoch,bf16,`model_max_length=8192`。

### 2.5 变体脚本

- **NPU(Ascend)**:`diffusionvl_qwenvl_finetune_npu.sh` / `diffusionvl_qwen3vl_finetune_npu.sh` —— 用 HCCL 替代 NCCL、`torch_npu` 后端、关闭 TF32、attention 用 `eager`。
- **蒸馏 / 医疗数据**:`diffusionvl_qwen3vl_finetune_dvlm_distill.sh`(SLAKE+PATH_VQA+VQA_RAD+IU_XRAY 蒸馏数据)、`*_slake_distill[_thinking].sh`、`*_medical_mix_image.sh`,以及数据转换脚本 `convert_slake_to_sharegpt.py`、`convert_medical_image_train_to_sharegpt.py`。这些脚本内部写死了示例路径,使用前需修改。

### 2.6 训练产出

`trainer.save_model` 只写权重、index 和 tokenizer,**不含** image processor 配置和自包含代码 —— 推理/发布前需执行 §1.3 的后处理。

---

## 3. 推理

所有推理都通过 `model.generate(..., gen_length=, steps=, remasking_strategy="low_confidence_static")` 走 BD3-LM 块扩散采样(块间自回归 + 块内并行去噪,支持 KV cache 复用)。

### 3.1 官方 HF 发布模型(最简)

见 `docs/INFERENCE.md`:`AutoModelForCausalLM.from_pretrained("hustvl/DiffusionVL-Qwen2.5VL-7B", trust_remote_code=True)` + `AutoProcessor`,注意 DiffusionVL 不走 `processor(text=, images=)` 的 chat 快捷路径时用 tokenizer/image_processor 分开处理。

### 3.2 本仓库训练 checkpoint:infer.py(依赖 train 包)

```bash
python infer.py   # 编辑文件头部的 local_model_path / preprocessor_path / image_path / question
```

- 通过 `sys.path.insert(train)` + `import llava.model` 注册模型类(`model_type: diffusionvl_qwenvl / diffusionvl_qwen3vl`),无需 `trust_remote_code`。
- **image processor 必须从同代原始 checkpoint 加载**(Qwen2.5-VL patch_size=14,Qwen3-VL patch_size=16,跨代不兼容);或把 `preprocessor_config.json` 拷进 checkpoint 后指向自身。
- 建议单卡加载(代码里固定单 device,避免多卡 device_map 导致图像张量与视觉塔不在同一设备)。

### 3.3 自包含 checkpoint(标准 HF API + trust_remote_code)

先做一次后处理(§1.3),然后:

```bash
# 单样本
python infer_self_contained.py --model_path /path/to/ckpt --image_path img.jpg \
    --question "Describe this image." --gen_length 128 --steps 32 --temperature 0.0

# JSONL 批量:加载一次模型,逐条写 jsonl
python infer_self_contained_batch.py --jsonl data.jsonl --image_root ... --output out.jsonl ...

# GPU 打包批推理:按融合 prompt 长度分组,多条样本打包进一次 generate() 调用
python infer_self_contained_parallel.py ...
```

三者都会把 chat template 渲染出的图像占位符(Qwen 的 `<|vision_start|><|image_pad|><|vision_end|>`,OpenPangu 的 `[unused18][unused19][unused20]`)替换为 LLaVA 风格的 `<image>`(`IMAGE_TOKEN_INDEX=-200`)。OpenPangu 的 processor 另外直接接受这两种写法,并把每个占位符展开成 `[45986, -200, 46007]`;占位符数量与图片数不一致时会直接报错而不是悄悄丢图。

批推理的 padding 说明:BD3-LM 整批共享一个 prompt 长度,processor 总是右 padding。OpenPangu 版 `generate()` 会用展开后的 attention mask 屏蔽 pad 列,pad 位置的内容不会影响输出;但扩散块的边界是按整批共享的(padding 后的)prompt 长度对齐的,所以**同批里较短的样本与单独推理的去噪块划分不同,输出不保证逐 token 一致**。只有融合后长度相同的样本才与单独推理等价,`infer_self_contained_parallel.py` 正是按融合长度分桶后再打包(长度相同则无 pad)。需要与单条推理完全一致时用 `--batch_size 1`,或保证同批长度相同。

### 3.4 常用生成参数

| 参数 | 说明 | 常用值 |
| :--- | :--- | :--- |
| `gen_length` | 最大生成长度 | 128 |
| `steps` | 去噪步数 | 评测 8,自包含脚本默认 32 |
| `temperature` | 采样温度 | 0(贪心) |
| `remasking_strategy` | 重掩码策略 | `low_confidence_static` |

---

## 4. 评测

基于内置的 lmms-eval(`eval/lmms-eval`,模型接口在 `lmms_eval/models/llava_onevision_diffusionvl_{qwenvl,qwen}.py` 等,通过 `load_pretrained_model` 加载,**依赖 train 包已 pip install -e 安装**)。

### 4.1 跑评测脚本

```bash
cd eval
# 编辑脚本头部:
#   MODEL_PATHS=(...模型路径...)   OUTPUT_PATH="./eval_results"
#   TASK_NAMES="mmmu_val,mmstar,ai2d,mme,chartqa,..."
#   TOTAL_GPUS=8   BLOCK_SIZE=8   STEPS=8
bash scripts/diffusionvl_qwenvl.sh        # DiffusionVL-QwenVL(内置视觉塔)
bash scripts/diffusionvl_qwen.sh          # DiffusionVL-Qwen(外挂 SigLIP)
bash scripts/llava_llada_bd3lm.sh         # LLaVA-LLaDA-BD3LM
bash scripts/llava_qwen.sh                # AR 基线
```

脚本内部维护一个 (model × task) 队列,按 `TOTAL_GPUS` 调度,每个任务在单卡上执行:

```bash
CUDA_VISIBLE_DEVICES=$gpu accelerate launch --num_processes=1 -m lmms_eval \
    --model llava_onevision_diffusionvl_qwenvl \
    --model_args pretrained=$MODEL_PATH,conv_template=qwen_2_5,model_name=diffusionvl_qwenvl,enable_bd3lm=True,bd3lm_block_size=8 \
    --gen_kwargs '{"temperature":0,"gen_length":128,"steps":8,"remasking_strategy":"low_confidence_static"}' \
    --tasks $TASK --batch_size 1 --log_samples --output_path $OUT
```

(也可以直接用上面这条命令手动跑单个任务;chartqa 额外带 `stopping_criteria: ["\n"]`。)

### 4.2 可选任务

`mmmu_val, mmmu_pro_standard, mmmu_pro_vision, mmstar, ai2d, mmbench_en_dev, muirbench, mme, realworldqa, chartqa`

### 4.3 注意

- 评测接口当前注册的是 `diffusionvl_qwenvl` / `diffusionvl_qwen` / `llava_llada_bd3lm` / AR 系列;Qwen3-VL / Qwen3.5 checkpoint 评测需相应修改 `--model` 接口与 `force_model_type`(可参照 `llava_onevision_diffusionvl_qwenvl.py` 中 `enable_bd3lm=True → force_model_type=...` 的写法新增)。
- 结果(含 per-sample log)落在 `OUTPUT_PATH/<model_name>/<task>/` 下。

---

## 5. 常见问题

| 现象 | 原因 / 处理 |
| :--- | :--- |
| 加载模型时报视觉权重 UNEXPECTED / 用了基座的视觉权重 | checkpoint 缺 `mm_*` 字段或处于旧分离布局;用 `merge_split_ckpt_for_hf.py` 迁移,或重新用新版转换脚本 |
| 训练 checkpoint 无法 `AutoProcessor` 加载 | Trainer 不保存 `preprocessor_config.json`;执行 `add_self_contained_to_ckpt.py` 或从原始 checkpoint 拷贝 |
| safetensors 报 shared tensor 错误 | tie 的 `lm_head.weight` 未跳过;转换脚本已处理,自写工具需注意 |
| 多卡推理报 device 不一致 | 视觉塔在 `from_pretrained` 内固定单设备;用单卡加载。OpenPangu 自包含版 `generate_with_bd3lm` 已把采样结果搬回块状态所在设备,但 `device_map="auto"` 的多卡切分未在 GPU 上验证,推荐单卡 |
| OpenPangu 推理输出全是重复 token / 与训练侧不一致 | 先确认是用 `add_self_contained_to_ckpt.py` 重新打包过的 checkpoint(旧产物 config 的 image/video id 为 null、`pad_token` 为 `<unk>`、preprocessor 是 Qwen2VL 配方) |
| Qwen2.5-VL 与 Qwen3-VL 的 processor 混用 | patch_size / processor_class 不同,必须同代配对 |
| NPU 上 ZeRO-3 初始化断言失败 | DeepSpeed < 0.16,升级 |
