import os

# ============================================================
# 0. 运行环境配置
# 这些环境变量必须尽量放在 transformers / trl 导入之前
# ============================================================

os.environ["OMP_NUM_THREADS"] = "8"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# 强制 Hugging Face / Transformers 使用本地文件，不联网
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Hugging Face 缓存仍然放到数据盘
os.environ["HF_HOME"] = (
    "/root/autodl-tmp/qwen-finetune/hf-cache"
)


# ============================================================
# 1. Unsloth 必须优先导入
# ============================================================

import unsloth

from unsloth import (
    FastLanguageModel,
    is_bfloat16_supported,
)


# ============================================================
# 2. 其他依赖
# ============================================================

import json

from datasets import Dataset
from transformers import set_seed
from trl import SFTConfig, SFTTrainer


# ============================================================
# 3. 基础配置
# ============================================================

# 关键修改：
# 不再使用：
# "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
#
# 而是使用你已经下载好的本地模型目录
BASE_MODEL = (
    "/root/autodl-tmp/qwen-finetune/base-model"
)

DATA_PATH = (
    "/root/autodl-tmp/qwen-finetune/"
    "data/psychqa_synthetic.jsonl"
)

OUTPUT_DIR = (
    "/root/autodl-tmp/qwen-finetune/output"
)

MAX_SEQ_LENGTH = 256
SEED = 3407


# ============================================================
# 4. 检查本地模型
# ============================================================

def check_base_model():
    print()
    print("=" * 60)
    print("检查本地基座模型")
    print("=" * 60)

    print("BASE_MODEL =", BASE_MODEL)

    if not os.path.isdir(BASE_MODEL):
        raise FileNotFoundError(
            f"本地模型目录不存在：{BASE_MODEL}"
        )

    config_path = os.path.join(
        BASE_MODEL,
        "config.json",
    )

    if not os.path.isfile(config_path):
        raise FileNotFoundError(
            f"缺少 config.json：{config_path}"
        )

    tokenizer_config_path = os.path.join(
        BASE_MODEL,
        "tokenizer_config.json",
    )

    if not os.path.isfile(tokenizer_config_path):
        raise FileNotFoundError(
            "缺少 tokenizer_config.json："
            f"{tokenizer_config_path}"
        )

    safetensors_files = [
        file
        for file in os.listdir(BASE_MODEL)
        if file.endswith(".safetensors")
    ]

    if not safetensors_files:
        raise FileNotFoundError(
            f"{BASE_MODEL} 中没有找到 .safetensors 权重"
        )

    print("找到模型权重：")

    for filename in safetensors_files:
        path = os.path.join(
            BASE_MODEL,
            filename,
        )

        size_gb = (
            os.path.getsize(path)
            / 1024**3
        )

        print(
            f"  {filename}: {size_gb:.2f} GB"
        )

    print("本地模型检查通过。")


# ============================================================
# 5. 读取 JSONL 数据
# ============================================================

def load_dataset_from_jsonl(path):
    samples = []
    label_counts = {}

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"训练数据不存在：{path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            try:
                row = json.loads(line)

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"第 {line_number} 行不是合法 JSON"
                ) from exc

            # 检查三个必需字段
            for field in [
                "instruction",
                "input",
                "output",
            ]:
                if field not in row:
                    raise ValueError(
                        f"第 {line_number} 行缺少字段："
                        f"{field}"
                    )

            instruction = str(
                row["instruction"]
            ).strip()

            user_input = str(
                row["input"]
            ).strip()

            answer = str(
                row["output"]
            ).strip()

            if not instruction:
                raise ValueError(
                    f"第 {line_number} 行 instruction 为空"
                )

            if not user_input:
                raise ValueError(
                    f"第 {line_number} 行 input 为空"
                )

            if not answer:
                raise ValueError(
                    f"第 {line_number} 行 output 为空"
                )

            label_counts[answer] = (
                label_counts.get(answer, 0) + 1
            )

            sample = {
                "prompt": [
                    {
                        "role": "system",
                        "content": (
                            "你是一个严格遵守指令的"
                            "中文文本分类助手。"
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"{instruction}\n\n"
                            f"用户文本：{user_input}"
                        ),
                    },
                ],

                "completion": [
                    {
                        "role": "assistant",
                        "content": answer,
                    }
                ],
            }

            samples.append(sample)

    if not samples:
        raise RuntimeError(
            "训练数据为空。"
        )

    print()
    print("=" * 60)
    print("训练数据检查")
    print("=" * 60)

    print(
        "样本数量：",
        len(samples),
    )

    print(
        "标签统计：",
        label_counts,
    )

    return Dataset.from_list(samples)


# ============================================================
# 6. 主训练流程
# ============================================================

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True,
    )

    set_seed(SEED)

    # --------------------------------------------------------
    # 先检查本地模型
    # --------------------------------------------------------

    check_base_model()

    # --------------------------------------------------------
    # 加载数据
    # --------------------------------------------------------

    dataset = load_dataset_from_jsonl(
        DATA_PATH
    )

    print()
    print("第一条样本：")
    print(dataset[0])

    # --------------------------------------------------------
    # 90% 训练，10% 验证
    # --------------------------------------------------------

    split_dataset = (
        dataset.train_test_split(
            test_size=0.1,
            seed=SEED,
            shuffle=True,
        )
    )

    train_dataset = (
        split_dataset["train"]
    )

    eval_dataset = (
        split_dataset["test"]
    )

    print()
    print("=" * 60)
    print("数据集切分")
    print("=" * 60)

    print(
        "训练集数量：",
        len(train_dataset),
    )

    print(
        "验证集数量：",
        len(eval_dataset),
    )

    # ========================================================
    # 7. 从本地目录加载 4-bit 基座模型
    # ========================================================

    print()
    print("=" * 60)
    print("开始加载本地 Qwen2.5-7B 模型")
    print("=" * 60)

    print(
        "模型路径：",
        BASE_MODEL,
    )

    model, tokenizer = (
        FastLanguageModel.from_pretrained(
            model_name=BASE_MODEL,
            max_seq_length=MAX_SEQ_LENGTH,
            load_in_4bit=True,
            dtype=None,
        )
    )

    print()
    print("基座模型加载成功。")

    # 某些 tokenizer 没有单独 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = (
            tokenizer.eos_token
        )

    tokenizer.padding_side = "right"

    # ========================================================
    # 8. 给模型添加 LoRA
    # ========================================================

    print()
    print("=" * 60)
    print("添加 LoRA")
    print("=" * 60)

    model = (
        FastLanguageModel.get_peft_model(
            model,

            # LoRA rank
            r=8,

            # LoRA 缩放系数
            lora_alpha=16,

            # Unsloth 常用配置
            lora_dropout=0,

            bias="none",

            # Attention + MLP
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],

            # 节省显存
            use_gradient_checkpointing=(
                "unsloth"
            ),

            random_state=SEED,
        )
    )

    print()
    print("可训练参数：")

    model.print_trainable_parameters()

    # ========================================================
    # 9. 训练参数
    # ========================================================

    training_args = SFTConfig(

        output_dir=OUTPUT_DIR,

        # 最大 token 长度
        max_length=MAX_SEQ_LENGTH,

        # 只训练 completion / assistant 答案
        completion_only_loss=True,

        # 暂时不开 packing，方便排错和学习
        packing=False,

        # 每张 GPU 每次放 1 条
        per_device_train_batch_size=1,

        per_device_eval_batch_size=1,

        # 累积 8 次梯度
        gradient_accumulation_steps=8,

        gradient_checkpointing=True,

        # 完整训练 3 轮
        num_train_epochs=3,

        # LoRA 常见学习率
        learning_rate=2e-4,

        # 前 5% warmup
        warmup_ratio=0.05,

        # cosine 学习率
        lr_scheduler_type="cosine",

        # 8-bit optimizer
        optim="adamw_8bit",

        weight_decay=0.01,

        # 每 10 step 打印
        logging_steps=10,

        # 每轮验证
        eval_strategy="epoch",

        # 每轮保存 checkpoint
        save_strategy="epoch",

        # 最多保留两个 checkpoint
        save_total_limit=2,

        # 最终使用 eval_loss 最低的模型
        load_best_model_at_end=True,

        metric_for_best_model="eval_loss",

        greater_is_better=False,

        # 3090 通常不支持原生 BF16，
        # Unsloth 自动判断
        bf16=is_bfloat16_supported(),

        fp16=not is_bfloat16_supported(),

        report_to="none",

        seed=SEED,
    )

    # ========================================================
    # 10. 创建 Trainer
    # ========================================================

    trainer = SFTTrainer(
        model=model,

        processing_class=tokenizer,

        train_dataset=train_dataset,

        eval_dataset=eval_dataset,

        args=training_args,
    )

    # ========================================================
    # 11. 开始训练
    # ========================================================

    print()
    print("=" * 60)
    print("开始 QLoRA 训练")
    print("=" * 60)

    train_result = (
        trainer.train()
    )

    print()
    print("=" * 60)
    print("训练完成")
    print("=" * 60)

    print(
        "训练结果：",
        train_result,
    )

    # ========================================================
    # 12. 最终验证
    # ========================================================

    print()
    print("执行最终验证...")

    eval_result = (
        trainer.evaluate()
    )

    print(
        "最终验证结果：",
        eval_result,
    )

    # ========================================================
    # 13. 保存 LoRA adapter
    # ========================================================

    adapter_path = os.path.join(
        OUTPUT_DIR,
        "lora-adapter",
    )

    os.makedirs(
        adapter_path,
        exist_ok=True,
    )

    model.save_pretrained(
        adapter_path
    )

    tokenizer.save_pretrained(
        adapter_path
    )

    print()
    print("=" * 60)
    print("LoRA 保存完成")
    print("=" * 60)

    print(
        "LoRA 已保存到：",
        adapter_path,
    )


# ============================================================
# 14. Python 入口
# ============================================================

if __name__ == "__main__":
    main()