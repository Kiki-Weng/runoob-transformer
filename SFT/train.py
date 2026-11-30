# ============================================
# 使用 Unsloth 进行 LoRA 微调（完整版）
# 可以在 RTX 3090/4090 上运行
# ============================================

import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer
import json


# ============================================
# 1. 配置参数
# ============================================

MODEL_NAME = "unsloth/mistral-7b-v0.2-bnb-4bit"  # 或其他模型
DATA_PATH = "data/training_data_cleaned.json"    # 你的数据
OUTPUT_DIR = "output/runoob-ecommerce-model"     # 输出目录

# 4-bit 量化配置
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

# LoRA 配置
lora_config = LoraConfig(
    r=16,                    # 秩，8-64 都可，16 是不错的起点
    lora_alpha=16,           # 缩放系数，通常等于 r
    target_modules=[         # 要加 LoRA 的层，这些是常用选择
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_dropout=0.05,       # Dropout 防止过拟合
    bias="none",
    task_type="CAUSAL_LM"    # 因果语言模型
)

# 训练参数
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=4,       # 每张卡的 batch size
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=4,       # 梯度累积，等效更大的 batch
    learning_rate=2e-5,                  # 学习率，2e-5 到 5e-5 是常用范围
    num_train_epochs=3,                  # 训练轮数，2-5 轮合适
    logging_steps=10,                    # 每 10 步记录一次
    evaluation_strategy="epoch",         # 每个 epoch 评估一次
    save_strategy="epoch",               # 每个 epoch 保存一次
    fp16=True,                           # 用混合精度训练
    bf16=False,                          # 如果是 Ampere 及以上显卡（30/40 系），可以设 bf16=True
    optim="paged_adamw_32bit",           # 分页优化器，防止 OOM
    report_to="none",                    # 不向 wandb 等平台报告
    save_total_limit=3,                  # 最多保存 3 个 checkpoint
    load_best_model_at_end=True,         # 最后加载最佳模型
    metric_for_best_model="eval_loss",   # 用 eval loss 选最佳模型
)


# ============================================
# 2. 加载数据并格式化
# ============================================

def format_example(example):
    """将 Alpaca 格式数据格式化成模型输入"""
    instruction = example["instruction"]
    input_text = example.get("input", "")
    output = example["output"]

    if input_text.strip() == "":
        # 没有额外输入的情况
        prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Response:
"""
    else:
        # 有额外输入的情况
        prompt = f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input_text}

### Response:
"""

    # 完整文本是 prompt + output
    return {
        "prompt": prompt,
        "completion": output,
        "text": prompt + output
    }


# 加载数据
dataset = load_dataset("json", data_files=DATA_PATH, split="train")

# 划分训练集和验证集（90% 训练，10% 验证）
dataset = dataset.train_test_split(test_size=0.1, seed=42)
train_dataset = dataset["train"]
eval_dataset = dataset["test"]

# 格式化数据
train_dataset = train_dataset.map(format_example)
eval_dataset = eval_dataset.map(format_example)

print(f"训练集大小：{len(train_dataset)}")
print(f"验证集大小：{len(eval_dataset)}")


# ============================================
# 3. 加载模型和 tokenizer
# ============================================

print("正在加载模型...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token  # 设置 pad token
tokenizer.padding_side = "right"           # 从右边 padding

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True,
    use_auth_token=True,  # 如果需要 HuggingFace 登录
)

# 包装 LoRA
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()  # 打印可训练参数比例


# ============================================
# 4. 创建训练器并开始训练
# ============================================

trainer = SFTTrainer(
    model=model,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    args=training_args,
    tokenizer=tokenizer,
    peft_config=lora_config,
    dataset_text_field="text",  # 哪个字段包含完整文本
    max_seq_length=2048,        # 最大序列长度
    packing=False,              # 不打包样本
)

print("开始训练...")
trainer.train()
print("训练完成！")


# ============================================
# 5. 保存模型
# ============================================

# 保存 LoRA 适配器（体积小，几 MB 到几十 MB）
model.save_pretrained(f"{OUTPUT_DIR}/lora_adapter")
tokenizer.save_pretrained(f"{OUTPUT_DIR}/lora_adapter")
print(f"LoRA 适配器已保存到 {OUTPUT_DIR}/lora_adapter")

# 如果想合并 LoRA 权重（可选）
# merged_model = model.merge_and_unload()
# merged_model.save_pretrained(f"{OUTPUT_DIR}/merged_model")
# tokenizer.save_pretrained(f"{OUTPUT_DIR}/merged_model")
# print(f"合并后的模型已保存到 {OUTPUT_DIR}/merged_model")