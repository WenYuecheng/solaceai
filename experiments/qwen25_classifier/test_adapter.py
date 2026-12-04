import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HOME"] = "/root/autodl-tmp/qwen-finetune/hf-cache"

from unsloth import FastLanguageModel
from peft import PeftModel


BASE_MODEL = "/root/autodl-tmp/qwen-finetune/base-model"
ADAPTER_PATH = (
    "/root/autodl-tmp/qwen-finetune/"
    "output/lora-adapter"
)

MAX_SEQ_LENGTH = 256


model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL,
    max_seq_length=MAX_SEQ_LENGTH,
    load_in_4bit=True,
    dtype=None,
)

model = PeftModel.from_pretrained(
    model,
    ADAPTER_PATH,
)

FastLanguageModel.for_inference(model)

messages = [
    {
        "role": "system",
        "content": "你是一个严格遵守指令的中文文本分类助手。",
    },
    {
        "role": "user",
        "content": (
            "分析用户文本情绪，只能输出："
            "正常、焦虑、低落、高风险\n\n"
            "用户文本：最近快考试了，我每天都担心考砸，"
            "晚上躺下后脑子也停不下来。"
        ),
    },
]

inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt",
).to("cuda")

outputs = model.generate(
    input_ids=inputs,
    max_new_tokens=16,
    do_sample=False,
)

new_tokens = outputs[0][inputs.shape[-1]:]

answer = tokenizer.decode(
    new_tokens,
    skip_special_tokens=True,
)

print("分类结果：", answer.strip())