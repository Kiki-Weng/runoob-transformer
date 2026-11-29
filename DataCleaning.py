# ============================================
# 数据清洗简单示例
# ============================================

import json
from typing import List, Dict


def clean_alpaca_data(data: List[Dict]) -> List[Dict]:
    """简单的数据清洗函数"""
    cleaned = []
    seen_outputs = set()

    for item in data:
        # 1. 检查必要字段是否存在
        if "instruction" not in item or "output" not in item:
            continue

        instruction = item["instruction"].strip()
        output = item["output"].strip()

        # 2. 过滤太短的输出
        if len(output) < 10:
            continue

        # 3. 过滤太长的输出（根据任务调整）
        if len(output) > 2000:
            continue

        # 4. 去重（用输出做近似去重）
        if output in seen_outputs:
            continue
        seen_outputs.add(output)

        # 5. 简单的格式统一
        # 比如把中文引号改成英文引号
        output = output.replace(""", "\"").replace(""", "\"")
        # 去除首尾空白
        output = output.strip()

        cleaned.append({
            "instruction": instruction,
            "input": item.get("input", "").strip(),
            "output": output
        })

    return cleaned


# 加载数据
with open("data/training_data_raw.json", "r", encoding="utf-8") as f:
    raw_data = json.load(f)

# 清洗数据
cleaned_data = clean_alpaca_data(raw_data)

print(f"原始数据量：{len(raw_data)}")
print(f"清洗后数据量：{len(cleaned_data)}")
print(f"过滤了 {len(raw_data) - len(cleaned_data)} 条低质量数据")

# 保存清洗后的数据
with open("data/training_data_cleaned.json", "w", encoding="utf-8") as f:
    json.dump(cleaned_data, f, ensure_ascii=False, indent=2)

print("清洗后的数据已保存到 data/training_data_cleaned.json")