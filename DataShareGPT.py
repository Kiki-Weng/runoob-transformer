# ============================================
# ShareGPT 数据格式示例
# 这种格式用于对话数据，支持多轮对话。
# conversations是对话列表，每一轮都有from和value字段，分别表示角色和对话的具体内容。
# ============================================

sharegpt_data = [
    {
        "conversations": [
            {
                "from": "human",
                "value": "你好，我想了解一下你们的智能手表"
            },
            {
                "from": "gpt",
                "value": "您好！我们的智能手表有心率监测、睡眠追踪、GPS 定位等功能，还有 50 米防水。您有什么具体想了解的吗？"
            },
            {
                "from": "human",
                "value": "电池续航怎么样？"
            },
            {
                "from": "gpt",
                "value": "正常使用可以续航 7 天，开启 GPS 运动模式可以续航 12 小时。"
            }
        ]
    },
    # ... 更多对话
]

print("ShareGPT 格式用于多轮对话数据：")
print("- conversations：对话列表")
print("- from：角色（通常是 human 和 gpt）")
print("- value：对话内容")