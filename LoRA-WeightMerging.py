# LoRA权重合并演示

import numpy as np

def merge_lora_weights(W_0: np.ndarray, A: np.ndarray, B: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """
    将 LoRA 权重合并到原始权重中
    W = W_0 + alpha * (B @ A)

    参数:
        W_0: 原始权重 (d, d)
        A: LoRA A 矩阵 (r, d)
        B: LoRA B 矩阵 (d, r)
        alpha: 缩放系数

    返回:
        合并后的权重
    """
    # 计算 delta_W = alpha * (B @ A)
    delta_W = alpha * (B @ A)
    # 合并到原始权重
    W_merged = W_0 + delta_W
    return W_merged

# 演示合并过程

d = 4096  # 隐藏层维度
r = 8     # LoRA 秩

# 模拟原始权重和LoRA权重
W_0 = np.random.randn(d, d) * 0.01
A = np.random.randn(r, d) * 0.01
B = np.zeros((d, r))  # 实际中B是训练后的结果

# 合并权重
W_merged = merge_lora_weights(W_0, A, B, alpha=r)

print(f"原始权重形状：{W_0.shape}")
print(f"合并后权重形状：{W_merged.shape}")
print("权重合并完成，可以像普通模型一样使用")





