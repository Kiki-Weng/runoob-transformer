# 层归一化把每个样本的特征归一化到均值0，方差1.
import math

def layer_norm(x: list, gamma: list, beta: list, eps: float = 1e-6) -> list:
    """层归一化"""
    """
    x: 输入向量
    gamma: 缩放参数
    beta: 偏移参数
    eps: 一个很小的常数，用来防止除零
    """
    # 计算均值
    mean = sum(x) / len(x)

    # 计算方差
    var = sum((v - mean) ** 2 for v in x) / len(x)

    #归一化 + 缩放偏移
    normalized = []
    for xi, gi, bi in zip(x, gamma, beta):
        normalized.append(gi * (xi - mean) / math.sqrt(var + eps) + bi)

    return normalized

# 演示层归一化
d_model = 6

# 输入向量
x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]

# gamma初始化为1，beta初始化为0
gamma = [1.0 for _ in range(d_model)]
beta = [0.0 for _ in range(d_model)]

print("=" * 50)
print("Runoob 层归一化演示")
print("=" * 50)
print(f"输入: {[f'{v:.4f}' for v in x]}")

output = layer_norm(x, gamma, beta)
print(f"输出: {[f'{v:.4f}' for v in output]}")

# 验证均值和方差
mean_out = sum(output) / len(output)
var_out = sum((v - mean_out) ** 2 for v in output) / len(output)
print(f"\n输出均值: {mean_out:.4f}")
print(f"输出方差: {var_out:.4f}")






