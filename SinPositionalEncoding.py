# ============================================
# 实现正弦位置编码
# ============================================

import math


def sinusoidal_positional_encoding(seq_len: int, d_model: int) -> list:
    """
    计算正弦位置编码
    返回: [seq_len, d_model] 的位置编码矩阵
    """
    pe = [[0.0 for _ in range(d_model)] for _ in range(seq_len)]

    for pos in range(seq_len):
        for i in range(0, d_model, 2):
            # 偶数维度用 sin
            div_term = math.pow(10000, 2 * i / d_model)
            pe[pos][i] = math.sin(pos / div_term)

            # 奇数维度用 cos（如果还有下一个维度）
            if i + 1 < d_model:
                pe[pos][i + 1] = math.cos(pos / div_term)

    return pe


# 演示：生成位置编码
seq_len = 10
d_model = 8

pe = sinusoidal_positional_encoding(seq_len, d_model)

print("=" * 50)
print("Runoob 正弦位置编码演示")
print("=" * 50)
print(f"序列长度: {seq_len}, 维度: {d_model}")
print()
for pos in range(seq_len):
    print(f"位置 {pos:2d}: {[f'{v:.4f}' for v in pe[pos]]}")

# 看看相对位置的关系
print("\n" + "=" * 50)
print("验证相对位置的线性关系")
print("=" * 50)
print("位置 0 和位置 1 的编码差异:")
diff = [pe[1][i] - pe[0][i] for i in range(d_model)]
print([f'{v:.4f}' for v in diff])