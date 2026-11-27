# 纯Python实现多头注意力（Multi-Head Attention）

import math
import random
random.seed(42)  #固定随机种子

def softmax(x: list) -> list:
    """计算 Softmax"""
    max_val = max(x)
    exp_x = [math.exp(v - max_val) for v in x]
    sum_exp = sum(exp_x)
    return [v / sum_exp for v in exp_x]

def matrix_multiply(A: list, B: list) -> list:
    """矩阵乘法"""
    m = len(A)
    n = len(B)
    p = len(B[0])
    result = [[0.0 for _ in range(p)] for _ in range(m)]
    for i in range(m):
        for j in range(p):
            for k in range(n):
                result[i][j] += A[i][k] * B[k][j]
    return result

def transpose(matrix: list) -> list:
    """矩阵转置"""
    return list(map(list, zip(*matrix)))

class MultiHeadAttention:
    """纯 Python 实现的多头注意力层"""

    def __init__(self, d_model: int, num_heads: int):
        """
        初始化多头注意力
        d_model: 模型维度（必须能被 num_heads 整除）
        num_heads: 注意力头数
        """
        assert d_model % num_heads == 0, "d_model 必须能被 num_heads 整除"

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # 每个头的维度

        # 初始化投影矩阵
        self.Wq = [[random.normalvariate(0, 0.1) for _ in range(d_model)]for _ in range(d_model)]
        self.Wk = [[random.normalvariate(0, 0.1) for _ in range(d_model)]for _ in range(d_model)]
        self.Wv = [[random.normalvariate(0, 0.1) for _ in range(d_model)]for _ in range(d_model)]
        self.Wo = [[random.normalvariate(0, 0.1) for _ in range(d_model)]for _ in range(d_model)]

    def split_heads(self, X: list) -> list:
        """
        把最后一维拆分成 num_heads 个头
        输入形状: [seq_len, d_model]
        输出形状: [num_heads, seq_len, d_k]
        """
        seq_len = len(X)
        # 重塑: [seq_len, num_heads, d_k]
        reshaped = []
        for row in X:
            head_rows = []
            for h in range(self.num_heads):
                start = h * self.d_k
                end = start + self.d_k
                head_rows.append(row[start:end])
            reshaped.append(head_rows)
        # 转置: [num_heads, seq_len, d_k]
        result = []
        for h in range(self.num_heads):
            head_data = [reshaped[i][h] for i in range(seq_len)]
            result.append(head_data)
        return result

    def combine_heads(self, heads: list) -> list:
        """
        把多个头拼回去
        输入形状: [num_heads, seq_len, d_k]
        输出形状: [seq_len, d_model]
        """
        seq_len = len(heads[0])
        result = []
        for i in range(seq_len):
            combined = []
            for h in range(self.num_heads):
                combined.extend(heads[h][i])
            result.append(combined)
        return result

    def attention_single_head(self, Q: list, K: list, V: list) -> list:
        """单头自注意力"""
        # Q·K^T
        scores = matrix_multiply(Q, transpose(K))
        # 缩放
        scale = math.sqrt(self.d_k)
        scores_scaled = [[v / scale for v in row] for row in scores]
        # Softmax
        weights = [softmax(row) for row in scores_scaled]
        # 加权求和 V
        output = matrix_multiply(weights, V)
        return output, weights

    def forward(self, X: list) -> list:
        """多头注意力前向传播"""
        seq_len = len(X)

        # 步骤 1：计算 Q, K, V
        Q = matrix_multiply(X, self.Wq)
        K = matrix_multiply(X, self.Wk)
        V = matrix_multiply(X, self.Wv)

        # 步骤 2：拆分成多个头
        Q_heads = self.split_heads(Q)
        K_heads = self.split_heads(K)
        V_heads = self.split_heads(V)

        # 步骤 3：每个头独立做自注意力
        output_heads = []
        all_weights = []
        for h in range(self.num_heads):
            out, weights = self.attention_single_head(
                Q_heads[h], K_heads[h], V_heads[h]
            )
            output_heads.append(out)
            all_weights.append(weights)

        # 步骤 4：把所有头拼起来
        combined = self.combine_heads(output_heads)

        # 步骤 5：最终线性投影
        output = matrix_multiply(combined, self.Wo)

        return output, all_weights


d_model = 12
num_heads = 3  # 12 / 3 = 4 维每个头

# 输入序列：4 个词，每个 12 维
X = [
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
]

print("=" * 50)
print("Runoob 多头注意力演示")
print("=" * 50)
print(f"d_model = {d_model}, num_heads = {num_heads}")
print(f"每个头的维度: d_k = {d_model // num_heads}")
print()

mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)
output, all_weights = mha.forward(X)

print("\n各个头的注意力权重:")
for h in range(num_heads):
    print(f"\n头 {h}:")
    for i, row in enumerate(all_weights[h]):
        print(f"  位置 {i}: {[f'{v:.4f}' for v in row]}")

print("\n" + "=" * 50)
print("多头注意力最终输出形状:", len(output), "×", len(output[0]))
print("=" * 50)
for i, row in enumerate(output):
    print(f"位置 {i}: {[f'{v:.4f}' for v in row[:6]]}...")