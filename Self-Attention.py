# 用Python实现自注意力(Self-Attention)
# 这个是单个的自注意力

import math

def softmax(x: list) -> list:
    """softmax函数，用来进行归一化"""
    max_val = max(x) # 找到最大值
    exp_x = [math.exp(v - max_val) for v in x] # exp(x)就是e的x次方，减去最大值是为了防止溢出
    sum_exp = sum(exp_x)
    return [v / sum_exp for v in exp_x]

def matrix_multiply(A: list, B: list) -> list:
    """实现矩阵乘法"""
    m = len(A)
    n = len(B)
    p = len(B[0])
    # A是m*n的矩阵，B是n*p的矩阵，结果是m*p的矩阵

    result = [[0.0 for _ in range(p)] for _ in range(m)] #得到一个m*p的零矩阵
    for i in range(m):
        for j in range(p):
            for k in range(n):
                result[i][j] += A[i][k] * B[k][j]
    return result

def transpose(matrix: list) -> list:
    """实现矩阵转置"""
    return list(map(list, zip(*matrix)))
    # *是解包运算符，*matrix将矩阵按照行分解成多个列表。
    # zip是按列打包，也就是把每一个列表的第一个元素组成一个元组，第二个元素组成一个元组，依此类推。
    # (map(list, zip(*matrix)))就是把zip出来的每一个元组，转成list。
    # list()就是把里面的东西装成外层列表。

class SelfAttention:
    def __init__(self, d_model: int, d_k: int):
        """
        初始化自注意力层
        d_model: 输入/输出维度
        d_k: Q/K 的维度，通常 d_k = d_model / num_heads。
        """
        import random
        random.seed(42) #固定随机种子之后，每次运行代码，生成的 Wq/Wk/Wv 权重矩阵完全一模一样，结果可复现。

        self.d_model = d_model
        self.d_k = d_k

        # 初始化 Q, K, V 的投影矩阵
        # 实际中这些是训练出来的
        self.Wq = [[random.normalvariate(0, 0.1) for _ in range(d_k)]for _ in range(d_model)]
        self.Wk = [[random.normalvariate(0, 0.1) for _ in range(d_k)]for _ in range(d_model)]
        self.Wv = [[random.normalvariate(0, 0.1) for _ in range(d_k)]for _ in range(d_model)]
        
    def forward(self, X: list) -> list:
        """
        自注意力前向传播
        X: 输入序列，形状 [seq_len, d_model]
        返回: 输出序列，形状 [seq_len, d_k]
        """
        seq_len = len(X)

        # 步骤 1：计算 Q, K, V
        # Q = X·Wq, K = X·Wk, V = X·Wv
        Q = matrix_multiply(X, self.Wq)
        K = matrix_multiply(X, self.Wk)
        V = matrix_multiply(X, self.Wv)

        print("  Q 的形状:", len(Q), "×", len(Q[0]))
        print("  K 的形状:", len(K), "×", len(K[0]))
        print("  V 的形状:", len(V), "×", len(V[0]))

        # 步骤 2：计算注意力分数 Q·Kᵀ
        K_transposed = transpose(K)
        scores = matrix_multiply(Q, K_transposed)

        print("\n  原始注意力分数:")
        for i, row in enumerate(scores):
            print(f"    第 {i} 行: {[f'{v:.4f}' for v in row]}")

        # 步骤 3：缩放：除以 √d_k
        # 这是为了防止 Softmax 进入梯度饱和区
        scale_factor = math.sqrt(self.d_k)
        scores_scaled = [[v / scale_factor for v in row] for row in scores]

        print("\n  缩放后的注意力分数:")
        for i, row in enumerate(scores_scaled):
            print(f"    第 {i} 行: {[f'{v:.4f}' for v in row]}")

        # 步骤 4：Softmax 归一化
        attention_weights = []
        for row in scores_scaled:
            attention_weights.append(softmax(row))

        print("\n  注意力权重（Softmax 后）:")
        for i, row in enumerate(attention_weights):
            print(f"    第 {i} 行: {[f'{v:.4f}' for v in row]}")

        # 步骤 5：加权求和 V
        output = matrix_multiply(attention_weights, V)

        return output, attention_weights

d_model = 8
d_k = 6

# 输入序列：4 个词，每个 8 维
X = [
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # 词 0
    [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # 词 1
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # 词 2
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],  # 词 3
]

print("=" * 50)
print("Runoob 自注意力演示")
print("=" * 50)
print(f"输入序列长度: {len(X)}")
print(f"输入维度: {len(X[0])}")
print()

attn = SelfAttention(d_model=d_model, d_k=d_k)
output, attention_weights = attn.forward(X)

print("\n" + "=" * 50)
print("自注意力输出:")
print("=" * 50)
for i, row in enumerate(output):
    print(f"词 {i} 的输出: {[f'{v:.4f}' for v in row]}")
