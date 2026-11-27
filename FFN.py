# ============================================
# 实现 FFN：ReLU 版和 SwiGLU 版
# ============================================

import math
import random
random.seed(42)  # runoob


def relu(x: float) -> float:
    """ReLU 激活函数：max(0, x)"""
    return max(0.0, x)


def sigmoid(x: float) -> float:
    """Sigmoid 激活函数"""
    if x < -50:  # 防止数值溢出
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def linear(x: list, W: list, b: list) -> list:
    """线性层：y = x·W + b"""
    output_size = len(b)
    output = [0.0 for _ in range(output_size)]

    for i in range(output_size):
        sum_wx = sum(x[j] * W[j][i] for j in range(len(x)))
        output[i] = sum_wx + b[i]

    return output


class FFNReLU:
    """ReLU 版 FFN"""

    def __init__(self, d_model: int, d_ff: int):
        self.d_model = d_model
        self.d_ff = d_ff

        # 随机初始化参数（实际中训练得到）
        self.W1 = [[random.normalvariate(0, 0.1) for _ in range(d_ff)]
                   for _ in range(d_model)]
        self.b1 = [0.0 for _ in range(d_ff)]

        self.W2 = [[random.normalvariate(0, 0.1) for _ in range(d_model)]
                   for _ in range(d_ff)]
        self.b2 = [0.0 for _ in range(d_model)]

    def forward(self, x: list) -> list:
        """前向传播"""
        # 第一层：线性 + ReLU
        hidden = linear(x, self.W1, self.b1)
        hidden = [relu(v) for v in hidden]

        # 第二层：线性
        output = linear(hidden, self.W2, self.b2)
        return output


class FFNSwiGLU:
    """SwiGLU 版 FFN（更现代的选择）"""

    def __init__(self, d_model: int, d_ff: int):
        self.d_model = d_model
        self.d_ff = d_ff

        # SwiGLU 需要两个线性层做门控，再加一个输出层
        self.W1 = [[random.normalvariate(0, 0.1) for _ in range(d_ff)]
                   for _ in range(d_model)]
        self.V1 = [[random.normalvariate(0, 0.1) for _ in range(d_ff)]
                   for _ in range(d_model)]
        self.W2 = [[random.normalvariate(0, 0.1) for _ in range(d_model)]
                   for _ in range(d_ff)]

    def forward(self, x: list) -> list:
        """前向传播：SwiGLU"""
        # 计算两个线性变换
        x1 = linear(x, self.W1, [0.0 for _ in range(self.d_ff)])
        x2 = linear(x, self.V1, [0.0 for _ in range(self.d_ff)])

        # SwiGLU：x1 * sigmoid(x2)
        hidden = [a * sigmoid(b) for a, b in zip(x1, x2)]

        # 输出层
        output = linear(hidden, self.W2, [0.0 for _ in range(self.d_model)])
        return output


# 演示 FFN
d_model = 8
d_ff = 16

# 测试输入
x = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8]

print("=" * 50)
print("Runoob FFN 演示")
print("=" * 50)
print(f"输入: {[f'{v:.4f}' for v in x]}")

ffn_relu = FFNReLU(d_model, d_ff)
output_relu = ffn_relu.forward(x)
print(f"\nReLU FFN 输出: {[f'{v:.4f}' for v in output_relu]}")

ffn_swiglu = FFNSwiGLU(d_model, d_ff)
output_swiglu = ffn_swiglu.forward(x)
print(f"SwiGLU FFN 输出: {[f'{v:.4f}' for v in output_swiglu]}")