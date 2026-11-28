# LoRA 核心原理的极简实现
# 不依赖任何框架，纯NumPy演示

import numpy as np

class LoRALayer:
    """LoRA层的极简实现"""
    def __init__(self, d: int, r: int, alpha: float = 1.0):
        """
        d: 输入/输出维度（比如 4096）
        r: 秩（比如 8, 16, 32）
        alpha: 缩放系数
        """
        self.d = d
        self.r = r
        self.alpha = alpha

        # 冻结的原始权重（模拟预训练模型）
        self.W_0 = np.random.randn(d, d) * 0.01
        self.W_0.flags.writeable = False  # 标记为不可训练

        # LoRA的A和B矩阵，可训练
        # A: r × d，用随机高斯初始化
        self.A = np.random.randn(r, d) * 0.01
        # B: d × r，初始化为零（训练开始时LoRA部分的输出为零，不影响原模型行为）
        self.B = np.zeros((d, r))

    def forward(self, x: np.ndarray) -> np.ndarray:
        """前向传播：原模型输出+LoRA输出"""
        # 原模型输出
        original_output = x @ self.W_0.T
        # LoRA 输出：(x @ A.T) @ B.T = x @ (B @ A).T
        lora_output = (x @ self.A.T) @ self.B.T
        # 合并输出
        return original_output + self.alpha * lora_output

    def get_trainable_params(self) -> dict:
        """获取可训练参数（只有A和B）"""
        return {"A": self.A, "B": self.B}

    def count_params(self) -> dict:
        """统计参数数量"""
        total_original = self.d * self.d
        total_lora = self.r * self.d + self.d * self.r
        return {
            "original_params": total_original,
            "lora_params": total_lora,
            "ratio": total_lora / total_original * 100,
        }

# 假设d=4096（类似LLaMA-7B的隐藏层维度）
# r=8（常用的秩大小）
d = 4096
r = 8

lora = LoRALayer(d=d, r=r, alpha=r)
params_info = lora.count_params()

print(f"原始参数数量：{params_info['original_params']:,}")
print(f"LoRA 参数数量：{params_info['lora_params']:,}")
print(f"参数占比：{params_info['ratio']:.4f}%")



