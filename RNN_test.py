# 简化版RNN前向传播演示
# RNN：循环神经网络
# RNN的核心思想是“逐个处理”：输入序列一个token一个token地进入网络，每一步的输出包含之前的所有词的信息

import math

class  SimpleRNN:
    """简化的RNN实现，演示原理"""
    def __init__(self, input_size: int, hidden_size: int):
        """初始化RNN参数"""
        import random
        random.seed(42) #设置随机种子保证可复现

        #输入到隐藏层的权重
        self.Wx = [[random.uniform(-0.1, 0.1) for _ in range(hidden_size)] for _ in range(input_size)]

        #隐藏层到隐藏层的权重
        self.Wh = [[random.uniform(-0.1, 0.1) for _ in range(hidden_size)] for _ in range(hidden_size)]

        #偏置
        self.b = [0.0 for _ in range(hidden_size)]

    def step(self, x: list, h_prev: list) -> list:
        """RNN的单步前向传播"""
        """输入x和前一时刻隐藏状态h_prev,输出新的隐藏状态"""
        hidden_size = len(h_prev) #计算得到hidden_size
        h_new = [0.0 for _ in range(hidden_size)] #初始化都是0、

        # h_new = tanh(Wx*x + Wh*h_prev + b)
        for i in range(hidden_size):
            # 计算Wx*x
            wx_sum = sum(x[j] * self.Wx[j][i] for j in range(len(x)))
            # 计算Wh*h_prev
            wh_sum = sum(h_prev[j] * self.Wh[j][i] for j in range(hidden_size))
            # 加偏置，然后tanh
            h_new[i] = math.tanh(wx_sum + wh_sum + self.b[i])

        return h_new

    def forward(self, sequence: list) -> list:
        """RNN的前向传播，处理整个序列"""
        hidden_size = len(self.b)
        h = [0.0 for _ in range(hidden_size)] #初始化隐藏状态为0
        hidden_states = []

        for x in sequence:
            h = self.step(x, h)
            hidden_states.append(h)

        return hidden_states

input_size = 4
hidden_size = 3

rnn = SimpleRNN(input_size, hidden_size)

sequence = [
    [1.0, 0.0, 0.0, 0.0],  # 第一个token
    [0.0, 1.0, 0.0, 0.0],  # 第二个token
    [0.0, 0.0, 1.0, 0.0],  # 第三个token
    [0.0, 0.0, 0.0, 1.0]   # 第四个token
]

hidden_states = rnn.forward(sequence)

print("Runoob简单RNN演示")
print("=" * 40)
for i, h in enumerate(hidden_states):
    print(f"第{i+1}步隐藏状态：{[f'{v:.4f}' for v in h]}")




