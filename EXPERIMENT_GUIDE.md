# MLP神经网络实验指南

## 1. 实验概述

### 1.1 实验目标

1. **理解神经网络基本原理**：通过实现和使用多层感知机(MLP)，深入理解神经网络的基本原理、前向传播和反向传播算法。
2. **掌握MLP实现技术**：学习如何基于NumPy实现完整的MLP神经网络，包括层、激活函数、损失函数、优化器等核心组件。
3. **解决回归问题**：应用MLP解决实际的回归问题，特别是Boston Housing房价预测问题。
4. **实验设计与分析**：学习如何设计实验、调整超参数、分析实验结果，并撰写实验报告。

### 1.2 实验内容

1. 搭建实验环境，安装所需依赖
2. 理解项目代码结构和核心组件
3. 运行演示脚本，观察模型训练和评估过程
4. 修改超参数，观察对模型性能的影响
5. 设计和实现扩展实验
6. 分析实验结果，撰写实验报告

### 1.3 技术栈

- **核心语言**：Python 3.8+
- **核心库**：NumPy 1.21+（用于矩阵运算）
- **数据处理**：Pandas、Scikit-learn（用于数据加载、分割和标准化）
- **可视化**：Matplotlib（用于结果展示）
- **网络请求**：Requests（用于下载数据集）

## 2. 环境搭建

### 2.1 系统要求

- Windows/macOS/Linux操作系统
- Python 3.8或更高版本
- 至少4GB RAM（推荐8GB以上）
- 稳定的网络连接（用于下载数据集）

### 2.2 安装Python

如果尚未安装Python，请从[Python官方网站](https://www.python.org/)下载并安装最新版本的Python 3。

### 2.3 安装依赖

1. 克隆或下载项目到本地

2. 打开终端/命令提示符，进入项目目录

```bash
cd lab1-mlp
```

3. 使用pip安装所需依赖

```bash
pip install -r requirements.txt
```

4. 验证安装

```bash
python -c "import numpy, pandas, sklearn, matplotlib, requests; print('All dependencies installed successfully!')"
```

如果没有报错，说明所有依赖已成功安装。

## 3. 代码结构分析

### 3.1 核心组件关系

```
MLP
├── Layers (Dense)
├── Activations (ReLU, Sigmoid, Tanh, Linear)
├── Losses (MSE)
└── Optimizers (SGD, Adam)
```

### 3.2 核心组件详解

#### 3.2.1 神经网络层（layers.py）

- **Layer基类**：定义了神经网络层的基本接口，包含`forward()`、`backward()`和`update_params()`方法。
- **Dense层**：实现了全连接神经网络层，支持He初始化和Xavier初始化，包含权重和偏置参数，实现了前向传播和反向传播算法。

#### 3.2.2 激活函数（activations.py）

- **Activation基类**：继承自Layer基类，定义了激活函数的基本接口。
- **ReLU**：Rectified Linear Unit激活函数，适用于大多数隐藏层。
- **Sigmoid**：S型激活函数，适用于二分类问题的输出层。
- **Tanh**：双曲正切激活函数，适用于某些隐藏层。
- **Linear**：恒等映射激活函数，适用于回归问题的输出层。

#### 3.2.3 损失函数（losses.py）

- **Loss基类**：定义了损失函数的基本接口，包含`forward()`和`backward()`方法。
- **MSE**：均方误差损失函数，适用于回归问题。

#### 3.2.4 优化器（optimizers.py）

- **Optimizer基类**：定义了优化器的基本接口，包含`update()`方法。
- **SGD**：随机梯度下降优化器，支持动量。
- **Adam**：自适应矩估计优化器，结合了动量和RMSProp的优点，通常收敛更快。

#### 3.2.5 数据集加载器（datasets.py）

- **BostonHousingLoader**：从UCI机器学习仓库加载Boston Housing数据集，实现了数据分割、特征标准化和预处理新数据的功能。

#### 3.2.6 MLP模型（model.py）

- **MLP类**：实现了完整的多层感知机模型，包含以下核心功能：
  - 添加层到模型
  - 设置损失函数和优化器
  - 前向传播和反向传播
  - 参数更新
  - 训练循环（支持批次训练和验证）
  - 模型评估（计算MSE、MAE和R²指标）
  - 预测新数据

## 4. 详细实验步骤

### 4.1 步骤1：运行基本演示

1. 打开终端/命令提示符，进入项目目录

2. 运行demo.py脚本

```bash
python demo.py
```

3. 观察输出结果，包括：
   - 数据集加载信息
   - 模型训练过程（每轮的训练损失和验证损失）
   - 模型评估结果（MSE、MAE和R²指标）
   - 示例预测结果

4. 查看生成的结果图像（boston_housing_results.png），包括：
   - 训练和验证损失曲线
   - 预测值与真实值对比图

### 4.2 步骤2：理解高级API使用

1. 运行demo_advanced.py脚本

```bash
python demo_advanced.py
```

2. 观察两种不同的模型构建方式：
   - 方式1：初始化时指定损失函数和优化器
   - 方式2：分别设置各组件

3. 比较两种优化器（Adam和SGD+动量）的性能差异

### 4.3 步骤3：调整超参数

1. 打开demo.py脚本，修改以下超参数，观察对模型性能的影响：

   - **学习率**：尝试不同的学习率（如0.01、0.001、0.0001）
   - **批次大小**：尝试不同的批次大小（如16、32、64）
   - **训练轮数**：尝试不同的训练轮数（如50、100、200）
   - **模型架构**：
     - 调整隐藏层大小（如32→16→1或128→64→32→1）
     - 增加或减少隐藏层层数
   - **权重初始化**：尝试不同的初始化方式（'he'或'xavier'）
   - **优化器**：尝试不同的优化器（SGD或Adam）

2. 每次修改一个超参数，保持其他参数不变，运行脚本并记录结果

3. 分析超参数对模型性能的影响

### 4.4 步骤4：可视化实验结果

1. 比较不同超参数配置下的损失曲线
2. 比较不同超参数配置下的模型评估指标（MSE、MAE、R²）
3. 使用Matplotlib绘制对比图表，直观展示超参数的影响

## 5. 结果分析方法

### 5.1 损失曲线分析

- **收敛速度**：观察损失曲线下降的速度，判断模型是否快速收敛
- **过拟合**：如果训练损失持续下降但验证损失开始上升，说明模型可能过拟合
- **欠拟合**：如果训练损失和验证损失都很高且下降缓慢，说明模型可能欠拟合
- **稳定性**：观察损失曲线是否稳定下降，是否有剧烈波动

### 5.2 性能指标分析

- **MSE（均方误差）**：反映预测值与真实值之间的平均平方误差，值越小越好
- **MAE（平均绝对误差）**：反映预测值与真实值之间的平均绝对误差，值越小越好
- **R²（决定系数）**：反映模型对数据的拟合程度，越接近1越好

### 5.3 预测值与真实值对比

- 观察散点图中预测值与真实值的分布情况
- 理想情况下，所有点应接近对角线（y=x）
- 分析预测误差的分布，找出模型预测不准确的样本类型

## 6. 扩展实验建议

### 6.1 实现新的激活函数

1. **LeakyReLU**：
   ```python
   class LeakyReLU(Activation):
       def __init__(self, alpha=0.01):
           self.alpha = alpha
           
       def forward(self, input_data):
           self.input = input_data
           self.output = np.maximum(self.alpha * input_data, input_data)
           return self.output
           
       def backward(self, output_gradient):
           input_gradient = output_gradient.copy()
           input_gradient[self.input <= 0] *= self.alpha
           return input_gradient
   ```

2. **ELU**：
   ```python
   class ELU(Activation):
       def __init__(self, alpha=1.0):
           self.alpha = alpha
           
       def forward(self, input_data):
           self.input = input_data
           self.output = np.where(input_data > 0, input_data, self.alpha * (np.exp(input_data) - 1))
           return self.output
           
       def backward(self, output_gradient):
           input_gradient = output_gradient.copy()
           input_gradient[self.input <= 0] *= self.alpha * np.exp(self.input[self.input <= 0])
           return input_gradient
   ```

### 6.2 实现新的优化器

1. **RMSProp**：
   ```python
   class RMSProp(Optimizer):
       def __init__(self, learning_rate=0.001, beta=0.9, epsilon=1e-8):
           super().__init__(learning_rate)
           self.beta = beta
           self.epsilon = epsilon
           self.weights_cache = None
           self.biases_cache = None
           
       def update(self, weights, biases, weights_gradient, biases_gradient):
           if self.weights_cache is None:
               self.weights_cache = np.zeros_like(weights)
               self.biases_cache = np.zeros_like(biases)
               
           self.weights_cache = self.beta * self.weights_cache + (1 - self.beta) * (weights_gradient ** 2)
           self.biases_cache = self.beta * self.biases_cache + (1 - self.beta) * (biases_gradient ** 2)
           
           updated_weights = weights - self.learning_rate * weights_gradient / (np.sqrt(self.weights_cache) + self.epsilon)
           updated_biases = biases - self.learning_rate * biases_gradient / (np.sqrt(self.biases_cache) + self.epsilon)
           
           return updated_weights, updated_biases
   ```

### 6.3 实现正则化

1. **L2正则化**：修改Dense层的backward方法，添加L2正则化项

```python
# 在Dense类中添加正则化参数
class Dense(Layer):
    def __init__(self, input_size, output_size, initialization='he', l2_lambda=0.0):
        super().__init__()
        self.l2_lambda = l2_lambda
        # ... 其他初始化代码 ...
        
    def backward(self, output_gradient):
        # 计算权重和偏置的梯度
        self.weights_gradient = np.dot(self.input.T, output_gradient) + self.l2_lambda * self.weights
        self.biases_gradient = np.sum(output_gradient, axis=0, keepdims=True)
        
        # 计算输入梯度（传递给前一层）
        input_gradient = np.dot(output_gradient, self.weights.T)
        
        return input_gradient
```

### 6.4 实现Dropout层

```python
class Dropout(Layer):
    def __init__(self, dropout_rate=0.5):
        super().__init__()
        self.dropout_rate = dropout_rate
        self.mask = None
        
    def forward(self, input_data, training=True):
        if training:
            # 在训练时应用dropout
            self.mask = np.random.binomial(1, 1 - self.dropout_rate, size=input_data.shape) / (1 - self.dropout_rate)
            self.output = input_data * self.mask
        else:
            # 在测试时不应用dropout
            self.output = input_data
            
        return self.output
        
    def backward(self, output_gradient):
        # 反向传播时只传播被保留神经元的梯度
        input_gradient = output_gradient * self.mask
        return input_gradient
```

### 6.5 实现更多损失函数

1. **MAE（平均绝对误差）**：
   ```python
   class MAE(Loss):
       def forward(self, y_true, y_pred):
           self.y_true = y_true
           self.y_pred = y_pred
           loss = np.mean(np.abs(y_true - y_pred))
           return loss
           
       def backward(self):
           batch_size = self.y_true.shape[0]
           gradient = np.sign(self.y_pred - self.y_true) / batch_size
           return gradient
   ```

### 6.6 应用于其他回归问题

尝试将MLP应用于其他回归问题，例如：
- 预测股票价格
- 预测房价（其他数据集）
- 预测温度或降雨量

## 7. 常见问题与解决方案

### 7.1 网络错误

**问题**：运行demo.py时出现网络错误，无法下载数据集

**解决方案**：
- 检查网络连接是否正常
- 尝试手动下载数据集并放置在项目目录中
- 数据集URL：https://archive.ics.uci.edu/ml/machine-learning-databases/housing/housing.data

### 7.2 安装错误

**问题**：安装依赖时出现错误

**解决方案**：
- 确保Python版本为3.8或更高
- 尝试更新pip：`pip install --upgrade pip`
- 尝试单独安装每个依赖

### 7.3 训练错误

**问题**：模型训练时出现错误

**解决方案**：
- 检查代码是否正确，特别是模型架构的定义
- 确保输入数据的形状与模型期望的形状一致
- 检查超参数是否合理，特别是学习率和批次大小

### 7.4 性能问题

**问题**：模型性能不佳（损失不下降或评估指标差）

**解决方案**：
- 调整学习率（尝试不同的学习率值）
- 增加训练轮数
- 调整模型架构（增加隐藏层大小或层数）
- 尝试不同的优化器
- 检查数据预处理是否正确
- 考虑添加正则化或Dropout层防止过拟合

### 7.5 可视化问题

**问题**：无法生成或查看结果图像

**解决方案**：
- 确保Matplotlib已正确安装
- 检查图像保存路径是否正确
- 尝试直接在代码中使用`plt.show()`显示图像

## 8. 实验报告要求

### 8.1 报告结构

1. **实验概述**：实验目标、内容和技术栈
2. **环境搭建**：实验环境的搭建过程和遇到的问题
3. **代码分析**：项目代码结构和核心组件的分析
4. **实验过程**：
   - 基本演示运行结果
   - 超参数调整实验
   - 扩展实验设计与实现
5. **结果分析**：
   - 损失曲线分析
   - 性能指标分析
   - 预测结果分析
6. **结论与总结**：实验结论、收获和体会
7. **参考文献**：参考的书籍、论文或网站

### 8.2 报告要求

1. **内容完整**：包含上述所有结构的内容
2. **数据支撑**：使用实验数据和图表支撑结论
3. **分析深入**：不仅描述现象，还要分析原因
4. **格式规范**：使用清晰的标题、段落、图表和引用格式
5. **语言流畅**：使用准确、简洁、专业的语言

### 8.3 图表要求

1. **损失曲线**：展示训练和验证损失随轮数的变化
2. **预测值与真实值对比**：散点图展示模型预测的准确性
3. **超参数影响**：对比不同超参数配置下的模型性能

## 9. 实验评估标准

### 9.1 基本要求（60分）

1. 成功搭建实验环境（10分）
2. 理解项目代码结构和核心组件（20分）
3. 成功运行演示脚本，获得合理的实验结果（30分）

### 9.2 进阶要求（30分）

1. 完成超参数调整实验，分析超参数对模型性能的影响（15分）
2. 完成至少一个扩展实验（15分）

### 9.3 优秀要求（10分）

1. 完成多个扩展实验，展示创新能力（5分）
2. 撰写高质量的实验报告，分析深入，结论明确（5分）

## 10. 注意事项

1. **代码规范**：保持代码的可读性和可维护性，添加适当的注释
2. **实验记录**：详细记录实验过程、参数设置和实验结果
3. **结果复现**：确保实验结果可复现（设置随机种子）
4. **创新思考**：在实验过程中积极思考，提出问题和解决方案
5. **学术诚信**：独立完成实验，不抄袭他人代码和实验报告

## 11. 资源链接

1. **NumPy官方文档**：https://numpy.org/doc/stable/
2. **Scikit-learn官方文档**：https://scikit-learn.org/stable/documentation.html
3. **Matplotlib官方文档**：https://matplotlib.org/stable/contents.html
4. **UCI机器学习仓库**：https://archive.ics.uci.edu/ml/index.php
5. **Boston Housing数据集**：https://archive.ics.uci.edu/ml/datasets/Housing

---

希望本实验指南能帮助你顺利完成MLP神经网络实验！如果你在实验过程中遇到任何问题，请参考常见问题与解决方案，或向老师和同学寻求帮助。
