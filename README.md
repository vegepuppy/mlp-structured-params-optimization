# 多层感知机(MLP)神经网络项目

## 项目简介

本项目是一个基于NumPy实现的完整多层感知机(MLP)神经网络库，用于解决回归问题，特别是Boston Housing房价预测问题。该项目不使用任何深度学习框架（如TensorFlow、PyTorch），完全基于NumPy实现神经网络的所有核心组件，包括层、激活函数、损失函数、优化器和完整的模型架构。

## 技术栈

- **核心语言**：Python 3.8+
- **核心库**：NumPy 1.21+（用于矩阵运算）
- **数据处理**：Pandas、Scikit-learn（用于数据加载、分割和标准化）
- **可视化**：Matplotlib（用于结果展示）
- **网络请求**：Requests（用于下载数据集）

## 项目结构

```
lab1-mlp/
├──mlp/                    # 核心模块目录
│  ├──__init__.py          # 模块初始化文件，导出主要组件
│  ├──activations.py       # 激活函数实现
│  ├──datasets.py          # 数据集加载器
│  ├──layers.py            # 神经网络层实现
│  ├──losses.py            # 损失函数实现
│  ├──model.py             # MLP模型实现
│  └──optimizers.py        # 优化器实现
├──demo.py                 # 演示脚本，完整的训练和评估流程
├──demo_advanced.py        # 高级API使用演示
├──requirements.txt        # 依赖列表
├──README.md               # 项目说明文档
├──EXPERIMENT_GUIDE.md     # 详细的实验指南
└──boston_housing_results.png # 示例结果图（运行 demo.py生成）
```

## 安装说明

### 1. 克隆或下载项目

```bash
git clone <repository-url>
cd lab1-mlp
```

### 2. 安装依赖

使用pip安装所需依赖：

```bash
pip install -r requirements.txt
```

## 快速开始

### 运行演示脚本

最简单的方式是运行预定义的演示脚本：

```bash
python demo.py
```

这个脚本将：
1. 加载和预处理Boston Housing数据集
2. 构建一个MLP模型（13→64(ReLU)→32(ReLU)→1(Linear)）
3. 使用Adam优化器和MSE损失函数训练模型
4. 评估模型性能
5. 进行示例预测
6. 可视化训练曲线和预测结果

### 基本使用示例

```python
from mlp import MLP, Dense, ReLU, Linear, MSE, Adam, BostonHousingLoader

# 1. 加载数据集
data_loader = BostonHousingLoader(test_size=0.2, random_state=42)
X_train, X_test, y_train, y_test = data_loader.load_data()

# 2. 构建模型
model = MLP()
model.add(Dense(input_size=13, output_size=64, initialization='he'))
model.add(ReLU())
model.add(Dense(input_size=64, output_size=32, initialization='he'))
model.add(ReLU())
model.add(Dense(input_size=32, output_size=1, initialization='he'))
model.add(Linear())

# 3. 设置损失函数和优化器
model.set_loss(MSE())
model.set_optimizer(Adam(learning_rate=0.001))

# 4. 训练模型
model.train(X_train, y_train, X_val=X_test, y_val=y_test, epochs=100, batch_size=32)

# 5. 评估模型
metrics = model.evaluate(X_test, y_test)
print(f"MSE: {metrics['mse']:.4f}")
print(f"MAE: {metrics['mae']:.4f}")
print(f"R²: {metrics['r2']:.4f}")

# 6. 预测
predictions = model.predict(X_test)
```

## 模型构建与训练指南

### 1. 创建MLP模型

有两种方式创建MLP模型：

**方式1：初始化时指定损失函数和优化器**
```python
from mlp import MLP, MSE, Adam

model = MLP(
    loss=MSE(),
    optimizer=Adam(learning_rate=0.001)
)
```

**方式2：先创建模型，再设置组件**
```python
from mlp import MLP, MSE, SGD

model = MLP()
model.set_loss(MSE())
model.set_optimizer(SGD(learning_rate=0.01, momentum=0.9))
```

### 2. 添加层

```python
from mlp import Dense, ReLU, Linear

# 添加全连接层和激活函数
model.add(Dense(input_size=13, output_size=64, initialization='he'))
model.add(ReLU())
model.add(Dense(input_size=64, output_size=32, initialization='he'))
model.add(ReLU())
model.add(Dense(input_size=32, output_size=1, initialization='he'))
model.add(Linear())  # 回归任务使用Linear激活函数
```

### 3. 训练模型

```python
# 基本训练
model.train(X_train, y_train, epochs=100, batch_size=32)

# 带验证集的训练
model.train(X_train, y_train, X_val=X_test, y_val=y_test, epochs=100, batch_size=32)
```

### 4. 评估和预测

```python
# 评估模型性能
metrics = model.evaluate(X_test, y_test)

# 预测新数据
predictions = model.predict(new_data)
```

## API参考

### 模型组件

#### `MLP` 类
- `__init__(loss=None, optimizer=None)`：初始化MLP模型
- `add_layer(layer)`：添加层到模型
- `add(layer)`：`add_layer`的别名
- `set_loss(loss)`：设置损失函数
- `set_optimizer(optimizer)`：设置优化器
- `forward(X)`：前向传播
- `backward(y_true, y_pred)`：反向传播
- `update()`：更新参数
- `train(X_train, y_train, X_val=None, y_val=None, epochs=100, batch_size=32)`：训练模型
- `evaluate(X_test, y_test)`：评估模型性能
- `predict(X)`：预测新数据

### 层组件

#### `Dense` 类
- `__init__(input_size, output_size, initialization='he')`：初始化全连接层
- `forward(input_data)`：前向传播
- `backward(output_gradient)`：反向传播
- `update_params(optimizer)`：更新参数

### 激活函数

#### `ReLU` 类
- `forward(input_data)`：ReLU激活前向传播
- `backward(output_gradient)`：ReLU激活反向传播

#### `Sigmoid` 类
- `forward(input_data)`：Sigmoid激活前向传播
- `backward(output_gradient)`：Sigmoid激活反向传播

#### `Tanh` 类
- `forward(input_data)`：Tanh激活前向传播
- `backward(output_gradient)`：Tanh激活反向传播

#### `Linear` 类
- `forward(input_data)`：Linear激活前向传播
- `backward(output_gradient)`：Linear激活反向传播

### 损失函数

#### `MSE` 类
- `forward(y_true, y_pred)`：计算MSE损失
- `backward()`：计算MSE损失梯度

### 优化器

#### `SGD` 类
- `__init__(learning_rate=0.001, momentum=0.0)`：初始化SGD优化器
- `update(weights, biases, weights_gradient, biases_gradient)`：更新参数

#### `Adam` 类
- `__init__(learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8)`：初始化Adam优化器
- `update(weights, biases, weights_gradient, biases_gradient)`：更新参数

### 数据集加载器

#### `BostonHousingLoader` 类
- `__init__(test_size=0.2, random_state=42)`：初始化数据集加载器
- `load_data()`：加载和预处理数据集
- `preprocess_new_data(new_data)`：预处理新数据

## 常见问题

### 1. 安装依赖时遇到问题

**问题**：`pip install -r requirements.txt` 失败

**解决方案**：
- 确保Python版本为3.8或更高
- 尝试更新pip：`pip install --upgrade pip`
- 尝试单独安装每个依赖：
  ```bash
  pip install numpy>=1.21.0
  pip install pandas>=1.3.0
  pip install scikit-learn>=0.24.0
  pip install matplotlib>=3.4.0
  pip install requests>=2.26.0
  ```

### 2. 运行demo.py时出现网络错误

**问题**：无法下载Boston Housing数据集

**解决方案**：
- 检查网络连接
- 尝试手动下载数据集并放置在项目目录中
- 数据集URL：https://archive.ics.uci.edu/ml/machine-learning-databases/housing/housing.data

### 3. 模型训练时损失不下降

**解决方案**：
- 调整学习率（通常Adam使用0.001，SGD使用0.01或0.1）
- 尝试不同的优化器（Adam通常比SGD收敛更快）
- 增加训练轮数
- 检查数据预处理是否正确
- 尝试不同的模型架构（调整隐藏层大小或层数）

### 4. 模型过拟合

**解决方案**：
- 增加训练数据（如果可能）
- 减少模型复杂度（减少隐藏层大小或层数）
- 添加正则化（L1/L2正则化，目前未实现，可作为扩展功能）
- 使用更小的批次大小

## 扩展功能建议

- 添加L1/L2正则化
- 实现Dropout层
- 支持更多的损失函数（如MAE）
- 支持更多的激活函数（如LeakyReLU、ELU）
- 添加更多的优化器（如RMSProp、Adagrad）
- 支持分类任务

## 许可证

本项目采用MIT许可证，可自由使用和修改。

## 作者

本项目由[作者名称]创建，用于深度学习课程实验。
