import numpy as np
import matplotlib.pyplot as plt
from mlp import MLP, Dense, ReLU, Linear, MSE, Adam, SGD, BostonHousingLoader

# 1. 加载和预处理数据集
data_loader = BostonHousingLoader(test_size=0.2, random_state=42)
X_train, X_test, y_train, y_test = data_loader.load_data()

print(f"训练集大小: {X_train.shape[0]} 样本")
print(f"测试集大小: {X_test.shape[0]} 样本")
print(f"特征数量: {X_train.shape[1]}")

# 模型构建方式1：初始化时指定损失函数和优化器
print("\n=== 模型构建方式1：初始化时指定损失函数和优化器 ===")

# 初始化模型时直接指定损失函数和优化器
model1 = MLP(
    loss=MSE(),
    optimizer=Adam(learning_rate=0.001)
)

# 添加层：13→32(ReLU)→16(ReLU)→1(Linear)
model1.add(Dense(input_size=13, output_size=32, initialization='he'))
model1.add(ReLU())
model1.add(Dense(input_size=32, output_size=16, initialization='he'))
model1.add(ReLU())
model1.add(Dense(input_size=16, output_size=1, initialization='he'))
model1.add(Linear())

# 训练模型（10轮，快速演示）
epochs = 10
batch_size = 32

print(f"\n开始训练模型1，共 {epochs} 轮，批次大小 {batch_size}")
history1 = model1.train(X_train, y_train, X_val=X_test, y_val=y_test, epochs=epochs, batch_size=batch_size)

# 评估模型性能
print("\n评估模型1性能：")
metrics1 = model1.evaluate(X_test, y_test)
print(f"测试集 MSE: {metrics1['mse']:.4f}")
print(f"测试集 MAE: {metrics1['mae']:.4f}")
print(f"测试集 R²: {metrics1['r2']:.4f}")

# 模型构建方式2：分别设置各组件
print("\n\n=== 模型构建方式2：分别设置各组件 ===")

# 初始化空模型
model2 = MLP()

# 添加层：13→32(ReLU)→16(ReLU)→1(Linear)
model2.add_layer(Dense(input_size=13, output_size=32, initialization='he'))
model2.add_layer(ReLU())
model2.add_layer(Dense(input_size=32, output_size=16, initialization='he'))
model2.add_layer(ReLU())
model2.add_layer(Dense(input_size=16, output_size=1, initialization='he'))
model2.add_layer(Linear())

# 分别设置损失函数和优化器（使用SGD替代Adam）
model2.set_loss(MSE())
model2.set_optimizer(SGD(learning_rate=0.01, momentum=0.9))

# 训练模型（10轮，快速演示）
print(f"\n开始训练模型2，共 {epochs} 轮，批次大小 {batch_size}")
history2 = model2.train(X_train, y_train, X_val=X_test, y_val=y_test, epochs=epochs, batch_size=batch_size)

# 评估模型性能
print("\n评估模型2性能：")
metrics2 = model2.evaluate(X_test, y_test)
print(f"测试集 MSE: {metrics2['mse']:.4f}")
print(f"测试集 MAE: {metrics2['mae']:.4f}")
print(f"测试集 R²: {metrics2['r2']:.4f}")

# 比较两种模型的性能
print("\n\n=== 模型性能比较 ===")
print(f"模型1（Adam优化器）最终验证损失: {history1['val_loss'][-1]:.4f}")
print(f"模型2（SGD+动量优化器）最终验证损失: {history2['val_loss'][-1]:.4f}")

# 可视化两种模型的训练曲线
plt.figure(figsize=(12, 6))

# 绘制模型1的训练曲线
plt.plot(range(1, epochs+1), history1['train_loss'], label='模型1 - 训练损失', color='blue', linestyle='-')
plt.plot(range(1, epochs+1), history1['val_loss'], label='模型1 - 验证损失', color='blue', linestyle='--')

# 绘制模型2的训练曲线
plt.plot(range(1, epochs+1), history2['train_loss'], label='模型2 - 训练损失', color='red', linestyle='-')
plt.plot(range(1, epochs+1), history2['val_loss'], label='模型2 - 验证损失', color='red', linestyle='--')

plt.title('两种模型构建方式的训练曲线比较')
plt.xlabel('轮数')
plt.ylabel('MSE损失')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

print("\n演示完成！")
print("- 模型构建方式1：在初始化时直接指定损失函数和优化器")
print("- 模型构建方式2：先初始化空模型，再分别添加层和设置组件")
print("两种方式都可以成功构建和训练MLP模型")
