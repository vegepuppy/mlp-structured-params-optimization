import numpy as np
import matplotlib.pyplot as plt
from mlp import MLP, Dense, ReLU, Linear, MSE, Adam, BostonHousingLoader

# 配置Matplotlib支持中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']  # 设置中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 1. 加载和预处理数据集
data_loader = BostonHousingLoader(test_size=0.2, random_state=42)
X_train, X_test, y_train, y_test = data_loader.load_data()

print(f"训练集大小: {X_train.shape[0]} 样本")
print(f"测试集大小: {X_test.shape[0]} 样本")
print(f"特征数量: {X_train.shape[1]}")

# 2. 构建MLP模型
model = MLP()

# 添加层：13→64(ReLU)→32(ReLU)→1(Linear)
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
epochs = 100
batch_size = 32

print(f"\n开始训练模型，共 {epochs} 轮，批次大小 {batch_size}")
history = model.train(X_train, y_train, X_val=X_test, y_val=y_test, epochs=epochs, batch_size=batch_size)

# 5. 评估模型性能
print("\n评估模型性能：")
metrics = model.evaluate(X_test, y_test)

print(f"测试集 MSE: {metrics['mse']:.4f}")
print(f"测试集 MAE: {metrics['mae']:.4f}")
print(f"测试集 R²: {metrics['r2']:.4f}")

# 6. 进行示例预测
print("\n示例预测：")
# 选择前5个测试样本进行预测
for i in range(5):
    sample = X_test[i].reshape(1, -1)
    true_price = y_test[i][0]
    predicted_price = model.predict(sample)[0][0]
    print(f"样本 {i+1}: 真实房价 = {true_price:.2f}, 预测房价 = {predicted_price:.2f}, 误差 = {abs(true_price - predicted_price):.2f}")

# 7. 可视化训练曲线和预测结果
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# 绘制训练曲线
axes[0].plot(range(1, epochs+1), history['train_loss'], label='训练损失')
axes[0].plot(range(1, epochs+1), history['val_loss'], label='验证损失')
axes[0].set_title('训练和验证损失曲线')
axes[0].set_xlabel('轮数')
axes[0].set_ylabel('MSE损失')
axes[0].legend()
axes[0].grid(True)

# 绘制预测与真实值对比图
predicted_values = model.predict(X_test)
axes[1].scatter(y_test, predicted_values, alpha=0.7)
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[1].set_title('预测值与真实值对比')
axes[1].set_xlabel('真实房价')
axes[1].set_ylabel('预测房价')
axes[1].grid(True)

plt.tight_layout()

# 8. 保存结果图像
plt.savefig('boston_housing_results.png', dpi=300, bbox_inches='tight')
print("\n结果图像已保存为 boston_housing_results.png")

# 显示图像
plt.show()
