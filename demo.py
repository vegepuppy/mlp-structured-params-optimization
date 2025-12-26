import numpy as np
import matplotlib.pyplot as plt
from mlp import MLP, Dense, ReLU, Linear, MSE, Adam, BostonHousingLoader
from structured_mlp_utils import convert_dense_to_low_rank, count_parameters, calculate_storage_size, measure_inference_time

# 配置Matplotlib支持中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']  # 设置中文字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 1. 加载和预处理数据集
data_loader = BostonHousingLoader(test_size=0.2, random_state=42)
X_train, X_test, y_train, y_test = data_loader.load_data()

print(f"训练集大小: {X_train.shape[0]} 样本")
print(f"测试集大小: {X_test.shape[0]} 样本")
print(f"特征数量: {X_train.shape[1]}")

# 设置随机种子以确保可复现性
np.random.seed(42)

# 训练超参数
epochs = 100
batch_size = 32
learning_rate = 0.001

# =========================================
# 原有方案：使用稠密矩阵的MLP
# =========================================
print("\n" + "="*50)
print("原有方案：使用稠密矩阵的MLP")
print("="*50)

# 构建原有MLP模型
original_model = MLP()

# 添加层：13→64(ReLU)→32(ReLU)→1(Linear)
original_model.add(Dense(input_size=13, output_size=64, initialization='he'))
original_model.add(ReLU())
original_model.add(Dense(input_size=64, output_size=32, initialization='he'))
original_model.add(ReLU())
original_model.add(Dense(input_size=32, output_size=1, initialization='he'))
original_model.add(Linear())

# 设置损失函数和优化器
original_model.set_loss(MSE())
original_model.set_optimizer(Adam(learning_rate=learning_rate))

# 训练原有模型
print(f"\n开始训练原有模型，共 {epochs} 轮，批次大小 {batch_size}")
original_history = original_model.train(X_train, y_train, X_val=X_test, y_val=y_test, epochs=epochs, batch_size=batch_size)

# 评估原有模型性能
print("\n评估原有模型性能：")
original_metrics = original_model.evaluate(X_test, y_test)

print(f"测试集 MSE: {original_metrics['mse']:.4f}")
print(f"测试集 MAE: {original_metrics['mae']:.4f}")
print(f"测试集 R²: {original_metrics['r2']:.4f}")

# =========================================
# 优化方案：使用低秩矩阵分解的MLP
# =========================================
print("\n" + "="*50)
print("优化方案：使用低秩矩阵分解的MLP")
print("="*50)

# 构建优化MLP模型
optimized_model = MLP()

# 添加层：13→64(ReLU)→32(ReLU)→1(Linear)
optimized_model.add(Dense(input_size=13, output_size=64, initialization='he'))
optimized_model.add(ReLU())
optimized_model.add(Dense(input_size=64, output_size=32, initialization='he'))
optimized_model.add(ReLU())
optimized_model.add(Dense(input_size=32, output_size=1, initialization='he'))
optimized_model.add(Linear())

# 设置损失函数和优化器
optimized_model.set_loss(MSE())
optimized_model.set_optimizer(Adam(learning_rate=learning_rate))

# 将优化模型中的Dense层转换为LowRankDense层
# 使用更小的rank值实现参数量减少
optimized_model = convert_dense_to_low_rank(optimized_model, rank=8)

# 训练优化模型
print(f"\n开始训练优化模型，共 {epochs} 轮，批次大小 {batch_size}")
optimized_history = optimized_model.train(X_train, y_train, X_val=X_test, y_val=y_test, epochs=epochs, batch_size=batch_size)

# 评估优化模型性能
print("\n评估优化模型性能：")
optimized_metrics = optimized_model.evaluate(X_test, y_test)

print(f"测试集 MSE: {optimized_metrics['mse']:.4f}")
print(f"测试集 MAE: {optimized_metrics['mae']:.4f}")
print(f"测试集 R²: {optimized_metrics['r2']:.4f}")

# =========================================
# 性能对比分析
# =========================================
print("\n" + "="*60)
print("原有方案与优化方案性能对比")
print("="*60)

# 计算收敛迭代次数（MSE < 15）
def calculate_convergence_epochs(history, threshold=15.0):
    for epoch, loss in enumerate(history['val_loss'], 1):
        if loss < threshold:
            return epoch
    return epochs  # 如果未达到阈值，返回总轮数

original_convergence = calculate_convergence_epochs(original_history)
optimized_convergence = calculate_convergence_epochs(optimized_history)

# 计算参数量
original_params = count_parameters(original_model)
optimized_params = count_parameters(optimized_model)

# 计算模型存储大小
original_storage = calculate_storage_size(original_model)
optimized_storage = calculate_storage_size(optimized_model)

# 测量单批次推理耗时
try:
    original_inference_time = measure_inference_time(original_model, X_test, batch_size=batch_size)
    optimized_inference_time = measure_inference_time(optimized_model, X_test, batch_size=batch_size)
except Exception as e:
    original_inference_time = 0.0
    optimized_inference_time = 0.0
    print(f"\n测量推理耗时失败: {e}")

# 打印对比表格
print("\n" + "="*90)
print(f"| {'对比维度':<24} | {'原有稠密MLP':<30} | {'结构化参数MLP':<30} |")
print(f"|{'-'*26}|{'-'*32}|{'-'*32}|")

# 1. 全连接层参数量
print(f"| {'全连接层参数量（个）':<24} | {original_params:<30,d} | {optimized_params:<30,d} |")

# 2. 训练收敛迭代次数
print(f"| {'训练收敛迭代次数':<24} | {original_convergence:<30} | {optimized_convergence:<30} |")

# 3. 最终训练集损失
print(f"| {'最终训练集损失（MSE）':<24} | {original_history['train_loss'][-1]:<30.4f} | {optimized_history['train_loss'][-1]:<30.4f} |")

# 4. 最终测试集损失
print(f"| {'最终测试集损失（MSE）':<24} | {original_metrics['mse']:<30.4f} | {optimized_metrics['mse']:<30.4f} |")

# 5. 单批次推理耗时
print(f"| {'单批次推理耗时（秒）':<24} | {original_inference_time:<30.6f} | {optimized_inference_time:<30.6f} |")

# 6. 模型存储大小
print(f"| {'模型存储大小（字节）':<24} | {original_storage:<30,d} | {optimized_storage:<30,d} |")

print("="*90)

# 计算优化率
params_reduction = (original_params - optimized_params) / original_params * 100
storage_reduction = (original_storage - optimized_storage) / original_storage * 100

print(f"\n优化效果总结：")
print(f"- 参数量减少: {params_reduction:.2f}%")
print(f"- 模型存储减少: {storage_reduction:.2f}%")
# 避免除零错误
if original_inference_time > 0:
    inference_time_change = ((optimized_inference_time - original_inference_time) / original_inference_time * 100)
else:
    inference_time_change = 0.0
print(f"- 推理速度变化: {inference_time_change:.2f}%")
print(f"- 测试集MSE变化: {((optimized_metrics['mse'] - original_metrics['mse']) / original_metrics['mse'] * 100):.2f}%")

# =========================================
# 可视化训练曲线对比
# =========================================
print("\n" + "="*50)
print("可视化训练曲线对比")
print("="*50)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# 绘制训练曲线对比
axes[0].plot(range(1, epochs+1), original_history['train_loss'], label='原有模型-训练损失', color='blue', linewidth=2)
axes[0].plot(range(1, epochs+1), original_history['val_loss'], label='原有模型-验证损失', color='blue', linestyle='--', linewidth=2)
axes[0].plot(range(1, epochs+1), optimized_history['train_loss'], label='优化模型-训练损失', color='red', linewidth=2)
axes[0].plot(range(1, epochs+1), optimized_history['val_loss'], label='优化模型-验证损失', color='red', linestyle='--', linewidth=2)
axes[0].set_title('原有模型与优化模型训练曲线对比')
axes[0].set_xlabel('轮数')
axes[0].set_ylabel('MSE损失')
axes[0].legend()
axes[0].grid(True)

# 绘制预测与真实值对比图
original_predicted = original_model.predict(X_test)
optimized_predicted = optimized_model.predict(X_test)

axes[1].scatter(y_test, original_predicted, alpha=0.5, color='blue', label='原有模型预测值')
axes[1].scatter(y_test, optimized_predicted, alpha=0.5, color='red', label='优化模型预测值')
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2, label='完美预测')
axes[1].set_title('原有模型与优化模型预测值对比')
axes[1].set_xlabel('真实房价')
axes[1].set_ylabel('预测房价')
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()

# 保存结果图像
plt.savefig('boston_housing_comparison.png', dpi=300, bbox_inches='tight')
print("\n对比结果图像已保存为 boston_housing_comparison.png")

# 保存性能指标数据到JSON文件
import json

metrics_data = {
    'original': {
        'params': original_params,
        'inference_time': original_inference_time,
        'storage': original_storage,
        'test_mse': original_metrics['mse'],
        'train_loss': original_history['train_loss'],
        'val_loss': original_history['val_loss']
    },
    'optimized': {
        'params': optimized_params,
        'inference_time': optimized_inference_time,
        'storage': optimized_storage,
        'test_mse': optimized_metrics['mse'],
        'train_loss': optimized_history['train_loss'],
        'val_loss': optimized_history['val_loss']
    },
    'hyperparameters': {
        'epochs': epochs,
        'batch_size': batch_size,
        'learning_rate': learning_rate
    }
}

with open('performance_metrics.json', 'w', encoding='utf-8') as f:
    json.dump(metrics_data, f, ensure_ascii=False, indent=4)

print(f"\n性能指标数据已保存到 performance_metrics.json")

# 显示图像
plt.show()
