import numpy as np
import matplotlib.pyplot as plt
import json

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei']
plt.rcParams['axes.unicode_minus'] = False

# 从JSON文件加载性能指标数据
with open('performance_metrics.json', 'r', encoding='utf-8') as f:
    metrics_data = json.load(f)

# 提取数据
original_data = metrics_data['original']
optimized_data = metrics_data['optimized']

# 实验数据
metrics = ['参数量（个）', '推理耗时（秒）', '存储大小（字节）']

# 参数量和存储大小使用左侧Y轴，推理耗时使用右侧Y轴
o_params = original_data['params']
o_time = original_data['inference_time']
o_storage = original_data['storage']
o_values = [o_params, o_time, o_storage]

p_optimized_params = optimized_data['params']
p_time = optimized_data['inference_time']
p_storage = optimized_data['storage']
p_values = [p_optimized_params, p_time, p_storage]

# 创建图表和左侧Y轴
fig, ax1 = plt.subplots(figsize=(12, 7))

# 设置颜色
color1 = 'tab:blue'  # 原有模型颜色
color2 = 'tab:red'   # 优化模型颜色
color_time = 'tab:green'  # 时间指标颜色

# X轴位置
x = np.arange(len(metrics))
width = 0.35

# 绘制参数量和存储大小的柱状图（左侧Y轴）
# 原有模型
bar1_params = ax1.bar(x[0] - width/2, o_params, width, color=color1, label='原有模型-参数量')
bar1_storage = ax1.bar(x[2] - width/2, o_storage, width, color=color1, label='原有模型-存储大小')

# 优化模型
bar2_params = ax1.bar(x[0] + width/2, p_optimized_params, width, color=color2, label='优化模型-参数量')
bar2_storage = ax1.bar(x[2] + width/2, p_storage, width, color=color2, label='优化模型-存储大小')

# 设置左侧Y轴
ax1.set_xlabel('性能指标', fontsize=12, fontweight='bold')
ax1.set_ylabel('参数量/存储大小', fontsize=12, fontweight='bold', color=color1)
ax1.set_title('原有稠密MLP与结构化参数MLP的关键指标对比', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(metrics, fontsize=11)
ax1.tick_params(axis='y', labelcolor=color1)

# 创建右侧Y轴用于时间指标
ax2 = ax1.twinx()
ax2.set_ylabel('推理耗时（秒）', fontsize=12, fontweight='bold', color=color_time)

# 绘制时间指标的柱状图（右侧Y轴）
bar1_time = ax2.bar(x[1] - width/2, o_time, width, color=color1, edgecolor='black', linewidth=1.5, label='原有模型-推理耗时')
bar2_time = ax2.bar(x[1] + width/2, p_time, width, color=color2, edgecolor='black', linewidth=1.5, label='优化模型-推理耗时')
ax2.tick_params(axis='y', labelcolor=color_time)

# 调整右侧Y轴的刻度范围，使时间差异更加明显
time_min = min(o_time, p_time) * 0.9
time_max = max(o_time, p_time) * 1.1
ax2.set_ylim(time_min, time_max)

# 设置右侧Y轴的刻度为更精细的时间值
tick_spacing = (time_max - time_min) / 5
ax2.yaxis.set_major_locator(plt.MultipleLocator(tick_spacing))
ax2.tick_params(axis='y', labelsize=10)

# 合并图例
handles, labels = [], []
for ax in [ax1, ax2]:
    h, l = ax.get_legend_handles_labels()
    handles.extend(h)
    labels.extend(l)

# 移除重复的图例项
handles_labels = list(zip(handles, labels))
unique_handles_labels = []
seen_labels = set()
for h, l in handles_labels:
    if l not in seen_labels:
        seen_labels.add(l)
        unique_handles_labels.append((h, l))

# 显示图例
ax1.legend(*zip(*unique_handles_labels), loc='upper right', fontsize=10)

# 添加数值标签
def add_labels(bars, ax):
    for bar in bars:
        height = bar.get_height()
        if ax == ax1:
            # 参数量和存储大小使用科学计数法
            if height > 1000:
                label = f'{height:,}'
            else:
                label = f'{height}'
        else:
            # 时间使用科学计数法
            label = f'{height:.6f}'
        ax.annotate(label,
                    xy=(bar.get_x() + bar.get_width()/2, height),
                    xytext=(0, 3 if height > 0 else -15),
                    textcoords="offset points",
                    ha='center', va='bottom' if height > 0 else 'top',
                    fontsize=9, weight='bold')

# 添加所有柱状图的标签
add_labels(bar1_params, ax1)
add_labels(bar1_storage, ax1)
add_labels(bar2_params, ax1)
add_labels(bar2_storage, ax1)
add_labels(bar1_time, ax2)
add_labels(bar2_time, ax2)

# 调整布局
fig.tight_layout()

# 保存图表
plt.savefig('key_metrics_comparison.png', dpi=300, bbox_inches='tight')

print("关键指标对比图已生成并保存为 key_metrics_comparison.png")

# 显示图表
plt.show()