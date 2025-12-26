import numpy as np
from mlp.layers import Layer

class LowRankDense(Layer):
    """低秩矩阵分解的全连接层实现"""
    def __init__(self, input_size, output_size, rank=None, initialization='he'):
        """
        初始化低秩矩阵分解的全连接层
        
        Args:
            input_size: 输入特征数量
            output_size: 输出特征数量
            rank: 低秩矩阵的秩，默认取原矩阵秩的一半
            initialization: 权重初始化方式 ('he' 或 'xavier')
        """
        self.input_size = input_size
        self.output_size = output_size
        
        # 设置低秩矩阵的秩
        if rank is None:
            self.rank = min(input_size, output_size) // 2
        else:
            self.rank = rank
        
        # 根据指定的初始化方式初始化低秩矩阵
        if initialization == 'he':
            self.weights1 = np.random.randn(input_size, self.rank) * np.sqrt(2.0 / input_size)
            self.weights2 = np.random.randn(self.rank, output_size) * np.sqrt(2.0 / self.rank)
        elif initialization == 'xavier':
            self.weights1 = np.random.randn(input_size, self.rank) * np.sqrt(1.0 / input_size)
            self.weights2 = np.random.randn(self.rank, output_size) * np.sqrt(1.0 / self.rank)
        else:
            raise ValueError("Initialization method must be 'he' or 'xavier'")
            
        self.biases = np.zeros((1, output_size))
        
        # 梯度缓存
        self.weights1_gradient = None
        self.weights2_gradient = None
        self.biases_gradient = None
        
        # 输入缓存（用于反向传播）
        self.input = None
        self.hidden = None
        
    def forward(self, input_data):
        """
        前向传播：通过两次矩阵乘法替代原单次稠密矩阵乘法
        
        Args:
            input_data: 输入数据，形状为 (batch_size, input_size)
            
        Returns:
            输出数据，形状为 (batch_size, output_size)
        """
        self.input = input_data
        self.hidden = np.dot(input_data, self.weights1)  # 第一次矩阵乘法
        self.output = np.dot(self.hidden, self.weights2) + self.biases  # 第二次矩阵乘法 + 偏置
        return self.output
        
    def backward(self, output_gradient):
        """
        反向传播：计算低秩矩阵的梯度
        
        Args:
            output_gradient: 输出梯度，形状为 (batch_size, output_size)
            
        Returns:
            输入梯度，形状为 (batch_size, input_size)
        """
        # 计算 weights2 和 biases 的梯度
        self.weights2_gradient = np.dot(self.hidden.T, output_gradient)
        self.biases_gradient = np.sum(output_gradient, axis=0, keepdims=True)
        
        # 计算隐藏层梯度
        hidden_gradient = np.dot(output_gradient, self.weights2.T)
        
        # 计算 weights1 的梯度
        self.weights1_gradient = np.dot(self.input.T, hidden_gradient)
        
        # 计算输入梯度（传递给前一层）
        input_gradient = np.dot(hidden_gradient, self.weights1.T)
        
        return input_gradient
        
    def update_params(self, optimizer):
        """
        使用优化器更新低秩矩阵参数
        
        Args:
            optimizer: 优化器实例
        """
        # 为weights1和weights2分别创建独立的优化器实例
        # 这样可以避免Adam优化器状态变量形状冲突
        if not hasattr(self, 'optimizer_weights1') or not hasattr(self, 'optimizer_weights2'):
            # 创建两个独立的优化器实例
            self.optimizer_weights1 = type(optimizer)(
                learning_rate=optimizer.learning_rate,
                **{k: v for k, v in optimizer.__dict__.items() if k not in ['learning_rate', 't', 'weights_m', 'biases_m', 'weights_v', 'biases_v']}
            )
            self.optimizer_weights2 = type(optimizer)(
                learning_rate=optimizer.learning_rate,
                **{k: v for k, v in optimizer.__dict__.items() if k not in ['learning_rate', 't', 'weights_m', 'biases_m', 'weights_v', 'biases_v']}
            )
        
        # 为weights1创建临时偏置（仅用于满足优化器API）
        temp_biases = np.zeros((1, 1))
        temp_biases_gradient = np.zeros((1, 1))
        
        # 更新 weights1
        self.weights1, _ = self.optimizer_weights1.update(self.weights1, temp_biases, self.weights1_gradient, temp_biases_gradient)
        
        # 更新 weights2 和 biases
        self.weights2, self.biases = self.optimizer_weights2.update(self.weights2, self.biases, 
                                                                     self.weights2_gradient, self.biases_gradient)
    
    def get_total_parameters(self):
        """
        获取低秩矩阵分解后的总参数量
        
        Returns:
            总参数量
        """
        return self.weights1.size + self.weights2.size + self.biases.size
    
    def get_original_parameters(self):
        """
        获取原稠密矩阵的参数量（用于对比）
        
        Returns:
            原稠密矩阵的参数量
        """
        return self.input_size * self.output_size + self.biases.size


def convert_dense_to_low_rank(mlp_model, rank=None):
    """
    将MLP模型中的Dense层转换为低秩矩阵分解的LowRankDense层
    
    Args:
        mlp_model: 原MLP模型
        rank: 低秩矩阵的秩，默认取原矩阵秩的一半
        
    Returns:
        转换后的MLP模型（保持原模型结构不变）
    """
    import copy
    
    # 创建模型副本
    low_rank_model = copy.deepcopy(mlp_model)
    
    # 替换所有Dense层为LowRankDense层
    for i, layer in enumerate(low_rank_model.layers):
        if hasattr(layer, 'weights') and hasattr(layer, 'biases'):
            # 获取原Dense层的参数
            input_size = layer.weights.shape[0]
            output_size = layer.weights.shape[1]
            
            # 创建LowRankDense层
            low_rank_layer = LowRankDense(input_size, output_size, rank=rank, initialization='he')
            
            # 替换模型中的层
            low_rank_model.layers[i] = low_rank_layer
    
    # 重新设置优化器（为新的LowRankDense层创建优化器实例）
    if hasattr(low_rank_model, 'optimizer') and low_rank_model.optimizer is not None:
        low_rank_model.set_optimizer(low_rank_model.optimizer)
    
    return low_rank_model


def count_parameters(model):
    """
    计算模型的总参数量
    
    Args:
        model: MLP模型
        
    Returns:
        总参数量
    """
    total_params = 0
    for layer in model.layers:
        if hasattr(layer, 'get_total_parameters'):
            total_params += layer.get_total_parameters()
        elif hasattr(layer, 'weights') and hasattr(layer, 'biases'):
            total_params += layer.weights.size + layer.biases.size
    return total_params


def calculate_storage_size(model):
    """
    计算模型的存储大小（字节）
    
    Args:
        model: MLP模型
        
    Returns:
        存储大小（字节）
    """
    storage_size = 0
    for layer in model.layers:
        if hasattr(layer, 'weights1') and hasattr(layer, 'weights2') and hasattr(layer, 'biases'):
            storage_size += layer.weights1.nbytes
            storage_size += layer.weights2.nbytes
            storage_size += layer.biases.nbytes
        elif hasattr(layer, 'weights') and hasattr(layer, 'biases'):
            storage_size += layer.weights.nbytes
            storage_size += layer.biases.nbytes
    return storage_size


def measure_inference_time(model, X_test, batch_size=32, n_runs=1000):
    """
    测量模型的单批次推理耗时
    
    Args:
        model: MLP模型
        X_test: 测试数据
        batch_size: 批次大小
        n_runs: 运行次数（取平均值）
        
    Returns:
        平均推理耗时（秒）
    """
    import time
    
    # 确保输入数据足够大
    if X_test.shape[0] < batch_size:
        raise ValueError("Test data size is smaller than batch size")
    
    # 截取一个批次的数据
    X_batch = X_test[:batch_size]
    
    # 预热
    for _ in range(10):
        model.forward(X_batch)
    
    # 测量时间
    total_time = 0.0
    # 使用更精确的计时方法
    start_total = time.perf_counter()
    for _ in range(n_runs):
        model.forward(X_batch)
    end_total = time.perf_counter()
    total_time = end_total - start_total
    
    return total_time / n_runs