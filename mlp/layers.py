import numpy as np

class Layer:
    """神经网络层基类"""
    def __init__(self):
        self.input = None
        self.output = None
        
    def forward(self, input_data):
        """前向传播"""
        raise NotImplementedError
        
    def backward(self, output_gradient, learning_rate=None):
        """反向传播"""
        raise NotImplementedError
        
    def update_params(self, optimizer):
        """更新参数"""
        pass

class Dense(Layer):
    """全连接神经网络层"""
    def __init__(self, input_size, output_size, initialization='he'):
        """
        初始化全连接层
        
        Args:
            input_size: 输入特征数量
            output_size: 输出特征数量
            initialization: 权重初始化方式 ('he' 或 'xavier')
        """
        super().__init__()
        
        # 根据指定的初始化方式初始化权重
        if initialization == 'he':
            self.weights = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        elif initialization == 'xavier':
            self.weights = np.random.randn(input_size, output_size) * np.sqrt(1.0 / input_size)
        else:
            raise ValueError("Initialization method must be 'he' or 'xavier'")
            
        self.biases = np.zeros((1, output_size))
        
        # 梯度缓存
        self.weights_gradient = None
        self.biases_gradient = None
        
    def forward(self, input_data):
        """前向传播
        
        Args:
            input_data: 输入数据，形状为 (batch_size, input_size)
            
        Returns:
            输出数据，形状为 (batch_size, output_size)
        """
        self.input = input_data
        self.output = np.dot(input_data, self.weights) + self.biases
        return self.output
        
    def backward(self, output_gradient):
        """反向传播
        
        Args:
            output_gradient: 输出梯度，形状为 (batch_size, output_size)
            
        Returns:
            输入梯度，形状为 (batch_size, input_size)
        """
        # 计算权重和偏置的梯度
        self.weights_gradient = np.dot(self.input.T, output_gradient)
        self.biases_gradient = np.sum(output_gradient, axis=0, keepdims=True)
        
        # 计算输入梯度（传递给前一层）
        input_gradient = np.dot(output_gradient, self.weights.T)
        
        return input_gradient
        
    def update_params(self, optimizer):
        """使用优化器更新参数
        
        Args:
            optimizer: 优化器实例
        """
        self.weights, self.biases = optimizer.update(self.weights, self.biases, 
                                                  self.weights_gradient, self.biases_gradient)
