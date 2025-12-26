import numpy as np

class Optimizer:
    """优化器基类"""
    def __init__(self, learning_rate=0.001):
        """
        初始化优化器
        
        Args:
            learning_rate: 学习率
        """
        self.learning_rate = learning_rate
        
    def update(self, weights, biases, weights_gradient, biases_gradient):
        """
        更新参数
        
        Args:
            weights: 当前权重
            biases: 当前偏置
            weights_gradient: 权重梯度
            biases_gradient: 偏置梯度
            
        Returns:
            更新后的权重和偏置
        """
        raise NotImplementedError

class SGD(Optimizer):
    """随机梯度下降优化器，支持动量"""
    def __init__(self, learning_rate=0.001, momentum=0.0):
        """
        初始化SGD优化器
        
        Args:
            learning_rate: 学习率
            momentum: 动量参数，0表示不使用动量
        """
        super().__init__(learning_rate)
        self.momentum = momentum
        self.weights_velocity = None
        self.biases_velocity = None
        
    def update(self, weights, biases, weights_gradient, biases_gradient):
        """
        使用SGD更新参数
        
        Args:
            weights: 当前权重
            biases: 当前偏置
            weights_gradient: 权重梯度
            biases_gradient: 偏置梯度
            
        Returns:
            更新后的权重和偏置
        """
        # 初始化速度（如果是第一次更新）
        if self.weights_velocity is None:
            self.weights_velocity = np.zeros_like(weights)
            self.biases_velocity = np.zeros_like(biases)
            
        # 计算动量项
        self.weights_velocity = self.momentum * self.weights_velocity - self.learning_rate * weights_gradient
        self.biases_velocity = self.momentum * self.biases_velocity - self.learning_rate * biases_gradient
        
        # 更新参数
        updated_weights = weights + self.weights_velocity
        updated_biases = biases + self.biases_velocity
        
        return updated_weights, updated_biases

class Adam(Optimizer):
    """Adam优化器（自适应矩估计）"""
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        """
        初始化Adam优化器
        
        Args:
            learning_rate: 学习率
            beta1: 一阶矩估计的指数衰减率
            beta2: 二阶矩估计的指数衰减率
            epsilon: 防止除零的小常数
        """
        super().__init__(learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        
        # 一阶矩（动量）
        self.weights_m = None
        self.biases_m = None
        
        # 二阶矩（RMSProp）
        self.weights_v = None
        self.biases_v = None
        
        # 时间步
        self.t = 0
        
    def update(self, weights, biases, weights_gradient, biases_gradient):
        """
        使用Adam更新参数
        
        Args:
            weights: 当前权重
            biases: 当前偏置
            weights_gradient: 权重梯度
            biases_gradient: 偏置梯度
            
        Returns:
            更新后的权重和偏置
        """
        # 时间步加1
        self.t += 1
        
        # 初始化矩估计（如果是第一次更新）
        if self.weights_m is None:
            self.weights_m = np.zeros_like(weights)
            self.biases_m = np.zeros_like(biases)
            self.weights_v = np.zeros_like(weights)
            self.biases_v = np.zeros_like(biases)
        
        # 更新一阶矩估计（动量）
        self.weights_m = self.beta1 * self.weights_m + (1 - self.beta1) * weights_gradient
        self.biases_m = self.beta1 * self.biases_m + (1 - self.beta1) * biases_gradient
        
        # 更新二阶矩估计（RMSProp）
        self.weights_v = self.beta2 * self.weights_v + (1 - self.beta2) * (weights_gradient ** 2)
        self.biases_v = self.beta2 * self.biases_v + (1 - self.beta2) * (biases_gradient ** 2)
        
        # 偏差校正
        weights_m_corrected = self.weights_m / (1 - self.beta1 ** self.t)
        biases_m_corrected = self.biases_m / (1 - self.beta1 ** self.t)
        
        weights_v_corrected = self.weights_v / (1 - self.beta2 ** self.t)
        biases_v_corrected = self.biases_v / (1 - self.beta2 ** self.t)
        
        # 更新参数
        updated_weights = weights - self.learning_rate * weights_m_corrected / (np.sqrt(weights_v_corrected) + self.epsilon)
        updated_biases = biases - self.learning_rate * biases_m_corrected / (np.sqrt(biases_v_corrected) + self.epsilon)
        
        return updated_weights, updated_biases
