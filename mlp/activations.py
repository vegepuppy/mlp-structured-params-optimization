import numpy as np
from .layers import Layer

class Activation(Layer):
    """激活函数基类，继承自Layer"""
    def __init__(self):
        super().__init__()
        
    def forward(self, input_data):
        """前向传播"""
        raise NotImplementedError
        
    def backward(self, output_gradient):
        """反向传播"""
        raise NotImplementedError

class ReLU(Activation):
    """ReLU激活函数"""
    def forward(self, input_data):
        """前向传播
        
        Args:
            input_data: 输入数据
            
        Returns:
            ReLU激活后的数据
        """
        self.input = input_data
        self.output = np.maximum(0, input_data)
        return self.output
        
    def backward(self, output_gradient):
        """反向传播
        
        Args:
            output_gradient: 输出梯度
            
        Returns:
            输入梯度
        """
        # ReLU的导数：输入大于0时为1，否则为0
        input_gradient = output_gradient.copy()
        input_gradient[self.input <= 0] = 0
        return input_gradient

class Sigmoid(Activation):
    """Sigmoid激活函数"""
    def forward(self, input_data):
        """前向传播
        
        Args:
            input_data: 输入数据
            
        Returns:
            Sigmoid激活后的数据
        """
        self.input = input_data
        self.output = 1 / (1 + np.exp(-input_data))
        return self.output
        
    def backward(self, output_gradient):
        """反向传播
        
        Args:
            output_gradient: 输出梯度
            
        Returns:
            输入梯度
        """
        # Sigmoid的导数：output * (1 - output)
        sigmoid_derivative = self.output * (1 - self.output)
        return output_gradient * sigmoid_derivative

class Tanh(Activation):
    """Tanh激活函数"""
    def forward(self, input_data):
        """前向传播
        
        Args:
            input_data: 输入数据
            
        Returns:
            Tanh激活后的数据
        """
        self.input = input_data
        self.output = np.tanh(input_data)
        return self.output
        
    def backward(self, output_gradient):
        """反向传播
        
        Args:
            output_gradient: 输出梯度
            
        Returns:
            输入梯度
        """
        # Tanh的导数：1 - output^2
        tanh_derivative = 1 - self.output ** 2
        return output_gradient * tanh_derivative

class Linear(Activation):
    """Linear（恒等映射）激活函数，用于回归任务的输出层"""
    def forward(self, input_data):
        """前向传播
        
        Args:
            input_data: 输入数据
            
        Returns:
            与输入相同的数据
        """
        self.input = input_data
        self.output = input_data
        return self.output
        
    def backward(self, output_gradient):
        """反向传播
        
        Args:
            output_gradient: 输出梯度
            
        Returns:
            与输出梯度相同的输入梯度
        """
        # Linear的导数为1
        return output_gradient
