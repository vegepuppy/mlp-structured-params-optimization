import numpy as np

class Loss:
    """损失函数基类"""
    def __init__(self):
        pass
        
    def forward(self, y_true, y_pred):
        """前向传播计算损失
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            
        Returns:
            损失值
        """
        raise NotImplementedError
        
    def backward(self, y_true, y_pred):
        """反向传播计算梯度
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
            
        Returns:
            梯度
        """
        raise NotImplementedError

class MSE(Loss):
    """均方误差损失函数，用于回归任务"""
    def forward(self, y_true, y_pred):
        """前向传播计算MSE损失
        
        Args:
            y_true: 真实标签，形状为 (batch_size, output_size)
            y_pred: 预测标签，形状为 (batch_size, output_size)
            
        Returns:
            损失值
        """
        self.y_true = y_true
        self.y_pred = y_pred
        # 计算每个样本的损失，然后取平均值
        loss = np.mean((y_true - y_pred) ** 2)
        return loss
        
    def backward(self):
        """反向传播计算梯度
        
        Returns:
            梯度，形状与y_pred相同
        """
        # MSE的导数：2 * (y_pred - y_true) / N，其中N是样本数
        batch_size = self.y_true.shape[0]
        gradient = 2 * (self.y_pred - self.y_true) / batch_size
        return gradient
