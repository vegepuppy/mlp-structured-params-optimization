import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

class MLP:
    """多层感知机(MLP)神经网络模型"""
    def __init__(self, loss=None, optimizer=None):
        """
        初始化MLP模型
        
        Args:
            loss: 损失函数实例
            optimizer: 优化器实例
        """
        self.layers = []
        self.loss = loss
        self.optimizer = optimizer
        
    def add_layer(self, layer):
        """
        添加层到模型
        
        Args:
            layer: 层实例
        """
        self.layers.append(layer)
        
    def add(self, layer):
        """
        add_layer的别名方法
        
        Args:
            layer: 层实例
        """
        self.add_layer(layer)
        
    def set_loss(self, loss):
        """
        设置损失函数
        
        Args:
            loss: 损失函数实例
        """
        self.loss = loss
        
    def set_optimizer(self, optimizer):
        """
        设置优化器
        
        Args:
            optimizer: 优化器类或实例
        """
        self.optimizer = optimizer
        
        # 为每个Dense层创建独立的优化器实例
        for layer in self.layers:
            if hasattr(layer, 'update_params'):
                # 如果optimizer是实例，创建一个新的实例
                if hasattr(optimizer, 'update'):
                    # 创建相同类型的新优化器实例
                    layer.optimizer = type(optimizer)(
                        learning_rate=optimizer.learning_rate,
                        **{k: v for k, v in optimizer.__dict__.items() if k not in ['learning_rate', 't', 'weights_m', 'biases_m', 'weights_v', 'biases_v']}
                    )
                else:
                    # 如果optimizer是类，直接使用
                    layer.optimizer = optimizer()
        
    def forward(self, X):
        """
        前向传播
        
        Args:
            X: 输入数据，形状为 (batch_size, input_size)
            
        Returns:
            模型输出，形状为 (batch_size, output_size)
        """
        output = X
        for layer in self.layers:
            output = layer.forward(output)
        return output
        
    def backward(self, y_true, y_pred):
        """
        反向传播
        
        Args:
            y_true: 真实标签
            y_pred: 预测标签
        """
        # 计算输出层的梯度
        gradient = self.loss.backward()
        
        # 反向传播梯度
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)
        
    def update(self):
        """
        更新所有可训练层的参数
        """
        for layer in self.layers:
            # 只更新有参数的层（如Dense层）
            if hasattr(layer, 'update_params') and hasattr(layer, 'optimizer'):
                layer.update_params(layer.optimizer)
        
    def train(self, X_train, y_train, X_val=None, y_val=None, epochs=100, batch_size=32):
        """
        训练模型
        
        Args:
            X_train: 训练集特征
            y_train: 训练集标签
            X_val: 验证集特征（可选）
            y_val: 验证集标签（可选）
            epochs: 训练轮数
            batch_size: 批次大小
            
        Returns:
            训练历史记录，包含每轮的训练损失和验证损失（如果提供了验证集）
        """
        history = {
            'train_loss': [],
            'val_loss': [] if X_val is not None else None
        }
        
        # 获取训练集大小
        n_samples = X_train.shape[0]
        
        for epoch in range(epochs):
            # 打乱训练数据
            indices = np.random.permutation(n_samples)
            X_train_shuffled = X_train[indices]
            y_train_shuffled = y_train[indices]
            
            epoch_train_loss = 0.0
            n_batches = 0
            
            # 按批次训练
            for i in range(0, n_samples, batch_size):
                # 获取当前批次
                X_batch = X_train_shuffled[i:i+batch_size]
                y_batch = y_train_shuffled[i:i+batch_size]
                
                # 前向传播
                y_pred = self.forward(X_batch)
                
                # 计算损失
                loss = self.loss.forward(y_batch, y_pred)
                epoch_train_loss += loss
                n_batches += 1
                
                # 反向传播
                self.backward(y_batch, y_pred)
                
                # 更新参数
                self.update()
            
            # 计算平均训练损失
            avg_train_loss = epoch_train_loss / n_batches
            history['train_loss'].append(avg_train_loss)
            
            # 计算验证损失（如果提供了验证集）
            if X_val is not None and y_val is not None:
                y_val_pred = self.forward(X_val)
                val_loss = self.loss.forward(y_val, y_val_pred)
                history['val_loss'].append(val_loss)
            
            # 打印训练进度
            if X_val is not None and y_val is not None:
                print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.4f} - Val Loss: {val_loss:.4f}")
            else:
                print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.4f}")
        
        return history
        
    def evaluate(self, X_test, y_test):
        """
        评估模型性能
        
        Args:
            X_test: 测试集特征
            y_test: 测试集标签
            
        Returns:
            包含MSE、MAE和R²指标的字典
        """
        # 预测
        y_pred = self.forward(X_test)
        
        # 计算评估指标
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        return {
            'mse': mse,
            'mae': mae,
            'r2': r2
        }
        
    def predict(self, X):
        """
        预测新数据
        
        Args:
            X: 输入数据
            
        Returns:
            模型预测结果
        """
        return self.forward(X)
