import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import requests
from io import StringIO

class BostonHousingLoader:
    """Boston Housing数据集加载器"""
    def __init__(self, test_size=0.2, random_state=42):
        """
        初始化数据集加载器
        
        Args:
            test_size: 测试集比例
            random_state: 随机种子，用于数据分割
        """
        self.test_size = test_size
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def load_data(self):
        """
        从官方URL加载BostonHousing数据集并进行预处理
        
        Returns:
            X_train, X_test, y_train, y_test: 训练集和测试集数据
        """
        # Boston Housing数据集的URL（来自UCI机器学习仓库）
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/housing/housing.data"
        
        # 列名
        column_names = [
            "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", "DIS",
            "RAD", "TAX", "PTRATIO", "B", "LSTAT", "MEDV"
        ]
        
        # 下载数据集
        response = requests.get(url)
        response.raise_for_status()  # 检查请求是否成功
        
        # 读取数据
        data = pd.read_csv(StringIO(response.text), sep="\s+", names=column_names)
        
        # 分离特征和标签
        X = data.drop("MEDV", axis=1).values
        y = data["MEDV"].values.reshape(-1, 1)  # 转换为2D数组
        
        # 分割训练集和测试集
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state
        )
        
        # 特征标准化（仅使用训练集的统计信息）
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        
        return self.X_train, self.X_test, self.y_train, self.y_test
        
    def preprocess_new_data(self, new_data):
        """
        使用训练集的标准化参数预处理新数据
        
        Args:
            new_data: 新数据，形状为 (n_samples, n_features)
            
        Returns:
            标准化后的新数据
        """
        if self.scaler is None:
            raise ValueError("Scaler has not been fitted. Call load_data() first.")
        
        return self.scaler.transform(new_data)
