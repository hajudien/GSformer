import sys
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import torch.nn as nn

class MyDataset(Dataset):
    def __init__(self, inputs_file, targets_file):
        self.inputs = pd.read_csv(inputs_file,header=None, sep='\t')
        self.inputs = self.inputs.iloc[:, 1:].astype(np.float32)
        self.targets = pd.read_csv(targets_file, usecols=[1], header=None, sep='\t').astype(np.float32)
        #self.inputs.fillna(value=0, inplace=True) #填充缺失值
    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        # 直接从 DataFrame 中转换为浮点数类型的 NumPy 数组
        
        inputs = self.inputs.iloc[index].values.astype(np.float32)
        targets = self.targets.iloc[index].values.astype(np.float32)
        
        # 转换为 torch 张量，不需要再次转换数据类型
        inputs = torch.tensor(inputs)
        targets = torch.tensor(targets)
        
        return inputs, targets

if __name__ == '__main__':
    # 加载数据集
    inputs_file = sys.argv[1]
    targets_file = sys.argv[2]
    #max_value = 50  # 假设的最大值，需要根据实际数据调整
    #num_buckets = 100  # 桶的数量
    #vocab_size = 1000000
    dataset = MyDataset(inputs_file, targets_file)
    inputs = dataset.inputs
    targets = dataset.targets
    print("inputs:",inputs)
    print("inputs:",targets)
    # 创建 DataLoader
    #dataloader = DataLoader(dataset, batch_size=32, shuffle=False)
    #for inputs, targets in dataloader:
        # 打印 targets 的数据类型
        #print(targets.dtype)
        
        # 打印 targets 的具体值
        #print(inputs)