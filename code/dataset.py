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
    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        
        inputs = self.inputs.iloc[index].values.astype(np.float32)
        targets = self.targets.iloc[index].values.astype(np.float32)
        
        inputs = torch.tensor(inputs)
        targets = torch.tensor(targets)
        
        return inputs, targets

if __name__ == '__main__':
    inputs_file = sys.argv[1]
    targets_file = sys.argv[2]
    dataset = MyDataset(inputs_file, targets_file)
    inputs = dataset.inputs
    targets = dataset.targets
    print("inputs:",inputs)
    print("inputs:",targets)
