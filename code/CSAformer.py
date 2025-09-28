import sys
import copy
import math
import time
import torch
import random
import argparse
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from dataset import MyDataset
from torch.utils.data import DataLoader

class CSAformer(nn.Module):
    def __init__(self, before_length, seq_length, seq_num, head, d_model, d_ff, dropout, N):
        super(CSAformer, self).__init__()
        # 保存参数
        self.seq_length = seq_length
        self.d_model = d_model
        self.before_length = before_length // seq_num
        self.dropout = dropout
        
        self.embedding = nn.Sequential(
            nn.LayerNorm(self.before_length),
            nn.Linear(self.before_length, self.d_model * self.seq_length // seq_num),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        self.pos_encoding = self._create_positional_encoding(d_model, seq_length, dropout)
        
        self.cnn_block = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=1, stride=1),
            nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=1),
            nn.Conv2d(1, 1, kernel_size=1, stride=1),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        assert d_model % head == 0, "d_model must be divisible by head"
        self.head = head
        self.d_k = d_model // head
        self.attn_linears = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(4)])
        self.attn_drop = nn.Dropout(p=dropout)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        
        self.encoder_layers = nn.ModuleList([
            self._create_encoder_layer(d_model, dropout) for _ in range(N)
        ])
        self.encoder_norm = nn.LayerNorm(d_model)
        
        self.regression = nn.Sequential(
            nn.LayerNorm(d_model * seq_length),
            nn.Linear(d_model * seq_length, seq_length),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(seq_length, 1)
        )
        
        self.layer_norm = nn.LayerNorm(d_model)
        
    def _create_positional_encoding(self, d_model, max_len, dropout):
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).float()
        self.register_buffer('pe', pe)
        return nn.Dropout(p=dropout)
        
    def _create_encoder_layer(self, d_model, dropout):
        return nn.ModuleDict({
            'norm1': nn.LayerNorm(d_model),
            'norm2': nn.LayerNorm(d_model),
            'dropout': nn.Dropout(dropout)
        })
        
    def _attention(self, query, key, value):
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        p_attn = F.softmax(scores, dim=-1)
        p_attn = self.attn_drop(p_attn)
        return torch.matmul(p_attn, value)
        
    def forward(self, x):
        x = x.reshape(x.size(0), -1, self.before_length)
        x = self.embedding(x)
        x = x.reshape(x.size(0), self.seq_length, self.d_model)
        
        x = x + self.pe[:, :x.size(1)]
        x = self.pos_encoding(x)
        
        cnn_out = self.cnn_block(x.unsqueeze(1)).squeeze(1)
        
        attn_out = x
        for layer in self.encoder_layers:
            residual = attn_out
            normed = layer['norm1'](attn_out)
            q, k, v = [lin(normed).view(normed.size(0), -1, self.head, self.d_k).transpose(1, 2)
                      for lin in self.attn_linears[:3]]
            attn = self._attention(q, k, v)
            attn = attn.transpose(1, 2).contiguous().view(normed.size(0), -1, self.head * self.d_k)
            attn = self.attn_linears[-1](attn)
            attn_out = residual + layer['dropout'](attn)
            
            residual = attn_out
            attn_out = residual + layer['dropout'](self.feed_forward(layer['norm2'](attn_out)))
        
        attn_out = self.encoder_norm(attn_out)
        
        x = 0.5 * attn_out + 0.5 * cnn_out
        
        return self.regression(x.reshape(x.size(0), -1))


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(42)
if __name__ == '__main__':
    start_time = time.time()
    parser = argparse.ArgumentParser(description='CSAformer Training')

    parser.add_argument('--snp1', required=True, help='Training SNP file path')
    parser.add_argument('--pheno1', required=True, help='Training phenotype file path')
    parser.add_argument('--snp2', required=True, help='Validation SNP file path')
    parser.add_argument('--pheno2', required=True, help='Validation phenotype file path')
    parser.add_argument('--output', required=True, help='Output model file path')

    parser.add_argument('--batch_size', type=int, default=48, help='Batch size for training')
    parser.add_argument('--seq_length', type=int, required=True, help='Sequence length')
    parser.add_argument('--seq_num', type=int, required=True, help='Number of sequences')
    parser.add_argument('--heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--dim', type=int, default=72, help='Dimension of the model')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--lr', type=float, default=0.00005, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=25, help='Number of training epochs')
    parser.add_argument('--patience', type=int, default=5, help='Patience for early stopping')
    
    args = parser.parse_args()
    
    train_dataset = MyDataset(args.snp1, args.pheno1)
    val_dataset = MyDataset(args.snp2, args.pheno2)
    
    train_loader = DataLoader(train_dataset, args.batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, args.batch_size, shuffle=False)
    
    before_length = train_dataset.inputs.shape[1]
    
    model = CSAformer(
        before_length=before_length,
        seq_length=args.seq_length,
        seq_num=args.seq_num,
        head=args.heads,
        d_model=args.dim,
        d_ff=args.dim*2,
        dropout=args.dropout,
        N=1
    )
    
    model = model.to('cuda')

    optimizer = torch.optim.Adam(model.parameters(),lr=args.lr,weight_decay=0.001)
    criterion = F.mse_loss  

    patience = args.patience
    min_loss_reduction = 1e-6  
    loss_reduction_count = 0   
    prev_val_loss = float('inf')  

    print("Starting training...")
    for epoch in range(args.epochs): 
             
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            inputs = inputs.to('cuda')
            targets = targets.to('cuda')
            optimizer.zero_grad()   
            outputs = model(inputs.float())   
            loss = criterion(outputs.float(), targets.float())  
            loss.backward()    
            optimizer.step()   
            train_loss += loss.item() * inputs.size(0)   
            del inputs, targets, loss ,outputs 
            torch.cuda.empty_cache()
        train_loss /= len(train_loader.dataset)    


        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to('cuda')
                targets = targets.to('cuda')
                outputs = model(inputs.float())
                loss = criterion(outputs.float(), targets.float())
                val_loss += loss.item() * inputs.size(0)
                del inputs, targets, loss ,outputs 
                torch.cuda.empty_cache()
            val_loss /= len(val_loader.dataset)

        print(f'Epoch: {epoch + 1:02d} | Training Loss: {train_loss:.6f} | Validation Loss: {val_loss:.6f}')

        current_loss = val_loss
        loss_reduction = prev_val_loss - current_loss

        prev_val_loss = current_loss

        if loss_reduction < min_loss_reduction:
            loss_reduction_count += 1
        else:
            loss_reduction_count = 0  

        if loss_reduction_count >= patience:
            print(f'Loss reduction below threshold for {patience} consecutive evaluations. Training stopped.')
            break

    torch.save(model.state_dict(), args.output)  # Fixed typo: output_file → args.output
    print(f'Trained model saved to: {args.output}')

    end_time = time.time()
    total_duration = end_time - start_time
    print(f'Total training time: {total_duration:.2f} seconds ({total_duration / 60:.2f} minutes)')