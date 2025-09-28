import copy
import sys
import time
import torch
import random
import argparse
import numpy as np 
from torch import nn
from einops import rearrange
from dataset import MyDataset
import torch.nn.functional as F
import matplotlib.pyplot as plt
from torch.autograd import Variable
from torch.utils.data import DataLoader
from einops.layers.torch import Rearrange
from rotary_embedding_torch import RotaryEmbedding
from native_sparse_attention import SparseAttention
from torch.nn import Module, ModuleList, Linear, RMSNorm

# functions

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

# attention

class Attention(Module):
    def __init__(
        self,
        dim,
        dim_head ,
        heads 
    ):
        super().__init__()
        self.norm = RMSNorm(dim)

        self.heads = heads
        dim_inner = heads * dim_head

        self.rotary_embed = RotaryEmbedding(dim_head)

        self.to_q = nn.Linear(dim, dim_inner, bias = False)
        self.to_k = nn.Linear(dim, dim_inner, bias = False)
        self.to_v = nn.Linear(dim, dim_inner, bias = False)

        self.split_heads = Rearrange('b n (h d) -> b h n d', h = heads)
        self.merge_heads = Rearrange('b h n d -> b n (h d)')

        self.to_out = nn.Linear(dim_inner, dim, bias = False)

    def forward(
        self,
        x
    ):

        x = self.norm(x)

        q = self.to_q(x)
        k = self.to_k(x)
        v = self.to_v(x)

        q, k, v = map(self.split_heads, (q, k, v))

        # relative positions

        q, k = self.rotary_embed.rotate_queries_with_cached_keys(q, k)

        # attention branch

        out = F.scaled_dot_product_attention(
            q, k, v,
            is_causal = True
        )

        out = self.merge_heads(out)

        return self.to_out(out)

# feedforward

def FeedForward(dim, expansion_factor ,dropout):
    dim_hidden = int(dim * expansion_factor)

    return nn.Sequential(
        RMSNorm(dim),
        Linear(dim, dim_hidden),
        nn.GELU(),
        nn.Dropout(dropout),
        Linear(dim_hidden, dim)
    )



def pad_dim(tokens, target_size, dim, value=0.):
    shape = list(tokens.shape)
    if shape[dim] < target_size:
        padding = [0] * (2 * len(shape))
        padding[2 * dim -2] = target_size - shape[dim]
        tokens = F.pad(tokens, padding, mode='constant', value=value)
    return tokens

# classes

class Transformer(Module):
    def __init__(
        self,
        num_tokens,
        add_num, 
        dim,
        depth,
        dim_head,
        heads,
        dropout,
        num_length,  
        ff_expansion_factor,
        use_sparse_attn=True,
        sparse_attn_kwargs=dict(
            compress_block_size=4,
            selection_block_size=4,
            num_selected_blocks=20
        )
    ):
        super().__init__()
        
        self.dim = dim
        self.dim_head = dim_head
        self.dropout = nn.Dropout(dropout)
        self.num_tokens = num_tokens + add_num

        self.Norm = RMSNorm(self.num_tokens)
        self.seq_length = self.num_tokens//(dim)
        self.num_length = num_length
        layers = []
        for _ in range(depth):

            if use_sparse_attn:
                attn = SparseAttention(
                    dim = dim,
                    dim_head = dim_head,
                    heads = heads,
                    **sparse_attn_kwargs
                )
            else:
                attn = Attention(dim = dim, dim_head = dim_head, heads = heads)

            ff = FeedForward(dim = dim, expansion_factor = ff_expansion_factor,dropout=dropout,)

            layers.append(ModuleList([attn, ff]))

        self.layers = ModuleList(layers)
        self.norm = RMSNorm(dim)
        self.out = nn.Sequential(
            RMSNorm(self.seq_length*dim),
            Linear(self.seq_length*dim, self.num_length, bias = False),
            nn.GELU(),
            nn.Dropout(dropout),
            Linear(self.num_length, 1, bias = False)
            )
    def forward(
        self,
        tokens,
    ):
        tokens = pad_dim(tokens,self.num_tokens,-1)
        tokens = self.Norm(tokens)
        tokens = rearrange(tokens,'b (n d) -> b n d', d=self.dim)
        for attn, ff in self.layers:
            tokens = self.dropout(attn(tokens)) + tokens
            tokens = self.dropout(ff(self.norm(tokens))) + tokens

        tokens = rearrange(tokens,'b n d -> b (n d)')
        out = self.out(tokens)
        return out


# 设置固定的随机种子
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
    parser = argparse.ArgumentParser(description='NSAformer Training')
    
    # Data & Training Hyperparameters
    parser.add_argument('--snp1', required=True, help='Training SNP file path')
    parser.add_argument('--pheno1', required=True, help='Training phenotype file path')
    parser.add_argument('--snp2', required=True, help='Validation SNP file path')
    parser.add_argument('--pheno2', required=True, help='Validation phenotype file path')
    parser.add_argument('--output', required=True, help='Output model file path')

    # Model Architecture Parameters
    parser.add_argument('--batch_size', type=int, default=48, help='Batch size for training')
    parser.add_argument('--add_num', type=int, default=0, help='Additional number parameter')
    parser.add_argument('--dim', type=int, default=72, help='Dimension of the model')
    parser.add_argument('--dim_head', type=int, default=18, help='Dimension of each attention head')
    parser.add_argument('--heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--num_length', type=int, default=591, help='Number length parameter')
    parser.add_argument('--lr', type=float, default=0.00005, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=25, help='Number of training epochs')
    parser.add_argument('--patience', type=int, default=5, help='Patience for early stopping')

    args = parser.parse_args()

    # Record start time

    # Load datasets and create data loaders
    print("Loading training and validation datasets...")
    train_dataset = MyDataset(args.snp1,args.pheno1)
    val_dataset = MyDataset(args.snp2,args.pheno2)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle= False) 
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle= False)
    seq_length = train_dataset.inputs.shape[1] 
    

    # Initialize Transformer model
    print("Initializing Transformer model...")
    model = Transformer(
        num_tokens=seq_length,
        add_num = args.add_num,
        dim = args.dim,
        depth = 1,
        dim_head = args.dim_head,
        heads = args.heads,
        dropout = args.dropout,
        num_length = args.num_length,  # Fixed typo: arg.num_length → args.num_length
        ff_expansion_factor = 2
    )

    # Move model to GPU if available
    model = model.to('cuda')

    # Define optimizer and loss function
    optimizer = torch.optim.Adam(model.parameters(),lr=args.lr,weight_decay=0.001)
    criterion = F.mse_loss  

    # Early stopping configuration
    patience = args.patience
    min_loss_reduction = 1e-6  # Minimum loss reduction to count as improvement
    loss_reduction_count = 0   # Counter for consecutive non-improving epochs
    prev_val_loss = float('inf')  # Track validation loss from previous epoch

    # Start training loop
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

        # Print epoch results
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

    torch.save(model.state_dict(), args.output)  
    print(f'Trained model saved to: {args.output}')

    end_time = time.time()
    total_duration = end_time - start_time
    print(f'Total training time: {total_duration:.2f} seconds ({total_duration / 60:.2f} minutes)')