import sys
import time
import torch
import argparse
import numpy as np
import torch.nn as nn
from dataset import MyDataset
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader
from CSAformer import CSAformer


def load_model(model, path_to_weights):
    model.load_state_dict(torch.load(path_to_weights, map_location=torch.device('cuda'), weights_only=True)) 
    return model

def main():
    start_time = time.time()
    parser = argparse.ArgumentParser(description="CSAformer Inference Script")
    
    parser.add_argument('--snp', required=True, help='SNP file path for inference')
    parser.add_argument('--pheno', required=True, help='Phenotype file path for inference')
    parser.add_argument('--path_to_weights', required=True, help='Path to trained model weights')
    parser.add_argument('--result', required=True, help='Output result file path')

    parser.add_argument('--batch_size', type=int, default=48, help='Batch size for training')
    parser.add_argument('--seq_length', type=int, required=True, help='Sequence length')
    parser.add_argument('--seq_num', type=int, required=True, help='Number of sequences')
    parser.add_argument('--heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--dim', type=int, default=72, help='Dimension of the model')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    
    args = parser.parse_args()
    seq_length = args.seq_length
    dropout = args.dropout
    val_inputs = args.snp
    val_targets = args.pheno
    path_to_weights = args.path_to_weights
    result = args.result
    val_dataset = MyDataset(val_inputs,val_targets)
    val_loader = DataLoader(val_dataset, args.batch_size, shuffle=False)
    before_length = val_dataset.inputs.shape[1] 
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
    model = load_model(model, args.path_to_weights)
    model = model.to('cuda')
    model.eval()  # Set to evaluation mode

    # 4. Model inference
    predictions = []
    with torch.no_grad():  
        for batch in val_loader:  
            inputs, targets = batch
            inputs = inputs.to('cuda')
            targets = targets.to('cuda')
            outputs = model(inputs.float())  
            outputs_cpu = outputs.view(-1).cpu()
            predictions.extend(outputs_cpu.numpy())           
    all_predictions = np.array(predictions)
    test_targets = np.concatenate([targets.view(-1).numpy() for inputs, targets in val_loader], axis=0)
    corr_coeff, p_value = pearsonr(test_targets, all_predictions)  
    with open(args.result, 'w') as f:
        f.write(f'{corr_coeff}\n')

    # Print results
    print("=" * 60)
    print("Inference completed successfully!")
    print(f"Pearson Correlation Coefficient: {corr_coeff:.6f}")
    print(f"Results saved to: {args.result}")
    print("=" * 60)
# Calculate and print total training time
    end_time = time.time()
    total_duration = end_time - start_time
    print(f'Total training time: {total_duration:.2f} seconds ({total_duration / 60:.2f} minutes)')

if __name__ == '__main__':
    main()
