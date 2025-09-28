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
from NSAformer import Attention, Transformer


def load_model(model, path_to_weights):
    model.load_state_dict(torch.load(path_to_weights, map_location=torch.device('cuda'), weights_only=True)) 
    return model


def main():
    start_time = time.time()

    # 1. Parse command-line arguments (all parameters passed externally, no hardcoding)
    parser = argparse.ArgumentParser(description="NSAformer Inference Script")
    
    parser.add_argument('--snp', required=True, help='SNP file path for inference')
    parser.add_argument('--pheno', required=True, help='Phenotype file path for inference')
    parser.add_argument('--path_to_weights', required=True, help='Path to trained model weights')
    parser.add_argument('--result', required=True, help='Output result file path')

    # Model Architecture Parameters
    parser.add_argument('--batch_size', type=int, default=48, help='Batch size for training')
    parser.add_argument('--add_num', type=int, default=0, help='Additional number parameter')
    parser.add_argument('--dim', type=int, default=72, help='Dimension of the model')
    parser.add_argument('--dim_head', type=int, default=18, help='Dimension of each attention head')
    parser.add_argument('--heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--dropout', type=float, default=0.3, help='Dropout rate')
    parser.add_argument('--num_length', type=int, default=591, help='Number length parameter')

    
    args = parser.parse_args()

    val_dataset = MyDataset(args.snp, args.pheno)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    seq_length = val_dataset.inputs.shape[1] 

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

    # Load model weights and move to target device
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
