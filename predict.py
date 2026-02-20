"""
predict.py
==========
Inference demo script for the Virtual Quantum Noise Sensor.
Shows how to load the pretrained Mamba sequence model and perform 
rapid inference on an extracted batch of IQ traces.
"""

import torch
import numpy as np
import argparse
import sys
import os

# Import the architecture from the training script
try:
    from train import ThreeBranchMamba, N_CPMG_TOTAL
except ImportError:
    print("Error: train.py not found. Please ensure it is in the same directory.")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description="Quantum Noise Virtual Sensor Inference Demo")
    parser.add_argument('--checkpoint', type=str, default='model.pt', 
                        help='Path to the trained PyTorch model checkpoint.')
    parser.add_argument('--input', type=str, default=None, 
                        help='Path to .npz file containing sample traces ([I, Q, Coherence, Population]).')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Initializing ML Sensor Inference Pipeline on: {device}")

    # 1. Initialize the architecture
    # Note: These parameters must match the training config.
    model = ThreeBranchMamba(input_dim=4, n_features=130, n_cpmg=N_CPMG_TOTAL,
                             d_model=64, n_layers=4, dropout=0.0, kernel_size=1000).to(device)
    model.eval()

    # Load checkpoint if it exists
    if os.path.exists(args.checkpoint):
        print(f"[*] Loading network weights from {args.checkpoint}...")
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        print(f"[!] Warning: Checkpoint '{args.checkpoint}' not found.")
        print("[!] Proceeding with uninitialized weights for architectural demonstration.")

    # 2. Prepare Data
    if args.input and os.path.exists(args.input):
        print(f"[*] Loading single-shot traces from {args.input}...")
        data = np.load(args.input)
        traces = torch.tensor(data['traces'], dtype=torch.float32).to(device)
        spectral = torch.tensor(data['spectral'], dtype=torch.float32).to(device)
        cpmg = torch.tensor(data['cpmg'], dtype=torch.float32).to(device)
    else:
        print(f"[*] No valid input provided. Generating synthetic dummy traces (Batch Size: 20)...")
        # Generate dummy 20-shot batch.
        # - traces: [Batch, Time=1000, Channels=4] (I, Q, Coh, Pop)
        # - spectral: [Batch, Features=130]
        # - cpmg: [Batch, CPMG_Features=45]
        batch_size = 20
        traces = torch.randn(batch_size, 1000, 4, device=device)
        spectral = torch.randn(batch_size, 130, device=device)
        cpmg = torch.randn(batch_size, N_CPMG_TOTAL, device=device)

    # 3. Perform Inference
    print("\n[*] Running forward pass...")
    import time
    t0 = time.perf_counter()
    with torch.no_grad():
        with torch.amp.autocast('cuda' if device.type == 'cuda' else 'cpu'):
            # Model returns predictions of shape [Batch, Num_Parameters, 2] 
            # where [:, :, 0] is the mean estimation and [:, :, 1] is the log-variance.
            predictions = model(traces, spectral, cpmg)
    
    inference_time_ms = (time.perf_counter() - t0) * 1000
    
    # 4. Process and Display Results
    # Output parameters in the fixed order: [sigma, tau_c, T1, T2]
    # Predictions are in log10 space.
    preds_mean_log10 = predictions[:, :, 0].cpu().numpy()
    
    # Average the batch for a stabilized measurement
    ensemble_estimation_log10 = np.mean(preds_mean_log10, axis=0)
    ensemble_estimation_linear = 10 ** ensemble_estimation_log10
    
    sigma_est, tau_est, t1_est, t2_est = ensemble_estimation_linear

    print(f"\n{'='*50}")
    print(f"INFERENCE RESULTS (Averaged over {traces.shape[0]} traces)")
    print(f"Latencies:     {inference_time_ms:.2f} ms total")
    print(f"Throughput:    {traces.shape[0] / (inference_time_ms / 1000):.1f} traces/sec")
    print(f"{'='*50}")
    print(f" [1] Flux Noise Amplitude (σ)  : {sigma_est / 1e6:.3f} MHz")
    print(f" [2] Correlation Time     (τc) : {tau_est * 1e9:.1f} ns")
    print(f" [3] Estimated Relaxation (T1) : {t1_est * 1e6:.1f} \u03bcs")
    print(f" [4] Estimated Dephasing  (T2) : {t2_est * 1e6:.1f} \u03bcs")
    print(f"{'='*50}")

if __name__ == '__main__':
    main()
