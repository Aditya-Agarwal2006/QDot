"""
train_mamba_v7_colab.py
========================
v7 training script adapted for Google Colab A100.

Usage in Colab:
  1. Upload multipar_v7_dataset.npz to Google Drive
  2. Mount Drive: from google.colab import drive; drive.mount('/content/drive')
  3. !pip install torch scikit-learn
  4. !python train_mamba_v7_colab.py --data /content/drive/MyDrive/multipar_v7_dataset.npz

A100 optimizations:
  - Larger batch size (256 vs 128)
  - Mixed precision (AMP) for ~2× speedup
  - More workers
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
# AMP via new API
GradScaler = torch.amp.GradScaler
import numpy as np
import json
import argparse
import math
import time

PI = math.pi
COUPLING_LINDBLAD = 5e-3
COUPLING_CPMG = 0.05
ECHO_TAU = torch.tensor([100e-9, 200e-9, 400e-9, 800e-9, 1.6e-6, 3.2e-6, 6.4e-6, 12.8e-6])
CPMG_T_VALUES = [3e-6, 10e-6, 30e-6]
CPMG_N_VALUES = [1, 2, 4, 8, 16, 32, 64, 128]
N_CPMG_RAW = len(CPMG_T_VALUES) * len(CPMG_N_VALUES)  # 24
N_CPMG_RATIO = len(CPMG_T_VALUES) * (len(CPMG_N_VALUES) - 1)  # 21
N_CPMG_TOTAL = N_CPMG_RAW + N_CPMG_RATIO  # 45


class MultiParDataset(Dataset):
    def __init__(self, traces, features, echo_raw, cpmg_norm, cpmg_raw, labels):
        self.traces, self.features = traces, features
        self.echo_raw, self.cpmg_norm = echo_raw, cpmg_norm
        self.cpmg_raw, self.labels = cpmg_raw, labels

    def __len__(self): return len(self.traces)

    def __getitem__(self, idx):
        return (self.traces[idx], self.features[idx], self.echo_raw[idx],
                self.cpmg_norm[idx], self.cpmg_raw[idx], self.labels[idx])


def load_data(data_path):
    print(f"\nLoading v7 data from {data_path}...")
    t0 = time.time()
    data = np.load(data_path)
    I, Q = data['traces_I'], data['traces_Q']
    coh, pop = data['coherence_amp'], data['populations']
    spec_feat = data['spectral_features']
    echo_feat = data['echo_features']
    cpmg_raw_data = data['cpmg_raw']
    cpmg_ratios_data = data['cpmg_ratios']
    sigma, tau_c = data['noise_amplitudes'], data['tau_c_values']
    T1, T2 = data['T1_values'], data['T2_values']

    n = len(sigma)
    print(f"  {n:,} samples loaded in {time.time()-t0:.1f}s")
    print(f"  σ: {sigma.min()/1e6:.2f}-{sigma.max()/1e6:.2f} MHz")
    print(f"  τ_c: {tau_c.min()*1e9:.1f}-{tau_c.max()*1e9:.1f} ns")
    print(f"  CPMG: {cpmg_raw_data.shape[1]} raw + {cpmg_ratios_data.shape[1]} ratios = "
          f"{cpmg_raw_data.shape[1]+cpmg_ratios_data.shape[1]} total")

    # Normalize traces
    norm_stats = {}
    channels = {'I': I, 'Q': Q, 'coh': coh, 'pop': pop}
    normed = {}
    for name, ch in channels.items():
        m, s = float(ch.mean()), float(ch.std())
        norm_stats[f'{name}_mean'], norm_stats[f'{name}_std'] = m, s
        normed[name] = ((ch - m) / (s + 1e-8)).astype(np.float32)
    traces = np.stack([normed['I'], normed['Q'], normed['coh'], normed['pop']], axis=-1)

    # Normalize spectral + echo features (130 total)
    fm, fs_ = spec_feat.mean(0), spec_feat.std(0) + 1e-8
    spec_norm = ((spec_feat - fm) / fs_).astype(np.float32)
    em, es = echo_feat.mean(0), echo_feat.std(0) + 1e-8
    echo_norm = ((echo_feat - em) / es).astype(np.float32)
    all_features = np.concatenate([spec_norm, echo_norm], axis=-1)

    # Normalize CPMG features (raw + ratios = 45)
    cpmg_all = np.concatenate([cpmg_raw_data, cpmg_ratios_data], axis=-1)
    cm, cs = cpmg_all.mean(0), cpmg_all.std(0) + 1e-8
    cpmg_norm = ((cpmg_all - cm) / cs).astype(np.float32)

    echo_raw = echo_feat.astype(np.float32)

    labels = np.stack([np.log10(sigma), np.log10(tau_c), np.log10(T1), np.log10(T2)],
                      axis=-1).astype(np.float32)

    names = ['σ', 'τ_c', 'T₁', 'T₂']
    print(f"  Labels (log10):")
    for i, name in enumerate(names):
        print(f"    {name}: [{labels[:,i].min():.3f}, {labels[:,i].max():.3f}]")

    return traces, all_features, echo_raw, cpmg_norm, cpmg_raw_data, labels, norm_stats


# ============================================================================
# MODEL
# ============================================================================

class FastS4Layer(nn.Module):
    def __init__(self, d_model, dropout=0.1, kernel_size=1000):
        super().__init__()
        self.kernel = nn.Parameter(torch.randn(d_model, kernel_size) * 0.02)
        self.in_proj = nn.Linear(d_model, d_model * 2)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.D = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        batch, seq_len, d = x.shape
        residual = x
        x_proj = self.in_proj(x)
        x_ssm, gate = x_proj.chunk(2, dim=-1)
        x_conv = x_ssm.transpose(1, 2)
        kernel = self.kernel[:, :seq_len]
        n_fft = seq_len * 2
        # FFT requires float32 (cuFFT doesn't support fp16 for non-power-of-2)
        x_conv_f32 = x_conv.float()
        kernel_f32 = kernel.float()
        x_fft = torch.fft.rfft(x_conv_f32, n=n_fft)
        k_fft = torch.fft.rfft(kernel_f32, n=n_fft)
        y = torch.fft.irfft(x_fft * k_fft.unsqueeze(0), n=n_fft)[:, :, :seq_len]
        y = y.to(x_ssm.dtype).transpose(1, 2) + self.D * x_ssm
        y = y * torch.sigmoid(gate)
        return self.norm(self.dropout(self.out_proj(y)) + residual)


class MambaBlock(nn.Module):
    def __init__(self, d_model, dropout=0.1, kernel_size=1000):
        super().__init__()
        self.ssm = FastS4Layer(d_model, dropout, kernel_size)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_model*2), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(d_model*2, d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.ssm(x)
        return x + self.mlp(self.norm(x))


class ThreeBranchMamba(nn.Module):
    def __init__(self, input_dim=4, n_features=130, n_cpmg=N_CPMG_TOTAL,
                 d_model=64, n_layers=4, dropout=0.15, kernel_size=1000, n_outputs=4):
        super().__init__()
        self.trace_embed = nn.Sequential(nn.Linear(input_dim, d_model),
                                          nn.LayerNorm(d_model), nn.Dropout(dropout*0.5))
        self.mamba_layers = nn.ModuleList([MambaBlock(d_model, dropout, kernel_size)
                                           for _ in range(n_layers)])
        self.trace_norm = nn.LayerNorm(d_model)
        self.pool_attn = nn.Linear(d_model, 1)

        self.feature_mlp = nn.Sequential(
            nn.Linear(n_features, 128), nn.GELU(), nn.BatchNorm1d(128), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.GELU(), nn.Dropout(dropout*0.5),
            nn.Linear(64, 32), nn.GELU())

        self.cpmg_mlp = nn.Sequential(
            nn.Linear(n_cpmg, 64), nn.GELU(), nn.BatchNorm1d(64), nn.Dropout(dropout),
            nn.Linear(64, 64), nn.GELU(), nn.Dropout(dropout*0.5),
            nn.Linear(64, 32), nn.GELU())

        fused_dim = d_model + 32 + 32
        self.shared = nn.Sequential(nn.Linear(fused_dim, 128), nn.GELU(), nn.Dropout(dropout),
                                     nn.Linear(128, 64), nn.GELU())
        self.heads = nn.ModuleList([nn.Linear(64, 2) for _ in range(n_outputs)])
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight, gain=0.5)
            if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, traces, features, cpmg):
        x = self.trace_embed(traces)
        for layer in self.mamba_layers: x = layer(x)
        x = self.trace_norm(x)
        attn = torch.softmax(self.pool_attn(x), dim=1)
        trace_repr = (x * attn).sum(dim=1)
        feat_repr = self.feature_mlp(features)
        cpmg_repr = self.cpmg_mlp(cpmg)
        fused = torch.cat([trace_repr, feat_repr, cpmg_repr], dim=-1)
        shared = self.shared(fused)
        return torch.stack([h(shared) for h in self.heads], dim=1)


# ============================================================================
# LOSSES
# ============================================================================

def mse_loss(pred, true, weights):
    return (((true - pred[:,:,0])**2).mean(0) * weights).sum()

def heteroscedastic_loss(pred, true, weights, physics_weight=0.1):
    mu, log_var = pred[:,:,0], torch.clamp(pred[:,:,1], -6, 6)
    nll = 0.5 * (log_var + (true - mu)**2 * torch.exp(-log_var))
    weighted = (nll.mean(0) * weights).sum()
    log_T1, log_T2 = mu[:, 2], mu[:, 3]
    violation = F.relu(log_T2 - log_T1 - np.log10(2))
    return weighted + physics_weight * violation.pow(2).mean()

def pinn_echo_loss(pred, echo_actual, echo_tau, coupling=COUPLING_LINDBLAD):
    mu = pred[:,:,0]
    sigma = 10.0 ** mu[:, 0]
    tau_c = 10.0 ** mu[:, 1]
    T2 = 10.0 ** mu[:, 3]
    sigma_b, tau_c_b, T2_b = sigma.unsqueeze(1), tau_c.unsqueeze(1), T2.unsqueeze(1)
    tau = echo_tau.unsqueeze(0).to(pred.device)
    w_decay = 0.5 * torch.exp(-2.0 * tau / T2_b)
    C2_sigma2 = (coupling ** 2) * sigma_b ** 2
    r = tau / (tau_c_b + 1e-15)
    h = 2.0 * r - 3.0 + 4.0 * torch.exp(-r) - torch.exp(-2.0 * r)
    h = torch.clamp(h, min=0.0)
    chi = C2_sigma2 * tau_c_b ** 2 * h
    chi = torch.clamp(chi, max=50.0)
    return F.mse_loss(w_decay * torch.exp(-chi), echo_actual)

def pinn_cpmg_loss(pred, cpmg_raw_actual, coupling=COUPLING_CPMG):
    mu = pred[:,:,0]
    sigma = 10.0 ** mu[:, 0]
    tau_c = 10.0 ** mu[:, 1]
    T2 = 10.0 ** mu[:, 3]
    device = pred.device
    batch = sigma.shape[0]

    sigma_eff_omega = 2 * PI * coupling * sigma
    sigma_eff_omega_sq = sigma_eff_omega ** 2

    omega_max = 2 * PI * 100e6
    n_freq = 500
    omega = torch.linspace(1e3, omega_max, n_freq, device=device)
    dw = omega[1] - omega[0]

    S = 2.0 * sigma_eff_omega_sq.unsqueeze(1) * tau_c.unsqueeze(1) / \
        (1.0 + omega.unsqueeze(0)**2 * tau_c.unsqueeze(1)**2)

    w_predicted = torch.zeros(batch, N_CPMG_RAW, device=device)
    fi = 0
    for ti, T in enumerate(CPMG_T_VALUES):
        gamma_2 = 1.0 / T2
        w_relax = 0.5 * torch.exp(-gamma_2 * T)
        for ni, N in enumerate(CPMG_N_VALUES):
            delta = T / (2 * N)
            wd2 = omega * delta / 2.0
            cos_wd2 = torch.cos(wd2)
            safe_cos = torch.where(cos_wd2.abs() < 1e-8,
                                    torch.tensor(1e-8, device=device), cos_wd2)
            tan2 = (torch.sin(wd2) / safe_cos) ** 2
            sin2_N = torch.sin(N * omega * delta) ** 2
            F_N = (4.0 / omega**2) * tan2 * sin2_N
            chi = (S * F_N.unsqueeze(0)).sum(dim=1) * dw / PI
            chi = torch.clamp(chi, min=0, max=50)
            w_predicted[:, fi] = w_relax * torch.exp(-chi)
            fi += 1

    return F.mse_loss(w_predicted, cpmg_raw_actual)

def compute_r2(pred, true):
    ss_res = ((true - pred)**2).sum(0)
    ss_tot = ((true - true.mean(0))**2).sum(0)
    return 1 - ss_res / (ss_tot + 1e-8)

def get_loss(pred, true, echo_actual, cpmg_raw_actual, weights, epoch,
             warmup_epochs=20, pinn_weight=0.5, cpmg_pinn_weight=1.0):
    if epoch < warmup_epochs:
        base = mse_loss(pred, true, weights)
        ramp = epoch / warmup_epochs
        pinn = pinn_echo_loss(pred, echo_actual, ECHO_TAU)
        cpmg = pinn_cpmg_loss(pred, cpmg_raw_actual)
        return base + ramp * pinn_weight * pinn + ramp * cpmg_pinn_weight * cpmg
    else:
        base = heteroscedastic_loss(pred, true, weights)
        pinn = pinn_echo_loss(pred, echo_actual, ECHO_TAU)
        cpmg = pinn_cpmg_loss(pred, cpmg_raw_actual)
        return base + pinn_weight * pinn + cpmg_pinn_weight * cpmg


# ============================================================================
# TRAINING (with AMP for A100)
# ============================================================================

def train_one_epoch(model, loader, optimizer, scaler, device, weights, epoch, args):
    model.train()
    total_loss, all_pred, all_true = 0, [], []
    for tr, fe, ec, cp_norm, cp_raw, y in loader:
        tr, fe, ec, cp_norm, cp_raw, y = [x.to(device) for x in (tr, fe, ec, cp_norm, cp_raw, y)]
        optimizer.zero_grad()
        with torch.amp.autocast('cuda', dtype=torch.float16):
            pred = model(tr, fe, cp_norm)
        # Losses computed in float32 for numerical stability
        pred_f32 = pred.float()
        loss = get_loss(pred_f32, y, ec, cp_raw[:, :N_CPMG_RAW], weights, epoch,
                        args.warmup_epochs, args.pinn_weight, args.cpmg_pinn_weight)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * len(tr)
        all_pred.append(pred_f32[:,:,0].detach()); all_true.append(y.detach())
    return total_loss / len(loader.dataset), compute_r2(torch.cat(all_pred), torch.cat(all_true))

def evaluate(model, loader, device, weights, epoch, args):
    model.eval()
    total_loss, all_pred, all_true, all_lv = 0, [], [], []
    with torch.no_grad():
        for tr, fe, ec, cp_norm, cp_raw, y in loader:
            tr, fe, ec, cp_norm, cp_raw, y = [x.to(device) for x in (tr, fe, ec, cp_norm, cp_raw, y)]
            with torch.amp.autocast('cuda', dtype=torch.float16):
                pred = model(tr, fe, cp_norm)
            pred_f32 = pred.float()
            loss = get_loss(pred_f32, y, ec, cp_raw[:, :N_CPMG_RAW], weights, epoch,
                            args.warmup_epochs, args.pinn_weight, args.cpmg_pinn_weight)
            total_loss += loss.item() * len(tr)
            all_pred.append(pred_f32[:,:,0]); all_lv.append(pred_f32[:,:,1]); all_true.append(y)
    all_pred, all_true = torch.cat(all_pred), torch.cat(all_true)
    r2, unc = compute_r2(all_pred, all_true), torch.exp(0.5*torch.cat(all_lv)).mean(0)
    return total_loss / len(loader.dataset), r2, unc

def train_fold(traces, features, echo_raw, cpmg_norm, cpmg_raw_data,
               labels, train_idx, val_idx, fold, device, args):
    def mk(x, idx): return torch.from_numpy(x[idx])
    def mkr(idx): return torch.from_numpy(cpmg_raw_data[idx].astype(np.float32))
    train_ds = MultiParDataset(mk(traces, train_idx), mk(features, train_idx),
                                mk(echo_raw, train_idx), mk(cpmg_norm, train_idx),
                                mkr(train_idx), mk(labels, train_idx))
    val_ds = MultiParDataset(mk(traces, val_idx), mk(features, val_idx),
                              mk(echo_raw, val_idx), mk(cpmg_norm, val_idx),
                              mkr(val_idx), mk(labels, val_idx))
    kw = dict(batch_size=args.batch_size, num_workers=4, pin_memory=True,
              persistent_workers=True)
    train_loader = DataLoader(train_ds, shuffle=True, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, batch_size=args.batch_size*2,
                             num_workers=4, pin_memory=True, persistent_workers=True)

    weights = torch.tensor([1.5, 2.5, 0.3, 0.3], device=device)
    names = ['σ', 'τ_c', 'T₁', 'T₂']
    best_overall, best_r2 = None, -float('inf')

    for si in range(args.seeds_per_fold):
        seed = fold * 100 + si * 17 + 42
        torch.manual_seed(seed); np.random.seed(seed)
        model = ThreeBranchMamba(n_features=130, n_cpmg=N_CPMG_TOTAL, d_model=args.d_model,
                                  n_layers=args.n_layers, dropout=args.dropout,
                                  kernel_size=args.kernel_size).to(device)
        scaler = GradScaler('cuda')

        if fold == 0 and si == 0:
            print(f"\n  Params: {sum(p.numel() for p in model.parameters()):,}")
            print(f"  Three branches: Mamba(64d) + Spectral(130→32) + CPMG({N_CPMG_TOTAL}→32)")
            print(f"  Weights: σ={weights[0]:.1f} τ_c={weights[1]:.1f} T₁={weights[2]:.1f} T₂={weights[3]:.1f}")
            print(f"  CPMG coupling: {COUPLING_CPMG} (10× Lindblad)")
            print(f"  Mixed precision: ON (A100)")
            print(f"  Batch size: {args.batch_size}")

        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        best_mean, patience_cnt, best_state, best_per = -float('inf'), 0, None, None

        print(f"\n  Fold {fold+1}, Seed {si+1}/{args.seeds_per_fold}")
        t_fold = time.time()
        for ep in range(args.epochs):
            phase = "MSE" if ep < args.warmup_epochs else "NLL+PINN"
            t_ep = time.time()
            _, _ = train_one_epoch(model, train_loader, opt, scaler, device, weights, ep, args)
            vl, vr, vu = evaluate(model, val_loader, device, weights, ep, args)
            sched.step()
            vm = vr.mean().item()
            ep_time = time.time() - t_ep
            if (ep+1) % 5 == 0 or ep == 0 or ep == args.warmup_epochs:
                rs = " | ".join(f"{n}={vr[i].item():.3f}" for i, n in enumerate(names))
                print(f"    Ep {ep+1:3d} [{phase:8s}]: {rs} | mean={vm:.4f} ({ep_time:.1f}s)")
                if (ep+1) % 10 == 0:
                    us = " ".join(f"{n}={vu[i].item():.3f}" for i, n in enumerate(names))
                    print(f"            unc: {us}")
            if vm > best_mean:
                best_mean = vm
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_per = vr.cpu().clone()
                patience_cnt = 0
            else:
                patience_cnt += 1
                if patience_cnt >= args.patience:
                    print(f"    Early stop ep {ep+1}")
                    break
        elapsed = time.time() - t_fold
        rs = " ".join(f"{n}={best_per[i].item():.4f}" for i, n in enumerate(names))
        print(f"    → Best R²={best_mean:.4f}: {rs} ({elapsed/60:.1f} min)")
        if best_mean > best_r2:
            best_r2 = best_mean
            best_overall = {'state_dict': best_state, 'r2_mean': best_mean,
                            'r2_per_param': best_per, 'seed': seed}
    return best_overall


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='multipar_v7_dataset.npz')
    parser.add_argument('--output', default='multipar_v7_model.pt')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=256)   # A100: bigger batch
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--d-model', type=int, default=64)
    parser.add_argument('--n-layers', type=int, default=4)
    parser.add_argument('--dropout', type=float, default=0.15)
    parser.add_argument('--kernel-size', type=int, default=1000)
    parser.add_argument('--n-folds', type=int, default=5)
    parser.add_argument('--seeds-per-fold', type=int, default=3)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--warmup-epochs', type=int, default=20)
    parser.add_argument('--pinn-weight', type=float, default=0.5)
    parser.add_argument('--cpmg-pinn-weight', type=float, default=1.0)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"v7 Training (Colab A100)")
    print(f"{'='*60}")
    print(f"Device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        # Enable TF32 on A100 for better performance
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"TF32: enabled")

    traces, features, echo_raw, cpmg_norm, cpmg_raw_data, labels, norm_stats = load_data(args.data)

    from sklearn.model_selection import KFold
    kf = KFold(n_splits=args.n_folds, shuffle=True, random_state=42)
    fold_results, names = [], ['σ', 'τ_c', 'T₁', 'T₂']
    t_total = time.time()

    for fold, (ti, vi) in enumerate(kf.split(traces)):
        print(f"\n{'='*60}\nFOLD {fold+1}/{args.n_folds}\n{'='*60}")
        fold_results.append(train_fold(traces, features, echo_raw, cpmg_norm,
                                        cpmg_raw_data, labels, ti, vi, fold, device, args))

    total_time = time.time() - t_total
    print(f"\n{'='*70}")
    print(f"CROSS-VALIDATION SUMMARY (v7: Multi-Scale CPMG)")
    print(f"Total time: {total_time/3600:.1f} hours")
    print(f"{'='*70}")
    r2m = [r['r2_mean'] for r in fold_results]
    r2p = torch.stack([r['r2_per_param'] for r in fold_results])
    print(f"\nOverall: {np.mean(r2m):.4f} ± {np.std(r2m):.4f}")
    for i, n in enumerate(names):
        v = r2p[:, i].numpy()
        print(f"  {n}: {v.mean():.4f} ± {v.std():.4f}")
    prev = {'σ': [0.67, 0.60, 0.70, 0.76, 0.66, 0.90],
            'τ_c': [0.01, 0.03, 0.13, 0.17, 0.14, 0.65],
            'T₁': [0.06, 0.998, 0.99, 0.998, 0.995, 0.998],
            'T₂': [0.88, 0.94, 0.91, 0.98, 0.89, 0.989]}
    print(f"\nProgression (v1→v2→v3→v4→v5→v6→v7):")
    for i, n in enumerate(names):
        v7 = r2p[:, i].numpy().mean()
        p = " → ".join(f"{x:.3f}" for x in prev[n])
        print(f"  {n}: {p} → {v7:.3f}")

    best_fold = max(range(len(fold_results)), key=lambda i: fold_results[i]['r2_mean'])
    save = {'model_state_dict': fold_results[best_fold]['state_dict'],
            'cv_mean': np.mean(r2m), 'cv_std': np.std(r2m),
            'cv_per_param': {n: r2p[:,i].numpy().tolist() for i,n in enumerate(names)},
            'norm_stats': norm_stats,
            'config': {'version': 'v7_multiscale_cpmg_colab', 'd_model': args.d_model,
                        'n_layers': args.n_layers, 'param_names': names}}
    torch.save(save, args.output)
    print(f"\n✓ Saved to {args.output}")
    rj = {'version': 'v7', 'cv_mean': float(np.mean(r2m)),
          'per_param': {n: {'mean': float(r2p[:,i].mean()), 'std': float(r2p[:,i].std())}
                        for i,n in enumerate(names)}}
    jp = args.output.replace('.pt', '_results.json')
    with open(jp, 'w') as f: json.dump(rj, f, indent=2)
    print(f"✓ Results: {jp}")


if __name__ == '__main__':
    main()
