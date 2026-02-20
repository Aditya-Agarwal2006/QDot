"""
generate_multipar_v7_ilab.py
=============================
v7: Multi-scale CPMG with stronger coupling to push τ_c toward R²=0.9.

Changes from v6:
  1. CPMG coupling C_CPMG=0.05 (10× stronger than Lindblad C=0.005)
     → Every sample carries τ_c info, not just high-σ ones
  2. Multi-timescale CPMG: T=3,10,30 μs × N=1,2,4,8,16,32,64,128
     → Probes 16.7 kHz to 21.3 MHz (3 decades of frequency coverage)
  3. Ratio features: W_N/W_1 per timescale → isolates τ_c shape from σ amplitude
  4. Total CPMG features: 24 raw + 21 ratios = 45
  5. Everything else (Lindblad sim, IQ traces, echo) same as v6/v3
"""

import numpy as np
from scipy.signal import welch, lfilter
from dataclasses import dataclass
import time

PI = np.pi

# ============================================================================
# PARAMETERS
# ============================================================================
@dataclass
class QubitParams:
    qubit_id: int = 0
    f01: float = 4.8044e9
    anharmonicity: float = -200e6
    T1: float = 56.76e-6
    T2: float = 58.18e-6
    readout_freq: float = 7.0477e9

T1_RANGE = (20e-6, 80e-6)
T2_RANGE = (10e-6, 50e-6)
SIGMA_RANGE = (0.1e6, 5e6)
TAU_C_RANGE = (10e-9, 3000e-9)  # 10ns-3μs

COUPLING_LINDBLAD = 5e-3   # Lindblad sim coupling (weak, same as v3/v4)
COUPLING_CPMG = 0.05       # CPMG coupling (10× stronger — more signal!)

# CPMG configuration: 3 timescales × 8 N-values
CPMG_T_VALUES = [3e-6, 10e-6, 30e-6]
CPMG_N_VALUES = [1, 2, 4, 8, 16, 32, 64, 128]
N_CPMG_RAW = len(CPMG_T_VALUES) * len(CPMG_N_VALUES)  # 24
N_CPMG_RATIO = len(CPMG_T_VALUES) * (len(CPMG_N_VALUES) - 1)  # 21
N_CPMG_TOTAL = N_CPMG_RAW + N_CPMG_RATIO  # 45

# Echo (same as v3/v6)
ECHO_TAU_VALUES = [100e-9, 200e-9, 400e-9, 800e-9, 1.6e-6, 3.2e-6, 6.4e-6, 12.8e-6]
N_ECHO = len(ECHO_TAU_VALUES)

# Spectral
N_PSD_BINS = 65
N_ACF_LAGS = 50
N_ALLAN = 7
N_SPECTRAL = N_PSD_BINS + N_ACF_LAGS + N_ALLAN  # 122

# ============================================================================
# NOISE GENERATORS (same as v6, OU vectorized)
# ============================================================================
def generate_pink_noise(n_samples, dt, amplitude, beta=1.0):
    freqs = np.fft.rfftfreq(n_samples, d=dt)
    freqs[0] = freqs[1]
    power = freqs ** (-beta / 2)
    phases = np.random.uniform(0, 2 * PI, len(freqs))
    spectrum = power * np.exp(1j * phases)
    noise = np.fft.irfft(spectrum, n=n_samples)
    noise = noise / (np.std(noise) + 1e-15) * amplitude
    return noise

def generate_ou_noise(n_samples, dt, amplitude, tau_c=100e-9):
    decay = np.exp(-dt / tau_c)
    diffusion = amplitude * np.sqrt(max(0, 1 - decay**2))
    innovations = diffusion * np.random.randn(n_samples)
    xi = lfilter([1.0], [1.0, -decay], innovations)
    return xi

def generate_lorentzian_noise(n_samples, dt, amplitude, n_fluctuators=50,
                               gamma_range=(1e-3, 1e6)):
    log_gammas = np.random.uniform(np.log10(gamma_range[0]),
                                    np.log10(gamma_range[1]), n_fluctuators)
    gammas = 10**log_gammas
    couplings = np.random.randn(n_fluctuators) * amplitude / np.sqrt(n_fluctuators)
    states = np.random.choice([-1, 1], n_fluctuators)
    noise = np.zeros(n_samples)
    for i in range(n_samples):
        noise[i] = np.sum(couplings * states)
        flip_probs = np.clip(gammas * dt, 0, 1)
        flips = np.random.random(n_fluctuators) < flip_probs
        states[flips] *= -1
    return noise

def apply_correlation_envelope(noise, dt, tau_c):
    n = len(noise)
    kernel_len = min(n, int(10 * tau_c / dt))
    if kernel_len < 2:
        return noise
    t_kernel = np.arange(kernel_len) * dt
    kernel = np.exp(-t_kernel / tau_c)
    kernel /= kernel.sum()
    orig_std = np.std(noise)
    filtered = np.convolve(noise, kernel, mode='full')[:n]
    filt_std = np.std(filtered)
    if filt_std > 1e-15:
        filtered *= orig_std / filt_std
    return filtered

# ============================================================================
# LINDBLAD SIMULATION (same as v3/v4/v6)
# ============================================================================
def create_operators(n_levels=3):
    a = np.zeros((n_levels, n_levels), dtype=complex)
    for i in range(n_levels - 1):
        a[i, i+1] = np.sqrt(i + 1)
    n_op = np.diag(np.arange(n_levels, dtype=complex))
    sigma_z = np.diag([1, -1] + [0]*(n_levels-2)).astype(complex)
    return a, n_op, sigma_z

def simulate_qubit(params, noise_trajectory, measurement_time=20e-6, dt=20e-9):
    n_levels = 3
    n_steps = int(measurement_time / dt)
    times = np.linspace(0, measurement_time, n_steps, endpoint=False)
    if len(noise_trajectory) < n_steps:
        noise_trajectory = np.interp(np.linspace(0, 1, n_steps),
                                      np.linspace(0, 1, len(noise_trajectory)),
                                      noise_trajectory)
    else:
        noise_trajectory = noise_trajectory[:n_steps]
    a, n_op, sigma_z = create_operators(n_levels)
    alpha = 2 * PI * params.anharmonicity
    H_rot = (alpha / 2) * n_op @ (n_op - np.eye(n_levels))
    gamma_1 = 1.0 / params.T1
    gamma_phi = max(0, 1.0 / params.T2 - gamma_1 / 2)
    psi = np.array([1, 1, 0], dtype=complex)[:n_levels] / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    sigma_minus = np.zeros((n_levels, n_levels), dtype=complex)
    sigma_minus[0, 1] = 1.0
    proj_exc = np.zeros((n_levels, n_levels), dtype=complex)
    proj_exc[1, 1] = 1.0
    L1, L2 = a, sigma_z
    L1dL1, L2dL2 = L1.T.conj() @ L1, L2.T.conj() @ L2
    exp_vals = np.zeros(n_steps, dtype=complex)
    pops = np.zeros(n_steps)
    for i in range(n_steps):
        xi = noise_trajectory[i]
        noise_dephasing = np.abs(xi) * COUPLING_LINDBLAD
        comm = H_rot @ rho - rho @ H_rot
        D1 = L1 @ rho @ L1.T.conj() - 0.5 * (L1dL1 @ rho + rho @ L1dL1)
        eff_gamma_phi = gamma_phi + noise_dephasing
        D2 = L2 @ rho @ L2.T.conj() - 0.5 * (L2dL2 @ rho + rho @ L2dL2)
        drho = -1j * comm + gamma_1 * D1 + eff_gamma_phi * D2
        rho = rho + dt * drho
        rho = (rho + rho.T.conj()) / 2
        trace = np.trace(rho)
        if np.abs(trace) > 1e-10:
            rho = rho / trace
        exp_vals[i] = np.trace(sigma_minus @ rho)
        pops[i] = np.real(np.trace(proj_exc @ rho))
    return times, exp_vals, pops

# ============================================================================
# HAHN ECHO (Lindblad simulation — same as v3)
# ============================================================================
def simulate_hahn_echo(params, noise_trajectory, tau_echo, dt=20e-9):
    n_levels = 3
    n_half = max(1, int(tau_echo / dt))
    total_steps = 2 * n_half
    noise = noise_trajectory[:total_steps] if len(noise_trajectory) >= total_steps \
        else np.pad(noise_trajectory, (0, max(0, total_steps - len(noise_trajectory))))
    a, n_op, sigma_z = create_operators(n_levels)
    alpha = 2 * PI * params.anharmonicity
    H_rot = (alpha / 2) * n_op @ (n_op - np.eye(n_levels))
    gamma_1 = 1.0 / params.T1
    gamma_phi = max(0, 1.0 / params.T2 - gamma_1 / 2)
    psi = np.array([1, 1, 0], dtype=complex)[:n_levels] / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    sigma_minus = np.zeros((n_levels, n_levels), dtype=complex)
    sigma_minus[0, 1] = 1.0
    sigma_x = np.zeros((n_levels, n_levels), dtype=complex)
    sigma_x[0, 1] = 1.0; sigma_x[1, 0] = 1.0; sigma_x[2, 2] = 1.0
    L1, L2 = a, sigma_z
    L1dL1, L2dL2 = L1.T.conj() @ L1, L2.T.conj() @ L2
    def evolve_step(rho, xi):
        noise_dephasing = np.abs(xi) * COUPLING_LINDBLAD
        comm = H_rot @ rho - rho @ H_rot
        D1 = L1 @ rho @ L1.T.conj() - 0.5 * (L1dL1 @ rho + rho @ L1dL1)
        eff_gamma_phi = gamma_phi + noise_dephasing
        D2 = L2 @ rho @ L2.T.conj() - 0.5 * (L2dL2 @ rho + rho @ L2dL2)
        drho = -1j * comm + gamma_1 * D1 + eff_gamma_phi * D2
        rho = rho + dt * drho
        rho = (rho + rho.T.conj()) / 2
        trace_val = np.trace(rho)
        if np.abs(trace_val) > 1e-10: rho = rho / trace_val
        return rho
    for i in range(n_half):
        rho = evolve_step(rho, noise[i])
    rho = sigma_x @ rho @ sigma_x
    for i in range(n_half, total_steps):
        rho = evolve_step(rho, noise[i])
    return np.abs(np.trace(sigma_minus @ rho))

def simulate_echo_decay_curve(params, noise_trajectory, dt=20e-9):
    echo_amps = np.zeros(N_ECHO, dtype=np.float32)
    for j, tau in enumerate(ECHO_TAU_VALUES):
        echo_amps[j] = simulate_hahn_echo(params, noise_trajectory, tau, dt)
    return echo_amps

# ============================================================================
# MULTI-SCALE CPMG (analytical filter function, C=0.05)
# ============================================================================
def compute_multiscale_cpmg(sigma_hz, tau_c, T1, T2, coupling=COUPLING_CPMG):
    """Compute CPMG features at 3 timescales × 8 N-values + ratio features.

    Returns: (raw_24, ratios_21) = 45 total features.
    raw = W_N for each (T, N) combination
    ratios = W_N/W_1 for N≥2 at each T (isolates τ_c shape from σ)
    """
    sigma_eff_omega = 2 * PI * coupling * sigma_hz
    sigma_eff_omega_sq = sigma_eff_omega ** 2

    # Precompute frequency grid (shared across all T, N)
    omega_max = max(30.0 / tau_c, 2 * PI * 100e6)
    n_freq = 4000
    omega = np.linspace(1e3, omega_max, n_freq)
    dw = omega[1] - omega[0]

    # OU PSD
    S = 2.0 * sigma_eff_omega_sq * tau_c / (1.0 + omega**2 * tau_c**2)

    raw = np.zeros(N_CPMG_RAW, dtype=np.float32)
    ratios = np.zeros(N_CPMG_RATIO, dtype=np.float32)

    gamma_2 = 1.0 / T2
    raw_idx = 0
    ratio_idx = 0

    for ti, T in enumerate(CPMG_T_VALUES):
        w_relax = 0.5 * np.exp(-gamma_2 * T)
        w1_val = None  # W at N=1 for this T (for ratios)

        for ni, N in enumerate(CPMG_N_VALUES):
            delta = T / (2 * N)
            wd2 = omega * delta / 2.0
            cos_wd2 = np.cos(wd2)
            safe_cos = np.where(np.abs(cos_wd2) < 1e-10, 1e-10, cos_wd2)
            tan2 = (np.sin(wd2) / safe_cos) ** 2
            sin2_N = np.sin(N * omega * delta) ** 2
            F_N = (4.0 / omega**2) * tan2 * sin2_N

            chi = np.sum(S * F_N * dw) / PI
            chi = max(0.0, min(chi, 50.0))

            w_val = w_relax * np.exp(-chi)
            raw[raw_idx] = w_val
            raw_idx += 1

            if ni == 0:
                w1_val = max(w_val, 1e-15)
            else:
                ratios[ratio_idx] = w_val / w1_val
                ratio_idx += 1

    return raw, ratios

# ============================================================================
# IQ TRACES & SPECTRAL FEATURES (same as v6/v3)
# ============================================================================
def generate_iq_trace(coherence, populations, times, snr=10.0, phase_offset=0.0):
    coh_amp = np.abs(coherence)
    coh_phase = np.angle(coherence)
    I_clean = coh_amp * np.cos(coh_phase + phase_offset)
    Q_clean = coh_amp * np.sin(coh_phase + phase_offset)
    signal_power = np.mean(I_clean**2 + Q_clean**2)
    noise_std = np.sqrt(signal_power / (2 * snr)) if signal_power > 0 else 0.01
    I = I_clean + noise_std * np.random.randn(len(times))
    Q = Q_clean + noise_std * np.random.randn(len(times))
    return I.astype(np.float32), Q.astype(np.float32)

def extract_spectral_features(I, Q, dt, fs=None):
    if fs is None: fs = 1.0 / dt
    s = I + 1j * Q
    phase = np.unwrap(np.angle(s))
    f_inst = np.diff(phase) / (2 * PI * dt)
    f_inst = f_inst - np.mean(f_inst)
    freqs, psd = welch(f_inst, fs=fs, window='hann', nperseg=128,
                       noverlap=64, nfft=128, detrend='constant', scaling='density')
    log_psd = np.log10(psd + 1e-30).astype(np.float32)
    log_psd = (log_psd - log_psd.mean()) / (log_psd.std() + 1e-8)
    n = len(f_inst)
    x = f_inst - np.mean(f_inst)
    fft_x = np.fft.fft(x, n=2*n)
    acf_full = np.fft.ifft(fft_x * np.conj(fft_x)).real[:n]
    acf_full = acf_full / (acf_full[0] + 1e-30)
    acf = acf_full[1:N_ACF_LAGS+1].astype(np.float32)
    allan = np.zeros(N_ALLAN, dtype=np.float32)
    m_values = [2, 4, 8, 16, 32, 64, 128]
    for idx, m in enumerate(m_values):
        if 2*m >= len(f_inst):
            allan[idx] = allan[idx-1] if idx > 0 else 0; continue
        n_avg = len(f_inst) - 2*m + 1
        if n_avg < 1:
            allan[idx] = allan[idx-1] if idx > 0 else 0; continue
        avar_sum = sum((np.mean(f_inst[j+m:j+2*m]) - np.mean(f_inst[j:j+m]))**2
                       for j in range(n_avg))
        allan[idx] = np.log10(np.sqrt(0.5 * avar_sum / n_avg) + 1e-30)
    allan = (allan - allan.mean()) / (allan.std() + 1e-8)
    return np.concatenate([log_psd, acf, allan])

# ============================================================================
# MAIN GENERATOR
# ============================================================================
def sample_parameters(rng):
    T1 = rng.uniform(*T1_RANGE)
    T2_max = min(T2_RANGE[1], 2 * T1)
    T2_min = min(T2_RANGE[0], T2_max)
    T2 = rng.uniform(T2_min, T2_max)
    sigma = 10 ** rng.uniform(np.log10(SIGMA_RANGE[0]), np.log10(SIGMA_RANGE[1]))
    tau_c = 10 ** rng.uniform(np.log10(TAU_C_RANGE[0]), np.log10(TAU_C_RANGE[1]))
    return sigma, tau_c, T1, T2

def generate_dataset(n_samples=100000, seed=42, output='multipar_v7_dataset.npz'):
    rng = np.random.RandomState(seed)
    np.random.seed(seed)
    measurement_time, dt, fs, snr = 20e-6, 20e-9, 50e6, 10.0
    n_time_points = int(measurement_time / dt)
    noise_distribution = {'pink': 0.25, 'lorentzian': 0.50, 'ou': 0.15, 'mixed': 0.10}

    print("=" * 60)
    print("DATASET GENERATOR v7 (Multi-Scale CPMG)")
    print(f"Generating {n_samples:,} samples...")
    print(f"CPMG coupling: C={COUPLING_CPMG} (10× Lindblad)")
    print(f"CPMG timescales: T={[f'{t*1e6:.0f}μs' for t in CPMG_T_VALUES]}")
    print(f"CPMG N-values: {CPMG_N_VALUES}")
    print(f"CPMG features: {N_CPMG_RAW} raw + {N_CPMG_RATIO} ratios = {N_CPMG_TOTAL}")
    print(f"τ_c: {TAU_C_RANGE[0]*1e9:.0f}ns - {TAU_C_RANGE[1]*1e9:.0f}ns (log-uniform)")
    print(f"Probe freq range: {CPMG_N_VALUES[0]/(2*CPMG_T_VALUES[-1])/1e3:.1f} kHz "
          f"to {CPMG_N_VALUES[-1]/(2*CPMG_T_VALUES[0])/1e6:.1f} MHz")
    print("=" * 60)

    traces_I = np.zeros((n_samples, n_time_points), dtype=np.float32)
    traces_Q = np.zeros((n_samples, n_time_points), dtype=np.float32)
    coherence_amp = np.zeros((n_samples, n_time_points), dtype=np.float32)
    populations_arr = np.zeros((n_samples, n_time_points), dtype=np.float32)
    spectral_features = np.zeros((n_samples, N_SPECTRAL), dtype=np.float32)
    echo_features = np.zeros((n_samples, N_ECHO), dtype=np.float32)
    cpmg_raw = np.zeros((n_samples, N_CPMG_RAW), dtype=np.float32)
    cpmg_ratios = np.zeros((n_samples, N_CPMG_RATIO), dtype=np.float32)
    noise_amplitudes = np.zeros(n_samples, dtype=np.float32)
    tau_c_values = np.zeros(n_samples, dtype=np.float32)
    T1_values = np.zeros(n_samples, dtype=np.float32)
    T2_values = np.zeros(n_samples, dtype=np.float32)
    noise_types_arr = np.zeros(n_samples, dtype=np.int32)

    type_map = {'pink': 0, 'lorentzian': 1, 'ou': 2, 'mixed': 3}
    sample_idx = 0
    t_start = time.time()

    for noise_type_name, fraction in noise_distribution.items():
        n_type = int(n_samples * fraction)
        print(f"\n[{noise_type_name.upper()}] {n_type:,} samples...")
        for i in range(n_type):
            if i % 2000 == 0:
                elapsed = time.time() - t_start
                rate = (sample_idx + 1) / elapsed if elapsed > 0 else 0
                eta = (n_samples - sample_idx) / rate / 60 if rate > 0 else 0
                print(f"  {sample_idx:,}/{n_samples:,} ({100*sample_idx/n_samples:.1f}%) "
                      f"- {rate:.0f} samples/sec - ETA: {eta:.1f} min")

            sigma, tau_c, T1, T2 = sample_parameters(rng)
            params = QubitParams(); params.T1 = T1; params.T2 = T2

            if noise_type_name == 'pink':
                xi_t = generate_pink_noise(n_time_points, dt, sigma)
                xi_t = apply_correlation_envelope(xi_t, dt, tau_c)
            elif noise_type_name == 'lorentzian':
                xi_t = generate_lorentzian_noise(n_time_points, dt, sigma)
                xi_t = apply_correlation_envelope(xi_t, dt, tau_c)
            elif noise_type_name == 'ou':
                xi_t = generate_ou_noise(n_time_points, dt, sigma, tau_c=tau_c)
            elif noise_type_name == 'mixed':
                w = rng.uniform(0.3, 0.7)
                xi_t = generate_pink_noise(n_time_points, dt, sigma * w)
                xi_t += generate_lorentzian_noise(n_time_points, dt, sigma * (1 - w), n_fluctuators=30)
                xi_t = apply_correlation_envelope(xi_t, dt, tau_c)

            t, exp_vals, pops = simulate_qubit(params, xi_t, measurement_time, dt)
            phase_offset = rng.uniform(0, 2 * PI)
            I, Q = generate_iq_trace(exp_vals, pops, t, snr=snr, phase_offset=phase_offset)

            traces_I[sample_idx] = I
            traces_Q[sample_idx] = Q
            coherence_amp[sample_idx] = np.abs(exp_vals).astype(np.float32)
            populations_arr[sample_idx] = pops.astype(np.float32)
            spectral_features[sample_idx] = extract_spectral_features(I, Q, dt, fs)
            echo_features[sample_idx] = simulate_echo_decay_curve(params, xi_t, dt)

            # Multi-scale CPMG with stronger coupling
            cr, crat = compute_multiscale_cpmg(sigma, tau_c, T1, T2, COUPLING_CPMG)
            cpmg_raw[sample_idx] = cr
            cpmg_ratios[sample_idx] = crat

            noise_amplitudes[sample_idx] = sigma
            tau_c_values[sample_idx] = tau_c
            T1_values[sample_idx] = T1
            T2_values[sample_idx] = T2
            noise_types_arr[sample_idx] = type_map[noise_type_name]
            sample_idx += 1

    idx = rng.permutation(n_samples)
    for arr in [traces_I, traces_Q, coherence_amp, populations_arr,
                spectral_features, echo_features, cpmg_raw, cpmg_ratios,
                noise_amplitudes, tau_c_values, T1_values, T2_values, noise_types_arr]:
        arr[:] = arr[idx]

    np.savez_compressed(output,
        traces_I=traces_I, traces_Q=traces_Q,
        coherence_amp=coherence_amp, populations=populations_arr,
        spectral_features=spectral_features, echo_features=echo_features,
        cpmg_raw=cpmg_raw, cpmg_ratios=cpmg_ratios,
        noise_amplitudes=noise_amplitudes, tau_c_values=tau_c_values,
        T1_values=T1_values, T2_values=T2_values, noise_types=noise_types_arr)

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"DONE in {elapsed/60:.1f} minutes")
    print(f"Saved to {output}")
    print(f"σ  : {noise_amplitudes.min()/1e6:.2f} - {noise_amplitudes.max()/1e6:.2f} MHz")
    print(f"τ_c: {tau_c_values.min()*1e9:.1f} - {tau_c_values.max()*1e9:.1f} ns")
    print(f"\nCPMG raw features ({N_CPMG_RAW}):")
    for ti, T in enumerate(CPMG_T_VALUES):
        for ni, N in enumerate(CPMG_N_VALUES):
            fi = ti * len(CPMG_N_VALUES) + ni
            ca = cpmg_raw[:, fi]
            print(f"  T={T*1e6:4.0f}μs N={N:3d}: mean={ca.mean():.4f} std={ca.std():.4f}")
    print(f"\nCPMG ratio features ({N_CPMG_RATIO}):")
    for ti, T in enumerate(CPMG_T_VALUES):
        for ni in range(1, len(CPMG_N_VALUES)):
            ri = ti * (len(CPMG_N_VALUES) - 1) + (ni - 1)
            cr = cpmg_ratios[:, ri]
            print(f"  T={T*1e6:4.0f}μs N={CPMG_N_VALUES[ni]:3d}/N=1: "
                  f"mean={cr.mean():.4f} std={cr.std():.4f}")
    print(f"{'='*60}")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=str, default='multipar_v7_dataset.npz')
    parser.add_argument('--n-samples', type=int, default=100000)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    generate_dataset(n_samples=args.n_samples, seed=args.seed, output=args.output)
