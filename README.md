# Real-Time Quantum Noise Characterization

## Problem
Calibrating superconducting qubits requires 30,000+ measurements taking ~1 hour. This is the bottleneck for scaling quantum computers.

## Solution
Physics-informed ML that infers noise parameters from 20 measurements in <1 second (**1500x speedup**).

## Architecture
- **Mamba** (structured state-space model) to capture long-range correlations
- Physics-informed loss enforcing Lindblad master equation
- Multi-scale CPMG spectroscopy for parameter disambiguation

## Results
- **R² > 0.99** for T₁/T₂ estimation
- **R² > 0.90** for non-Markovian noise parameters
- Trained on 100k+ synthetic traces

### 1. Generalization Across Noise Profiles
![Generalization Performance](plots/noise_generalization_results.png)

### 2. Algorithmic Comparison (Mamba vs CNN)
![Model Comparison](plots/mamba_comparison_figure.png)

### 3. Continuous Drift Tracking
![Drift Tracking](plots/money_shot_drift_tracking.png)

## Tech Stack
PyTorch, NumPy, SciPy, Matplotlib

## Repository Structure
- `train.py`: Mamba model architecture and PyTorch training loop.
- `generate_data.py`: Code for simulating the Lindblad master equation and noisy traces.
- `predict.py`: Inference script for performing single-shot noise characterization.

## Usage
To test the inference speed and output, run:
```bash
python predict.py
```
This will simulate a dummy pulse sequence and pass it through the model architecture.
