# Uncertainty Quantification with Neural Networks

**UE D – Deep Learning · IMT Atlantique · November 2026**
Skander Amor · Malak Milib

A regression network usually returns a single value ŷ for each input x, with no indication of how much it can be trusted. This project makes a small network predict its own uncertainty, first by assuming Gaussian noise and learning its variance with the **negative log-likelihood (NLL)**, then without any distribution assumption by predicting **quantiles with the pinball loss**.

## Contents

| Part | Data | Model | Loss |
|---|---|---|---|
| 1. Constant variance | y = x + ε, ε ~ N(0, 0.5²), 100 points | linear μ(x) = ax + b, one learned log σ² | Gaussian NLL |
| 2. Variance depending on x | y = x + ε, ε ~ N(0, x²), 1,000 points | MLP 1 → 32 → 2, outputs μ(x) and log σ²(x) | Gaussian NLL |
| 3. Quantile regression | same data as part 2 | MLP 1 → 32 → 5, outputs Q5, Q25, Q50, Q75, Q95 | sum of pinball losses |
| 4. Non-Gaussian noise | centred gamma noise (shape 2, scale 1) | same quantile model | sum of pinball losses |

Key formulas:

- Gaussian NLL (constant dropped): `½ log σ² + (y − μ)² / 2σ²`
- Pinball loss for level τ: `max(τ (y − q), (τ − 1)(y − q))`

σ² is obtained as `exp(log σ²)` so that it stays strictly positive.

## Main results

**Part 1, constant variance (5,000 iterations)**

| Parameter | Learned | True |
|---|---|---|
| slope a | 0.98 | 1 |
| intercept b | 0.17 | 0 |
| σ | 0.51 | 0.5 |

94% of the points fall in μ ± 2σ (target 95%).

**Part 2, variance depending on x:** 67.6% of the points in μ ± σ (target 68%) and 95.5% in μ ± 2σ (target 95%). The predicted σ(x) follows the true |x| where the data are dense.

**Parts 3 and 4, quantile regression:** share of the points below each predicted quantile.

| Quantile | Target | Gaussian noise | Gamma noise |
|---|---|---|---|
| Q5 | 5% | 4.7% | 4.7% |
| Q25 | 25% | 23.0% | 23.0% |
| Q50 | 50% | 47.3% | 49.1% |
| Q75 | 75% | 73.4% | 74.8% |
| Q95 | 95% | 95.1% | 95.0% |

On gamma noise, the Gaussian model 2 trained with the NLL on the same data is badly calibrated: 0.2% of the points below its Q5, 58.5% below its median and 93.0% below its Q95, because its intervals μ + zσ are symmetric while the noise is not. Its median is 0.30 above the true one, against 0.03 for the quantile model, which stays calibrated because the pinball loss assumes no distribution.

## Repository layout

```
sujet_projet_deep_learning_incertitude.ipynb   notebook with the four parts (code and comments in French)
figures/                                       figures exported by the notebook (part1_… to part4_…)
report/report.pdf                              2-page report
report/report.tex                              LaTeX source (uses the figures in ../figures/)
slides/presentation_full.pdf                   full presentation (22 slides, English)
slides/presentation_short.pdf                  short visual presentation (9 slides, English)
Presentation_Sujet.pdf                         project subject given by the teacher
```

## Running the notebook

Tested with Python 3.9, PyTorch 2.8, NumPy 2.0 and Matplotlib 3.9.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch numpy matplotlib ipykernel
```

Then open the notebook in VS Code or Jupyter with the `.venv` kernel and run the cells in order. Each part can be run on its own after the import cell.

## Reference

A. F. Psaros, X. Meng, Z. Zou, L. Guo, G. E. Karniadakis, *Uncertainty quantification in scientific machine learning: Methods, metrics, and comparisons*, Journal of Computational Physics 477 (2023) 111902. [doi:10.1016/j.jcp.2022.111902](https://doi.org/10.1016/j.jcp.2022.111902)
