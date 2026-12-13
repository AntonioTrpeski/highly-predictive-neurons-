# Results

Contiguous-time 5-fold CV, 16-direction accuracy (chance = 0.0625). Generated
with `predictive-neurons run --config configs/<name>.yaml`.

## V1 L2/3/4 — All neurons ($N = 3,863$)

Full population: **0.819 ± 0.028** (orientation accuracy: 0.840, mean circular
error: 8.9°). Median lag-1 autocorrelation: 0.262.

| $k$ | % V1 | L1 | L2 | ANOVA-F | Random-$k$ (mean ± std) | $z$ (L1) | $p$ (L1) |
| ---: | ---: | :---: | :---: | :---: | :---: | ---: | ---: |
| 5 | 0.13% | 0.384 | 0.362 | 0.259 | 0.117 ± 0.026 | 10.1 | 0.032 |
| 10 | 0.26% | 0.500 | 0.470 | 0.398 | 0.149 ± 0.018 | 18.7 | 0.032 |
| 25 | 0.65% | 0.632 | 0.632 | 0.578 | 0.218 ± 0.024 | 16.7 | 0.032 |
| 37 | 0.96% | 0.690 | 0.690 | 0.628 | 0.258 ± 0.034 | 12.4 | 0.032 |
| 50 | 1.29% | 0.712 | 0.720 | 0.680 | 0.299 ± 0.029 | 14.0 | 0.032 |
| 100 | 2.59% | 0.749 | 0.746 | 0.717 | 0.399 ± 0.031 | 11.1 | 0.032 |
| 200 | 5.18% | 0.777 | 0.771 | 0.773 | 0.494 ± 0.019 | 14.4 | 0.091* |
| 500 | 12.9% | 0.786 | 0.792 | 0.795 | 0.593 ± 0.013 | 13.9 | 0.091* |

*Empirical $p$-value floor is $1/(N_{\text{draws}} + 1)$: 0.032 for 30 draws
($k \le 100$) and 0.091 for 10 draws ($k > 100$). In every case 0 random draws
exceeded the selected subset.

External reference: **JadBio-25** = 0.643 ± 0.034 (selected prior to CV).

### Population ablation (`v1_all`, removing top-$k$ L2 neurons)

| Removed $k$ | Remaining | Accuracy | Drop |
| ---: | ---: | :---: | ---: |
| 0 | 3,863 | 0.819 ± 0.028 | 0.000 |
| 25 | 3,838 | 0.813 ± 0.031 | −0.006 |
| 50 | 3,813 | 0.804 ± 0.032 | −0.015 |
| 100 | 3,763 | 0.792 ± 0.037 | −0.027 |
| 200 | 3,663 | 0.786 ± 0.035 | −0.033 |
| 500 | 3,363 | 0.753 ± 0.033 | −0.066 |
| 1,000 | 2,863 | 0.711 ± 0.042 | −0.108 |
| 2,000 | 1,863 | 0.627 ± 0.032 | −0.192 |

### Angular error structure (`v1_all`, 695 errors)

- **79.7%** off by $\pm 22.5^\circ$ (adjacent direction bin).
- **11.4%** off by $180^\circ$ (opposite direction, same orientation) and **5.2%** by $157.5^\circ$.
- **3.7%** across all other angles ($45^\circ$–$135^\circ$).

## V1 L2/3/4 — ROP subset ($N = 1,836$)

Full population: **0.814 ± 0.034** (orientation accuracy: 0.834, mean circular
error: 9.0°).

| $k$ | % ROP | L1 | L2 | ANOVA-F | Random-$k$ (mean ± std) | $z$ (L1) |
| ---: | ---: | :---: | :---: | :---: | :---: | ---: |
| 5 | 0.27% | 0.369 | 0.335 | 0.259 | 0.140 ± 0.013 | 17.2 |
| 10 | 0.54% | 0.499 | 0.473 | 0.398 | 0.191 ± 0.023 | 13.4 |
| 25 | 1.36% | 0.642 | 0.626 | 0.578 | 0.289 ± 0.029 | 12.0 |
| 37 | 2.02% | 0.689 | 0.693 | 0.628 | 0.356 ± 0.031 | 10.7 |
| 50 | 2.72% | 0.711 | 0.719 | 0.680 | 0.389 ± 0.023 | 13.5 |
| 100 | 5.45% | 0.749 | 0.735 | 0.717 | 0.498 ± 0.021 | 11.6 |
| 200 | 10.9% | 0.785 | 0.771 | 0.773 | 0.590 ± 0.015 | 12.5 |
| 500 | 27.2% | 0.801 | 0.791 | 0.795 | 0.697 ± 0.010 | 9.7 |

Ablation (`v1_rop`): removing top 25 drops accuracy by −0.9% (0.804); top 100 by
−2.9% (0.785); top 500 by −8.7% (0.727); top 1,500 (336 remaining) still
decodes at 0.495.

## Interpretation

1. **Sparse sufficiency:** 25–100 neurons (~0.7–2.6% of V1 L2/3/4) recover
   77–91% of full-population accuracy, consistently >10 SD above random subsets.
2. **Multivariate advantage:** at small $k$ (5–50), L1/L2 beats univariate
   ANOVA-F by +4 to +12 percentage points by covering all 16 directions rather
   than over-sampling the sharpest individual orientation.
3. **Population redundancy:** ablating the top 50–100 neurons barely reduces
   full-population accuracy (−1.5% to −2.7%). The code is distributed across a
   heavy-tailed population, not concentrated in a uniquely necessary elite set.
