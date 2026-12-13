# Methodology

## Data

Mouse 3 two-photon firing rates per stimulus segment (FRPs): 3,840 segments
(240 blocks × 16 Monet motion directions spaced by 22.5°, 240 segments per
class, chance = 6.25%).

Populations tested:
- `v1_all`: all 3,863 V1 L2/3/4 neurons (primary — no tuning pre-filter).
- `v1_rop`: 1,836 V1 L2/3/4 neurons with reliable orientation preference (ROP).
- `all_areas`: all 9,314 recorded neurons (V1, AL, LM, RL).

## Validation protocol

- **Contiguous-time 5-fold CV:** the 240 stimulus blocks are partitioned into 5
  contiguous time chunks (48 blocks = 768 segments per fold). Consecutive
  segments have median lag-1 autocorrelation $r = 0.262$, so contiguous-time
  splits prevent temporal leakage between train and test.
- **No selection leakage:** `StandardScaler` and neuron ranking (`l1`, `l2`,
  `anova_f`, `mutual_info`) are fit strictly on each fold's training set.
- **Decoder:** L2-regularized multinomial logistic regression (`C = 0.5` for
  $k \le 100$, `C = 0.1` for $k > 100$ and full population).
- **Statistical significance:** for each $k$, `n_random_draws` random subsets
  of size $k$ are evaluated on the exact same CV folds to form an empirical null
  distribution, reporting $z$-score and Phipson–Smyth empirical $p$-value
  $(1 + \#\{\text{null} \ge \text{obs}\}) / (1 + N_{\text{draws}})$.
- **Population ablation:** top-$k$ neurons (ranked on each training fold) are
  removed and the decoder is refit on the remaining $N - k$ neurons to test
  necessity vs. redundancy.
- **Angular error analysis:** circular error in 22.5° bins, mean circular error,
  and 8-class orientation accuracy (collapsing $\theta$ and $\theta + 180^\circ$).
