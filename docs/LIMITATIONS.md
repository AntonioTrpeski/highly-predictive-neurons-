# Limitations

- **Single animal:** the FRP dataset covers one mouse (Mouse 3, 3,840 segments).
  Results characterize this recording and do not test cross-animal generalization.
- **Linear decoder focus:** the primary decoder is L2 multinomial logistic
  regression; nonlinear decoders could shift absolute accuracy slightly, though
  direction decoding from V1 firing rates is already largely linearly separable
  (81.9% with 95%+ of errors at $\pm 22.5^\circ$ or $180^\circ$).
- **ROP pre-filter:** `v1_rop` uses an externally computed orientation-tuning
  filter. `v1_all` (all 3,863 V1 L2/3/4 neurons) avoids this filter and produces
  nearly identical subset curves.
- **JadBio-25 reference:** the 25 JadBio neurons were selected externally prior
  to this CV split and are shown for reference only, not as a leak-free baseline.
- **Empirical p-value floor:** with 30 random draws, the smallest achievable
  Phipson–Smyth empirical $p$-value is $1/31 = 0.032$ (even when $z > 10$).
  Increase `evaluation.n_random_draws` in the YAML config for a finer floor.
