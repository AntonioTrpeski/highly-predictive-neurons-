# Predictive Neurons

Sparse sufficiency and population redundancy in mouse V1 directional decoding
(two-photon firing rates, 16 stimulus directions, 3,840 segments).

## Claim

A small multivariate-selected subset (~1–3% of V1 neurons) recovers 84–91% of
full-population decoding accuracy under leak-free contiguous-time CV, well above
random subsets of equal size ($z > 10$, $p = 0.032$ floor for 30 null draws) and
univariate tuning selection. Population ablation shows these neurons are
sufficient, not uniquely necessary: V1 coding is heavily redundant.

## Results (V1 L2/3/4, $N = 3,863$, full = 0.819)

Contiguous-time 5-fold CV, 16-direction accuracy (chance = 0.0625). Full tables
in [docs/RESULTS.md](docs/RESULTS.md).

| $k$ | % V1 | L1 | L2 | ANOVA-F | Random-$k$ | % of full |
| ---: | ---: | :---: | :---: | :---: | :---: | ---: |
| 10 | 0.26% | 0.500 | 0.470 | 0.398 | 0.149 ± 0.018 | 61.0% |
| 25 | 0.65% | 0.632 | 0.632 | 0.578 | 0.218 ± 0.024 | 77.2% |
| 37 | 0.96% | 0.690 | 0.690 | 0.628 | 0.258 ± 0.034 | 84.2% |
| 50 | 1.29% | 0.712 | 0.720 | 0.680 | 0.299 ± 0.029 | 87.9% |
| 100 | 2.59% | 0.749 | 0.746 | 0.717 | 0.399 ± 0.031 | 91.4% |
| 200 | 5.18% | 0.777 | 0.771 | 0.773 | 0.494 ± 0.019 | 94.9% |

Removing the top 50 neurons drops full-population accuracy by only 1.5% (0.819 →
0.804); removing the top 500 drops it by 6.6% (to 0.753).

## Install

```bash
pip install -e ".[dev]"
```

## Usage

```bash
# Run full study (selection curves, random null, ablation, angular errors, plots)
predictive-neurons run --config configs/v1_all.yaml

# Run on the V1 ROP subset (includes JadBio-25 reference)
predictive-neurons run --config configs/v1_rop.yaml

# Inspect resolved config or regenerate plots
predictive-neurons info --config configs/v1_all.yaml
predictive-neurons plot --report results/v1_all/report.json
```

## Layout

```
configs/    YAML configs (v1_all, v1_rop, all_areas)
docs/       methodology, results, limitations
src/        predictive_neurons (config, data, splits, selection, evaluation, plots, cli)
tests/      synthetic unit & integration tests
```

## License

MIT. See [LICENSE](LICENSE).
