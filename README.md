# When the data changes: can a failure-prediction model still be trusted?

**A time-ordered study of real semiconductor production data.**
Final project for CS531 Data Science (Prof. A Paul), December 2026.

> When production data drifts over time, does a model's promised error rate still hold, and can we detect and
> correct the drift using the data itself?

## The idea

A model predicts which production runs will fail. It may **act alone** when it is confident and **defer to a human**
otherwise. Its threshold is chosen so that wrong automatic decisions stay below a target rate α (conformal risk
control, CRC). That promise assumes the data is *exchangeable*: tomorrow looks like yesterday.

This project tests the assumption on SECOM, 1,567 time-stamped production runs with 590 sensors (July to October 2008):

1. **Detect drift** with per-sensor KS tests, the Population Stability Index (PSI) and adversarial validation.
2. **Replay production in time order** and compare it with 100 shuffled orders (a permutation control).
3. **Repair the promise** with rolling recalibration and Adaptive Conformal Inference (ACI), and measure the price: the
   share of runs sent to humans.

## Main results

Target error rate α = 2%, seed 42, 100 shuffled orders.

| Policy | Wrong automatic decisions | Runs sent to humans |
|---|---|---|
| Static threshold | 2.39% | 43.5% |
| Rolling recalibration | 1.27% | 56.5% |
| ACI | 1.91% | 36.5% |

- **The data drifts.** 375 of 458 testable sensors differ between early and late runs (KS test, p < 0.05; 275 after
  Bonferroni). A classifier separates early from late runs with an AUC of 0.998.
- **A random split hides it.** Trained on a random 40% of runs, the two models reach a ROC-AUC of about 0.65 and 0.70.
  Trained on the past and tested on the future, they reach 0.47 and 0.35.
- **The static miss alone is not unusual.** About a quarter of the shuffled orders do at least as badly
  (permutation p = 0.24).

![Error rate and threshold of each policy over time](figures/drift_stream_over_time.png)

## Repository layout

| Path | Content |
|---|---|
| `notebooks/03_drift.ipynb` | **Main results**: drift detection, time-ordered deployment, the three policies |
| `notebooks/02_secom.ipynb` | Data cleaning, PCA, model comparison, the guarantee on a random split |
| `notebooks/01_ai4i.ipynb` | Optional method check on synthetic data (saved without outputs; its data is not included) |
| `src/drift.py` | KS, PSI, adversarial validation, deployment simulation (static, rolling, ACI) |
| `src/selective.py` | CRC, Learn then Test, evaluation helpers |
| `data/` | The SECOM files, with source and licence |
| `figures/` | Figures saved by the notebooks |

## Run it

```bash
git clone https://github.com/Thewo-6/secom-data-drift.git
cd secom-data-drift
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

Run `notebooks/02_secom.ipynb`, then `notebooks/03_drift.ipynb`. Each takes a few minutes at most. Newer library
versions can change a few comparison figures in the second or third decimal.

## Data

SECOM: M. McCann and A. Johnston, UCI Machine Learning Repository, 2008,
https://archive.ics.uci.edu/dataset/179/secom. See [`data/README.md`](data/README.md).
