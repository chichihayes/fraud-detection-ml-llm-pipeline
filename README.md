# Two-Layer Fraud Detection: Gradient-Boosted Ensemble + LLM Adjudication

A fraud-detection pipeline on the [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) dataset (590K credit-card transactions, 3.5% fraud rate) that pairs a stacked machine-learning ensemble with a large-language-model triage layer for the cases the ML layer is genuinely unsure about.

The core idea: gradient-boosted trees do almost all of the heavy lifting on this data (it's mostly anonymized numeric features — there's nothing "linguistic" for an LLM to out-perform trees on), so the LLM isn't a second classifier competing with the ensemble. It's a downstream adjudicator that reads a structured explanation of *why* the ensemble is unsure and returns a policy-style decision plus a human-readable rationale — the kind of judgment call a loss function can't express, and an artifact a raw probability can't produce.

## Architecture

```mermaid
flowchart TD
    A[Raw transactions] --> B[Feature engineering<br/>+ chronological train/val split]
    B --> C1[XGBoost]
    B --> C2[LightGBM]
    B --> C3[CatBoost]
    B --> C4[Random Forest]
    C1 & C2 & C3 & C4 --> D[Logistic-regression<br/>meta-learner]
    D --> E{Stacked fraud<br/>probability}
    E -->|low score| F[Auto-approve]
    E -->|high score| G[Auto-decline]
    E -->|gray zone| H[SHAP top-feature<br/>explanation]
    H --> I[LLM adjudication<br/>via OpenRouter]
    I -->|clear signal| J[Approve / Decline]
    I -->|conflicting signal| K[Escalate to human analyst]
```

**Layer 1 — ML ensemble.** XGBoost, LightGBM, CatBoost, and Random Forest are trained with out-of-fold predictions on a `TimeSeriesSplit` (never a random split — this dataset is chronological, and a random split leaks future transactions into training). Their out-of-fold outputs feed a logistic-regression meta-learner, and all four base models are refit on the full training set for deployment.

**Layer 2 — LLM adjudication.** Only transactions whose stacked probability lands in the ambiguous "gray zone" between the auto-approve and auto-decline thresholds get sent to an LLM. Each one arrives with a SHAP explanation (top contributing features, their raw values, and their signed contribution to the score) — no raw dataset access, just the evidence a human analyst would look at. The model returns a structured `approve` / `decline` / `escalate_to_human` decision with a short rationale, via a JSON-schema-constrained call to OpenRouter (provider-agnostic — works with any OpenRouter model slug).

## Results

Time-based holdout (118K transactions, chronologically after the training window):

| Model | PR-AUC | ROC-AUC | Recall @ 1% FPR |
|---|---|---|---|
| XGBoost | 0.4854 | 0.8935 | 0.3930 |
| **LightGBM** | **0.5388** | **0.9078** | **0.4424** |
| CatBoost | 0.4844 | 0.9029 | 0.3935 |
| Random Forest | 0.4630 | 0.8794 | 0.3772 |
| Stacked ensemble | 0.5243 | 0.9124 | 0.4213 |

At a 1%-false-positive operating point, LightGBM alone catches **1,798 of 4,064** fraud transactions in the holdout (44.2% recall) — more than any other individual model, and more than the stack.

**End-to-end pipeline, with calibrated gray-zone thresholds:**

| Path | Volume | Share |
|---|---|---|
| Auto-approved (Layer 1) | 87,191 | 73.8% |
| Auto-declined (Layer 1) | 23,825 | 20.2% |
| Sent to LLM adjudication | 7,092 | 6.0% |

Layer 1 auto-decides **94% of transactions without ever calling the LLM** — the two-layer split is doing its job of keeping the expensive/slow call scoped to genuinely ambiguous cases. On a 200-case sample of the gray zone, the LLM layer hit 98.2% accuracy on the cases it was willing to decide, and escalated 73% to human review rather than guess on conflicting evidence.

### Honest findings, not just headline numbers

- **The stacked ensemble underperforms its best individual member.** LightGBM alone beats the stack on PR-AUC and recall. With only 3 chronological CV folds, the meta-learner overweighted CatBoost — the *weakest* individual model on the true holdout — from noisy out-of-fold signal. A production version would either simplify to LightGBM-primary or increase the fold count.
- **Raw ensemble scores are not calibrated probabilities.** `scale_pos_weight` (used to correct for the 27:1 class imbalance) inflates predicted scores — the minimum score in the holdout was 0.07, not ~0. Gray-zone thresholds had to be picked empirically off a fraud-rate-by-score-band table, not assumed to mean "35% chance of fraud." Isotonic/Platt calibration would fix this for production.
- **The LLM is conservative by design, which trades decision coverage for safety.** A 73% escalation rate means the adjudication layer isn't shrinking the human queue by much yet in its default configuration — tunable via model choice and prompt, but a real tradeoff between "decide confidently" and "never guess wrong."

## Repository structure

```
fraud_pipeline/
├── src/
│   ├── prep_features.py     # merge, feature engineering, chronological split
│   ├── train_layer1.py      # train + stack the 4-model ensemble
│   ├── shap_explain.py      # SHAP explanations for gray-zone transactions
│   ├── llm_adjudicate.py    # LLM triage layer (OpenRouter, concurrent, JSON-schema output)
│   └── pipeline_summary.py  # end-to-end decision fusion + evaluation
├── models/
│   └── val_metrics.json     # validation metrics for all 5 models
├── requirements.txt
└── README.md
```

## Running it

```bash
pip install -r requirements.txt

# 1. Download the IEEE-CIS Fraud Detection files from Kaggle into raw_data/
#    (train_transaction.csv, train_identity.csv, ...), or set RAW_DATA_DIR.

cd src
python prep_features.py                              # merge + engineer + split
python train_layer1.py                                # train the 4-model stack
python shap_explain.py --low 0.35 --high 0.45          # explain the gray zone

export OPENROUTER_API_KEY=sk-or-...
python llm_adjudicate.py --limit 200 --workers 8        # adjudicate a sample
python pipeline_summary.py --low 0.35 --high 0.45        # final decision fusion + metrics
```

## Stack

Python · pandas · scikit-learn · XGBoost · LightGBM · CatBoost · SHAP · OpenRouter (LLM triage, provider-agnostic)

## Related projects

- [**ai-sector-eigen-correlation-explorer**](https://github.com/chichihayes/ai-sector-eigen-correlation-explorer) — eigenvector/correlation analysis across market sectors
- [**multistage-timeseries-forex-ml**](https://github.com/chichihayes/multistage-timeseries-forex-ml) — multi-stage time-series ML for forex prediction

## License

MIT — see [LICENSE](LICENSE).
