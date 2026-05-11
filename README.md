# AMEX Credit Default Prediction — 1st Place Solution Reproduction

Reproducing the [winning solution](https://www.kaggle.com/competitions/amex-default-prediction/writeups/lucky-shake-1st-solution-update-github-code) for [Kaggle's American Express Default Prediction competition](https://www.kaggle.com/competitions/amex-default-prediction). Combines LightGBM DART with GRU neural networks to explore feature engineering, multi-model ensemble, and time-series modeling in credit risk assessment.

## Dataset

The competition dataset contains anonymized credit card statement data from American Express. The task is binary classification — predict whether a customer will default within 120 days after their last statement.

| Attribute | Value |
|-----------|-------|
| Train customers | 458,913 |
| Default rate | 25.89% |
| Raw features | 188 (per statement) |
| Statements per customer | 1–13 (mean 12.1) |
| Date range | 2017-03-01 to 2018-03-31 |
| Train CSV size | 16.4 GB |
| Test CSV size | 33.8 GB |

### Feature Categories

| Prefix | Count | Description |
|--------|-------|-------------|
| D_ | 96 | Delinquency variables |
| B_ | 40 | Balance variables |
| R_ | 28 | Risk variables |
| S_ | 21 | Spend variables |
| P_ | 3 | Payment variables |
| Categorical | 11 | Encoded categorical features (D_63, D_64, B_30, etc.) |

![Data Overview](output/visualizations/data_overview.png)

## Approach

### Pipeline Overview

The solution follows a 7-step pipeline based on the 1st-place architecture:

```
Raw CSV → Denoise → Feature Engineering → Series LGB → Feature Combine → LGB + NN → Ensemble
```

| Step | Description | Key Technique |
|------|-------------|---------------|
| 1. Denoise | Chunked CSV→Feather, encode categoricals, floor numerics ×100 | Data quality |
| 2. Manual Features | 9 aggregated feature sets from raw time series | Mean/std/min/max/last/diff + rank + last-K windows |
| 3. Series LGB OOF | Preliminary LightGBM on raw series → OOF predictions padded to 13 months | Pseudo-label features |
| 4. Feature Combine | Merge 6403 features, prepare NN inputs (GreedyFindBin discretization) | Feature fusion |
| 5. LGB Main | Two LightGBM-DART models (5-fold CV, 4500 rounds) | Gradient boosting |
| 6. NN Training | Two GRU-based models: series-only and series+features | Sequence modeling |
| 7. Ensemble | Weighted blend: 0.30×LGB₁ + 0.35×LGB₂ + 0.15×NN₁ + 0.10×NN₂ | Model fusion |

### Feature Engineering

Nine feature sets are generated from the raw time-series data through aggregation:

| Feature Set | Dimensions | Aggregations | Window |
|-------------|-----------|--------------|--------|
| `cat` | 216 | mean, std, sum, last + nunique | Full history |
| `num` | 1,063 | mean, std, min, max, sum, last | Full history |
| `diff` | 1,063 | mean, std, min, max, sum, last | Full history |
| `last3_cat` | 157 | mean, std, sum + nunique | Last 3 months |
| `last3_num` | 886 | mean, std, min, max, sum | Last 3 months |
| `last3_diff` | 886 | mean, std, min, max, sum | Last 3 months |
| `last6_num` | 886 | mean, std, min, max, sum | Last 6 months |
| `rank_num` | 178 | last (percentile rank) | Full history |
| `ym_rank_num` | 1,063 | last (year-month percentile rank) | Full history |

Total aggregated features: **6,403** (after deduplication and adding 13 target-OOF features).

### Models

#### LightGBM (DART boosting)

Two DART-boosted LightGBM models trained on aggregated features:

```python
params = {
    'boosting': 'dart',
    'num_leaves': 64,
    'learning_rate': 0.035,
    'feature_fraction': 0.05,
    'bagging_fraction': 0.75,
    'min_data_in_leaf': 256,
    'lambda_l1': 0.1,
    'lambda_l2': 30,
    'num_boost_round': 4500,
    'early_stopping_rounds': 100,
}
```

- **LGB Manual**: 6,389 features (without target-OOF features)
- **LGB Manual + Series OOF**: ~6,403 features (includes series-OOF predictions)

Both use 5-fold stratified CV at customer level.

#### Neural Network (GRU with MLP branch)

A bidirectional GRU processes the 13-month statement sequence, combined with an MLP branch for static features:

```
Series (13×225) → Linear+LayerNorm → BiGRU → Last hidden
                                                  ↓
                                              Concat → MLP → Sigmoid
                                                  ↑
Features (12804) → Linear+BN+LeakyReLU → MLP (3 layers)
```

- **NN Series Only**: GRU branch only, 3-fold CV, 5 epochs
- **NN Series + Features**: Full dual-branch architecture

Training adapted for Apple Silicon / CPU with reduced folds/epochs for feasibility.

![Feature Importance](output/visualizations/feature_importance.png)

### Why This Architecture?

The 1st-place solution captures two complementary signals:

1. **GBDT models** excel at tabular feature interactions — capturing non-linear relationships among the 6,400+ aggregated features.
2. **GRU models** excel at sequential patterns — learning temporal dynamics across the 13-month statement history that aggregation may obscure.
3. **The ensemble** benefits from the low correlation between tree-based and neural predictions, improving robustness beyond any single model.

## Performance

### Model Comparison

| Model | Amex Metric | ROC AUC | Avg Precision |
|-------|------------|---------|---------------|
| LGB Series OOF (baseline) | 0.702674 | 0.9395 | 0.8253 |
| LGB Manual | 0.788451 | 0.9608 | 0.8963 |
| LGB Manual + Series OOF | 0.787119 | 0.9605 | 0.8956 |
| NN GRU Only | 0.774247 | 0.9570 | 0.8860 |
| NN GRU + Features | 0.781417 | 0.9578 | 0.8902 |
| **Ensemble** | **0.790202** | **0.9612** | **0.8981** |

![Model Comparison](output/visualizations/model_comparison.png)

### Evaluation Curves

![Evaluation Curves](output/visualizations/evaluation_curves.png)

### Ensemble Weights

| Model | Weight | Contribution |
|-------|--------|-------------|
| LGB Manual | 0.30 | Gradient boosting on aggregated features |
| LGB Manual + Series OOF | 0.35 | Gradient boosting with pseudo-label features |
| NN GRU Only | 0.15 | BiGRU on raw time series |
| NN GRU + Features | 0.10 | BiGRU + static feature MLP branch |

### Comparison with Original

| | Original 1st Place | This Reproduction |
|---|---|---|
| **Metric** | 0.80977 (Private LB) | 0.790202 (CV) |
| Data | 100% (459k customers) | 30% (138k customers) |
| Models | LGB + XGBoost + CatBoost + Transformer + TabNet + GRU | 2×LGB + 2×GRU |
| Features | 7,000+ | 6,403 |
| NN Training | GPU, 5-fold × 10 epochs | CPU, 3-fold × 5 epochs |
| Seed Blending | Multiple seeds | Single seed |

The ~0.02 gap is largely attributable to reduced data volume, fewer ensemble components, and constrained NN training. Full-data training with additional models (XGBoost, CatBoost) and proper GPU NN training is expected to close most of this gap.

## Metrics Summary

![Metrics Summary](output/visualizations/metrics_summary.png)

## Getting Started

### Requirements

- Python 3.11+
- Dependencies: `pip install lightgbm pandas numpy scikit-learn torch pyarrow matplotlib tqdm`

### Data

Place the competition CSVs in `./raw/`:
- `train_data.csv`
- `train_labels.csv`

### Run

```bash
# Full pipeline (30% data sample for feasibility)
python pipeline.py --sample-rate 0.30

# Individual steps
python pipeline.py --step 1   # Denoise & Sample
python pipeline.py --step 2   # Manual Features  
python pipeline.py --step 3   # Series LGB OOF
python pipeline.py --step 4   # Feature Combine
python pipeline.py --step 5   # LGB Main Models
python pipeline.py --step 6   # NN Training (CPU)
python pipeline.py --step 7   # Ensemble & Evaluate
```

Outputs are written to `./output/` including model checkpoints, OOF predictions, and visualizations.

## Project Structure

```
├── pipeline.py              # Full 7-step training pipeline
├── config.py                # Global configuration
├── raw/                     # Competition CSVs (place here)
├── input/                   # Intermediate .feather files
└── output/
    ├── LGB_with_series_feature/
    ├── LGB_with_manual_feature/
    ├── LGB_with_manual_feature_and_series_oof/
    ├── NN_with_series_feature/
    ├── NN_with_series_and_all_feature/
    ├── ensemble_oof.csv
    └── visualizations/      # Evaluation plots
```

## References

- [1st Place Solution Code (GitHub)](https://github.com/jxzly/Kaggle-American-Express-Default-Prediction-1st-solution)
- [Kaggle Competition: AMEX Default Prediction](https://www.kaggle.com/competitions/amex-default-prediction)
- [1st Place Write-up (Kaggle Discussion #348111)](https://www.kaggle.com/competitions/amex-default-prediction/discussion/348111)


## License

This project is for educational and research purposes. Original competition data is subject to Kaggle's terms of use.
