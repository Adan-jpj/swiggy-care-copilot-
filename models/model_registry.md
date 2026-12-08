# Model registry

| Version | File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---:|---:|---|
| v1 | `model_v1.pkl` | `data/processed/orders_model.csv` | Untuned XGBoost baseline | n_estimators=20, max_depth=3, learning_rate=0.04, subsample=0.85, colsample_bytree=0.85 | 0.7900 | 0.1720 | 2026-12-08 |
| v2 | `model_v2.pkl` | `data/processed/orders_model.csv` | Tuned XGBoost champion | {'model__subsample': 0.7, 'model__n_estimators': 30, 'model__max_depth': 2, 'model__learning_rate': 0.07, 'model__colsample_bytree': 0.7} | 0.7943 | 0.4246 | 2026-12-08 |

Both artifacts are joblib dictionaries containing a fitted preprocessing/model pipeline and its ordered feature list. The v1 F1 is measured at the default 0.50 threshold; v2 F1 is measured at `RISK_THRESHOLD=0.20`. `src.predict.load_model("v1")` and `load_model("v2")` load the corresponding artifact.
