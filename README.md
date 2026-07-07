# Fraud Detection Dashboard

An end-to-end machine learning system that analyzes financial transactions, assigns fraud risk scores, explains suspicious activity, and presents results through an interactive dashboard.

## Dataset

[PaySim synthetic financial dataset](https://www.kaggle.com/datasets/mtalaltariq/paysim-data) (Kaggle) — a simulator-generated dataset modeling mobile money transactions, including a small percentage of fraudulent transfers and cash-outs.

## Approach

- **Exploratory Data Analysis** — examined fraud distribution, transaction types, amount distributions, balance patterns, merchant vs. customer destinations, and time-based trends
- **Feature Engineering** — created balance-consistency features (`errorBalanceOrig`, `errorBalanceDest`), full account-drain detection, merchant destination flags, amount-to-balance ratio, and cyclical hour-of-day features
- **Modeling** — trained a class-weighted Random Forest classifier to handle severe class imbalance (~0.13% fraud rate)
- **Explainability** — used SHAP (SHapley Additive exPlanations) to interpret both global feature importance and individual transaction-level predictions
- **Dashboard** — built an interactive Streamlit app for exploring transactions, viewing risk scores, and inspecting per-transaction SHAP explanations

## Results

- ROC-AUC: 0.999
- Fraud recall: 99.76%
- Fraud precision: 100%

*Note: PaySim fraud is generated via a largely deterministic simulator pattern (transfer followed by full account drain), which makes fraud more cleanly separable than in real-world data. Performance here should be read as a strong proof of concept rather than an expectation of real-world generalization.*

## Run it locally

```bash
pip install -r requirements.txt
streamlit run streamlit/app.py
```

Before running, generate the required model/data files from the notebooks (`model.pkl`, `X_test.csv`, `y_test.csv`) and place them in the `streamlit/` folder.

## Project structure
├── notebooks/          # EDA, feature engineering, and model development
├── streamlit/           # Streamlit dashboard app
├── requirements.txt
├── LICENSE
└── README.md

## Usage of AI

AI (Claude, Anthropic) was used throughout this project as a learning and development aid, including:
- Explaining statistical and machine learning concepts (e.g., class imbalance, SHAP values, stratified sampling)
- Reviewing and debugging code (EDA plots, feature engineering, model evaluation)
- Assisting with Streamlit dashboard scaffolding
- Providing guidance on Git/GitHub workflow and repository setup

All analysis, modeling decisions, and interpretation of results were reviewed and directed by the project author.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
