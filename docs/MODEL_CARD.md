# Model Card — Customer Churn Classifier

## Model Details

- **Model type:** Best of Logistic Regression, Random Forest, or HistGradientBoosting (selected by F1)
- **Framework:** scikit-learn
- **Version:** 1.0.0
- **Task:** Binary classification (churn vs. no churn)

## Intended Use

This model predicts whether a telecom customer is likely to churn based on account and usage features. It is designed for:

- MLOps portfolio demonstration
- Local experiment tracking and serving practice
- Interview discussions about ML deployment pipelines

**Not intended for** production customer retention decisions without further validation, bias analysis, and business review.

## Training Data

- **Source:** Synthetic dataset generated locally (`ml/data/generate_data.py`)
- **Size:** 5,000 rows (default)
- **Split:** 80% train / 20% test, stratified
- **Seed:** 42 (deterministic)

### Features

| Feature | Description |
|---------|-------------|
| tenure_months | Months subscribed |
| monthly_charges | Monthly bill (USD) |
| total_charges | Cumulative charges |
| contract_type | Month-to-month, One year, Two year |
| payment_method | Payment method category |
| internet_service | DSL, Fiber optic, None |
| support_tickets | Count of support tickets |
| late_payments | Count of late payments |
| usage_gb | Monthly data usage |

### Target

- `churn`: 1 = customer churned, 0 = retained

## Metrics

Typical performance on the held-out test set (varies by model selection):

| Metric | Description |
|--------|-------------|
| Accuracy | Overall correct predictions |
| Precision | Of predicted churners, how many actually churned |
| Recall | Of actual churners, how many were caught |
| F1 | Harmonic mean of precision and recall |
| ROC-AUC | Area under the ROC curve |

See `GET /model/metrics` or MLflow UI for the exact values from your training run.

## Limitations

- **Synthetic data** — patterns are simulated, not derived from real customer behavior
- **No drift detection** — monitoring endpoints summarize logs but do not alert on distribution shift
- **Single model version** — no A/B testing or canary deployment
- **Local only** — no authentication, rate limiting, or horizontal scaling
- **Class imbalance** — churn rate is artificially influenced by feature rules

## Ethical Considerations

- Churn models in production can affect pricing, service quality, or retention offers unequally across customer segments
- Contract type and payment method may correlate with socioeconomic factors — fairness analysis would be required before real deployment
- Automated churn prediction should be paired with human review and transparent customer communication

## Disclaimer

This project is a **learning and portfolio artifact**. It is not production-ready and should not be used to make real business decisions about customers.
