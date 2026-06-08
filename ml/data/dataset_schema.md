# Customer Churn Dataset Schema

Synthetic dataset for customer churn classification. Generated locally with a fixed random seed for reproducibility.

## Columns

| Column | Type | Description |
|--------|------|-------------|
| `customer_id` | string | Unique customer identifier (e.g. `CUST-00001`) |
| `tenure_months` | int | Months the customer has been subscribed (1–72) |
| `monthly_charges` | float | Monthly bill amount in USD |
| `total_charges` | float | Cumulative charges over tenure |
| `contract_type` | categorical | `Month-to-month`, `One year`, or `Two year` |
| `payment_method` | categorical | Payment method used |
| `internet_service` | categorical | `DSL`, `Fiber optic`, or `None` |
| `support_tickets` | int | Number of support tickets filed (0–9) |
| `late_payments` | int | Number of late payments (0–5) |
| `usage_gb` | float | Monthly data usage in GB |
| `churn` | int (0/1) | Target: 1 = churned, 0 = retained |

## Generation

- **Rows:** 5,000 (default)
- **Seed:** 42
- **Script:** `ml/data/generate_data.py`

Churn probability is influenced by contract type, monthly charges, late payments, support tickets, and tenure.
