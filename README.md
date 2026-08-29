# Customer Churn Prediction

Predicting whether a customer will churn (leave) based on their subscription, usage, and support history — a solo revision project built to practice the full data science pipeline independently after completing a guided loan-default project.

## Objective

Businesses lose revenue when customers cancel their subscriptions. This project builds a classification model that predicts, for a given customer, whether they are likely to churn (`1`) or stay (`0`), based on features like tenure, subscription tier, spending, and support activity.

## Dataset

3,020 synthetic customer records, 14 columns, including:
- Demographics: `age`, `gender`, `city`
- Account info: `signup_year`, `subscription_type`, `tenure_months`
- Usage: `monthly_spend`, `num_orders`, `support_tickets`, `discount_used`
- `payment_method`, `satisfaction_rating` (1–5)
- **Target:** `churn` (0 = stayed, 1 = left) — 45% churn rate (fairly balanced)

The raw data included realistic messiness on purpose: inconsistent text casing/typos in `city` and `payment_method` (e.g. `"Dhaka"`, `"dhaka"`, `"Dhka"`), missing values across 4 columns, and 20 duplicate rows.

## Process

1. **Data Cleaning**
   - Investigated and dropped rows with missing values (206 rows affected, partially overlapping across columns — not fully nested like the prior project)
   - Standardized messy text (`.str.lower()`, `.str.strip()`, `.replace()`) to collapse typos/casing variants into 5 correct city names and 4 correct payment methods
   - Removed 20 duplicate rows
   - Final clean shape: **2,796 rows × 14 columns**

2. **Exploratory Data Analysis**
   - `tenure_months` vs `churn`: correlation **-0.30** (weak-moderate) — newer customers churn more
   - `subscription_type` vs `churn` (groupby): Basic **53%** churn, Standard **36%**, Premium **39%** — Basic-tier customers churn far more; Premium doesn't clearly outperform Standard

3. **Feature Engineering**
   - One-hot encoded 4 categorical columns (`gender`, `city`, `subscription_type`, `payment_method`) → 15 new binary columns
   - Final feature set: **23 features**, target: `churn`

4. **Modeling**
   - 80/20 train/test split (`random_state=42`)
   - Trained and compared 3 classifiers: Logistic Regression, Decision Tree, Random Forest

## Results

| Model | Accuracy | Recall | Precision |
|---|---|---|---|
| **Logistic Regression** | 67% | **58%** | 66% |
| Decision Tree | 63% | 52% | 62% |
| Random Forest | 65% | 47% | **67%** |

**Logistic Regression performed best overall** — highest accuracy and recall, competitive precision. Notably, this is the opposite result from the loan-default project (where Random Forest won), reinforcing that no single model is universally best — model choice depends on the specific dataset.

## Key Takeaways

- Balanced targets (45% churn here vs ~26% default in the prior project) make it meaningfully easier for models to achieve higher recall
- Text cleaning bugs are easy to introduce silently (e.g. forgetting to reassign `df = df.dropna()`, or a case-mismatched column name creating a duplicate column) — always verify with `.isnull().sum()` and `.unique()` after each cleaning step, don't assume it worked
- Always test multiple models rather than assuming one algorithm is "the best" by default

## Tools Used

Python, pandas, scikit-learn (LogisticRegression, DecisionTreeClassifier, RandomForestClassifier)

