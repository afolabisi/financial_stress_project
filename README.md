# Financial Liquidity Stress Prediction (End-to-End Machine Learning Solution)

## 1. Executive Summary & Problem Statement
Mobile money and telecom platforms generate rich longitudinal records of customer cash inflows, outflows, bill payments, and wallet balances. Detecting early signs of short-term cash shortfalls enables providers to intervene proactively—offering micro-overdrafts, flexible utility payment plans, or personalized financial alerts—before customers experience acute liquidity crunch, default, or churn.

This project implements an end-to-end supervised machine learning pipeline to predict **`liquidity_stress_next_30d`** (whether a user will experience financial liquidity stress in the upcoming 30 days) using **6 months (`m1`–`m6`)** of longitudinal behavioral and transactional data across **40,000 training customers** and an unseen test cohort.

---

## 2. Dataset Architecture
The raw dataset spans **183 columns** across four functional groups:
* **Identifier & Target:** `ID` (unique customer key) and `liquidity_stress_next_30d` (`0` = No Stress, `1` = Liquidity Stress).
* **Static Profile & Demographics (8 features):** `arpu` (Average Revenue Per User), `age`, `gender`, `region`, `smartphone`, `segment` (`HVC`, `MVC`, `LVC`), `earning_pattern` (Weekly, Monthly, Irregular), and `x_90_d_activity_rate`.
* **Monthly Transactional Pillars (7 pillars $\times$ 6 months $\times$ 4 metrics = 168 features):**
  * **Inflow Channels:** `deposit` (agent cash-in), `received` (P2P incoming), `transfer_from_bank` (bank-to-wallet).
  * **Outflow Channels:** `withdraw` (agent cash-out), `mm_send` (P2P outgoing), `paybill` (utility/bill payments), `merchantpay` (retail POS spending).
  * **Metrics per Pillar:** `volume`, `total_value`, `highest_amount`, and unique counterparty counts (`companies`, `merchants`, `banks`, `recipients`, `senders`, `agents`).
* **Liquidity Snapshots (6 features):** `m1_daily_avg_bal` through `m6_daily_avg_bal` (`m1` = oldest month, `m6` = most recent month).

---

## 3. End-to-End Machine Learning Workflow

### Step 1: Data Cleaning & Anti-Leakage Preprocessing
All preprocessing transformations were engineered using a strict **fit-on-train, transform-on-both** protocol to prevent data leakage and preserve 100% of test set `ID`s:
* **Deduplication & Target Integrity:** Removed duplicate records/IDs and missing target entries strictly in `train_raw`, casting `liquidity_stress_next_30d` to binary integer format.
* **Categorical Standardization:** Normalized whitespace and null strings, mapped `smartphone` ownership to binary (`1`/`0`), and imputed missing demographic labels (`gender`, `region`, `segment`, `earning_pattern`) as `"Unknown"`.
* **Numeric Profile Imputation & Sanity Checks:** Created binary missingness indicator flags (`<col>_is_missing`), sanitized unrealistic age entries (`< 18` or `> 100`), clipped negative activity rates, and imputed missing values using **`segment`-level medians** learned strictly from the training set.
* **Structural Zero Imputation:** Imputed `NaN` values across all 168 monthly transactional features with `0` (reflecting months with zero transactions rather than missing records) and enforced cross-field consistency (zeroing `total_value`, `highest_amount`, and counterparty counts whenever `volume == 0`).
* **Serialization:** Exported verified, zero-null datasets to Apache Parquet (`train_clean.parquet` and `test_clean.parquet`).

### Step 2: Exploratory Data Analysis (EDA) & Key Insights
Visual and statistical exploration across `train_clean` uncovered four foundational insights:
1. **Moderate Class Imbalance (85% vs. 15%):** Out of 40,000 training users, **34,000 (85.0%)** did not experience stress while **6,000 (15.0%)** experienced liquidity stress—a ~5.7:1 ratio requiring stratified splits, class weighting, and **PR-AUC / ROC-AUC** evaluation rather than raw accuracy.
2. **Customer Segment Drives Baseline Risk:** **High-Value Customers (HVC)** exhibited the highest liquidity stress rate at **19.0%**, followed by **Low-Value Customers (LVC)** at **17.2%**, whereas **Medium-Value Customers (MVC)** showed the lowest stress rate at **12.6%**. Static attributes like `gender` (`15.3%` vs. `14.8%`) and `smartphone` ownership (`15.0%` vs. `15.0%`) showed virtually no standalone variance.
3. **Balance Volatility Over Static Activity:** Stressed users maintained a lower early median balance (~3,500–3,700 in `m1`–`m3`) followed by a sharp expansion in interquartile spread (up to ~14,000 in `m4`–`m6`), indicating **high cash-flow volatility and irregular spikes** rather than steady liquidity reserves. Meanwhile, median `x_90_d_activity_rate` (~0.51–0.52) was nearly identical across both classes.
4. **Zero Covariate Shift (Train vs. Test Drift Check):** Kernel density comparisons across `arpu`, `age`, `x_90_d_activity_rate`, and `m6_daily_avg_bal` confirmed near-identical overlapping distributions between `train_clean` and `test_clean`.

### Step 3: Domain-Specific Feature Engineering
To surface latent cash-burn and behavioral distress dynamics across `m1`–`m6`, row-level intra-customer features were constructed:
* **Monthly Cash Flow & Burn (`m1`–`m6`):** Consolidated monthly total inflows, total outflows, net cash flow ($\text{Inflow}_m - \text{Outflow}_m$), inflow-to-outflow coverage ratios, and net burn relative to daily average balance.
* **Liquidity Trajectory & Runway:** Computed 6-month and 3-month balance statistics (mean, std, min, max, coefficient of variation), short-term depletion deltas (`m5` $\rightarrow$ `m6`, `m3` $\rightarrow$ `m6`), OLS linear balance trend slopes (`bal_6m_slope`), liquidity runway ($\frac{\text{DailyAvgBal}}{\text{TotalOutflow} + 1}$), and counts of deficit/near-zero balance months.
* **Behavioral Distress Signals:** Engineered cash-out dependency ratios ($\frac{\text{Withdrawals}}{\text{Inflows}}$), average transaction ticket sizes and `m6` ticket-size shrinkage vs. `m1`–`m5` historical baselines, utility bill (`paybill`) drop-off ratios, P2P net support reliance, and `m6` counterparty diversity.
* **Leak-Free Categorical Encoding:** Applied training-set frequency encoding alongside aligned one-hot encoding across categorical attributes.

### Step 4: Model Development & Evaluation
Four distinct model families were trained on a stratified 80/20 validation split (`32,000` train / `8,000` validation) with class-imbalance weighting (`class_weight='balanced'` / `scale_pos_weight = 5.67`):

| Rank | Model | Balanced Accuracy | ROC-AUC | PR-AUC (Primary) | Macro F1 | Key Takeaway |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | **LightGBM** | **0.7826** | **0.8933** | **0.6546** | 0.7588 | Top overall ranking power (`ROC-AUC` & `PR-AUC`); strong recall (`0.66`) on stressed users. |
| **2** | **XGBoost** | 0.7719 | 0.8905 | 0.6461 | **0.7656** | Neck-and-neck runner-up; tighter false-positive control (`Precision: 0.59`) via L1/L2 regularization. |
| **3** | **Random Forest** | 0.6550 | 0.8570 | 0.5713 | 0.6896 | Major jump (+0.1344 PR-AUC) over linear baseline; high precision (`0.66`) but conservative recall (`0.34`) at default `0.50` cutoff. |
| **4** | **Logistic Regression** | 0.7250 | 0.8042 | 0.4369 | 0.6398 | Fast, interpretable linear baseline; high recall (`0.70`) offset by high false positives (`Precision: 0.33`). |

**Key Modeling Conclusion:** Gradient boosted decision trees (**LightGBM** and **XGBoost**) substantially outperform both linear and bagged-tree baselines, achieving ~**0.89+ ROC-AUC** and ~**0.65 PR-AUC** on the imbalanced 15% target class.

---

## 4. Actionable Business Recommendations

### For Product & Credit Risk Teams
1. **Deploy Tiered Early-Warning Interventions:** Use LightGBM/XGBoost predicted risk probabilities to trigger automated interventions 15–30 days before acute balance depletion:
   * **High Risk ($p \ge 0.65$):** Offer pre-approved, small-ticket **micro-overdrafts** or short-term liquidity advances capped dynamically by historical `m1`–`m6` inflows.
   * **Moderate Risk ($0.40 \le p < 0.65$):** Send proactive cash-flow nudges, bill-due reminders, or temporary fee waivers on essential `paybill` utilities.
2. **Tailor Products by Customer Segment (`HVC` vs. `LVC`):**
   * **High-Value Customers (19.0% stress rate):** Experience liquidity crunch driven by high-volume cash churn and large outflows—offer **merchant/working-capital credit lines** and flexible repayment schedules.
   * **Low-Value Customers (17.2% stress rate):** Experience thin buffers and immediate agent cash-outs—offer **micro-savings auto-roundups** and low-fee P2P/utility bundles.

### For Data Science & Engineering Teams
3. **Optimize Decision Thresholds to Business Cost:** Replace the default `0.50` classification cutoff with a business-calibrated threshold derived from the Precision-Recall curve (e.g., targeting $\ge 70\%$ recall for low-cost digital nudges vs. $\ge 65\%$ precision for capital-intensive credit offers).
4. **Productionize Behavioral Velocity Pipelines:** Prioritize real-time computation of `m6` liquidity runway, 3-month balance drawdown, cash-out dependency, and `paybill` drop-off features in the production feature store, as longitudinal velocity signals carry substantially higher predictive power than static demographics.
5. **Model Ensembling & Monitoring:** Blend out-of-fold probability predictions from **LightGBM + XGBoost** for marginal AUC gains, and monitor monthly covariate drift (PSI/KDE checks) across `arpu` and daily average balances to trigger retraining if macroeconomic conditions shift.

---

## 5. Project Structure & Deliverables
```text
├── 1_financial_stress_project.ipynb   # End-to-end Jupyter Notebook (Cleaning, EDA, FE, Modeling, Evaluation)
├── notebook               
├── Html_folder
├── Visuals
└── README.md                          
```
