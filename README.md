# Airline loyalty churn
Predict 2018 cancellation or zero flights from 2017 behaviour. This extension of the hackathon dashboard compares two models and separates historical analysis from speculative campaign economics.

## Findings
Of 16,737 unique members, 11,622 were active in 2017, enrolled by year end, had no earlier cancellation and had a complete unambiguous monthly panel. Records with duplicated member-month keys were excluded. This can bias the cohort. A stratified split reserved 2,325 members for evaluation. Only 3.91% churned.

| Model | ROC AUC | PR AUC | Recall | F1 |
|---|---:|---:|---:|---:|
| Random Forest | .676 | .108 | .385 | .212 |
| XGBoost | .698 | .148 | .429 | .211 |

Thresholds maximise F1 on out-of-fold predictions from four training folds. XGBoost missed every positive at 0.50. At 0.07 recall improved, but F1 remains low. This retrospective comparison needs validation on another year. See evaluation.json for full metrics and mean absolute SHAP contributions.

## Reproduce locally
Use Python 3.12. Place Customer_Loyalty_History.csv and Customer_Flight_Activity.csv alongside pipeline.py using the original column headings. No customer data or serialised models are distributed.

    python -m pip install -r requirements.txt
    python -m unittest
    python pipeline.py
    streamlit run app.py --server.address localhost

Ten forecasting inputs exclude demographics, CLV, card status and 2018 activity. The local dashboard uses holdout forest scores only. Tier cutoffs are descriptive and independent of the validation threshold. Its four K-Means groups include CLV and profile variables for retrospective descriptions. Scores are uncalibrated.

The top-decile scenario charges 25 units per contact and varies the recoverable fraction of churned CLV. CLV is an exposure proxy. Only a randomised campaign can measure incremental retention. Dashboard actions are hypothetical. Keep local exports private.
