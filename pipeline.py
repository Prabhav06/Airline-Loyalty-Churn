"""
Airline Loyalty Program - Full Analytics Pipeline
Run this FIRST to generate model outputs used by the Streamlit app.
Usage: python pipeline.py
"""

import pandas as pd
import numpy as np
import pickle
import json
from validation import evaluate
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import roc_auc_score, classification_report

# ── CONFIG ────────────────────────────────────────────────────────────────────
DATA_DIR = "."          # Folder where your CSVs are
OUTPUT_DIR = "outputs"  # Where model outputs go
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── 1. LOAD DATA ──────────────────────────────────────────────────────────────
print("Loading data...")
lh = pd.read_csv(os.path.join(DATA_DIR, "Customer_Loyalty_History.csv"))
fa = pd.read_csv(os.path.join(DATA_DIR, "Customer_Flight_Activity.csv"))

# ── 2. FEATURE ENGINEERING ────────────────────────────────────────────────────
print("Engineering features...")
# One observation per member-month. Exclude ambiguous histories instead of summing duplicates.
keys = ['Loyalty Number','Year','Month']
ambiguous = fa.loc[fa.duplicated(keys, keep=False), 'Loyalty Number'].unique()
fa = fa[~fa['Loyalty Number'].isin(ambiguous)]
fa = fa[fa['Year'].isin([2017,2018])]
fa = fa[fa.groupby('Loyalty Number')['Month'].transform('size') == 24]
yearly = fa.groupby(['Loyalty Number', 'Year']).agg(
    flights=('Total Flights', 'sum'),
    distance=('Distance', 'sum'),
    pts_acc=('Points Accumulated', 'sum'),
    pts_red=('Points Redeemed', 'sum'),
    active_months=('Total Flights', lambda x: (x > 0).sum()),
    max_month_flights=('Total Flights', 'max')
).reset_index()

y2017 = yearly[yearly['Year'] == 2017].set_index('Loyalty Number')
y2018 = yearly[yearly['Year'] == 2018].set_index('Loyalty Number')

# Join 2017 features with 2018 outcomes
features = y2017.copy()
features = features.join(y2018, rsuffix='_2018')

# Join demographics
demo_cols = ['Gender', 'Education', 'Salary', 'Marital Status',
             'Loyalty Card', 'CLV', 'Enrollment Year',
             'Cancellation Year', 'Cancellation Month', 'Province', 'City']
features = features.join(lh.set_index('Loyalty Number')[demo_cols])

features = features[(features['Enrollment Year'] <= 2017) &
                    (features['Cancellation Year'].fillna(9999) > 2017) &
                    (features['flights'] > 0)].copy()
# ── 3. CHURN DEFINITION ───────────────────────────────────────────────────────
# Churn = formally cancelled in 2018 OR was active in 2017 but had 0 flights in 2018
# Rationale: captures both explicit and behavioral disengagement
features['formally_cancelled'] = (features['Cancellation Year'] == 2018).astype(int)
features['behaviorally_inactive'] = (
    (features['flights'] > 0) &
    (features['flights_2018'].fillna(0) == 0)
).astype(int)
features['churn'] = ((features['formally_cancelled'] == 1) | (features['behaviorally_inactive'] == 1)).astype(int)

# ── 4. DERIVED FEATURES ───────────────────────────────────────────────────────
features['pts_redemption_rate'] = features['pts_red'] / (features['pts_acc'] + 1)
features['avg_flights_per_month'] = features['flights'] / 12
features['avg_distance_per_flight'] = features['distance'] / (features['flights'] + 1)
features['tenure_years'] = 2017 - features['Enrollment Year']
# Encode categoricals
features['card_rank'] = features['Loyalty Card'].map({'Star': 0, 'Nova': 1, 'Aurora': 2})
features['edu_rank'] = features['Education'].map({
    'High School or Below': 0, 'College': 1,
    'Bachelor': 2, 'Master': 3, 'Doctor': 4
})
features['gender_bin'] = (features['Gender'] == 'Female').astype(int)
features['married_bin'] = (features['Marital Status'] == 'Married').astype(int)
features['salary_filled'] = features['Salary'].fillna(features['Salary'].median())

# ── 5. CHURN MODEL ────────────────────────────────────────────────────────────
print("Training churn model...")
MODEL_FEATURES = [
    'flights', 'distance', 'pts_acc', 'pts_red', 'active_months',
    'pts_redemption_rate', 'avg_flights_per_month', 'avg_distance_per_flight',
    'tenure_years', 'max_month_flights'
]

df_model = features[MODEL_FEATURES + ['churn']].dropna(subset=MODEL_FEATURES)
X = df_model[MODEL_FEATURES]
y = df_model['churn']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

rf = RandomForestClassifier(
    n_estimators=200, class_weight='balanced',
    random_state=42, n_jobs=-1, max_depth=8
)
rf.fit(X_train_s, y_train)

y_prob = rf.predict_proba(X_test_s)[:, 1]
y_pred = rf.predict(X_test_s)
auc = roc_auc_score(y_test, y_prob)

print(f"\n✅ Churn Model ROC-AUC: {auc:.3f}")
print(classification_report(y_test, y_pred))

report = evaluate(rf, X_train_s, y_train, X_test_s, y_test, features.loc[X_test.index,'CLV'], MODEL_FEATURES)
with open('evaluation.json', 'w') as f:
    json.dump(report, f, indent=2, allow_nan=False)

# Restrict dashboard to independent predictions. CLV is descriptive only.
features_clean = features.loc[X_test.index, MODEL_FEATURES + ['churn','CLV','card_rank','salary_filled']].copy()
features_clean['churn_prob'] = y_prob

# Risk buckets
features_clean['risk_tier'] = pd.cut(
    features_clean['churn_prob'],
    include_lowest=True, bins=[0, 0.2, 0.4, 0.65, 1.0],
    labels=['Low Risk', 'Medium Risk', 'High Risk', 'Critical']
)

# ── 6. SEGMENTATION ───────────────────────────────────────────────────────────
print("Running segmentation...")
SEG_FEATURES = ['flights', 'active_months', 'pts_redemption_rate',
                'CLV', 'card_rank', 'tenure_years', 'salary_filled']

df_seg = features_clean[SEG_FEATURES].copy()
seg_scaler = StandardScaler()
seg_scaled = seg_scaler.fit_transform(df_seg)

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
features_clean['segment_id'] = kmeans.fit_predict(seg_scaled)

# Name segments based on profiles
seg_profiles = features_clean.groupby('segment_id')[SEG_FEATURES + ['churn', 'churn_prob']].mean()

# Label segments meaningfully (you may need to reorder based on your output)
# Inspect and assign names
seg_means = features_clean.groupby('segment_id')[['flights', 'CLV', 'churn_prob', 'pts_redemption_rate']].mean()
print("\nSegment profiles:")
print(seg_means.round(3))

# Auto-assign names based on CLV and flight activity
def name_segment(row):
    if row['CLV'] > seg_means['CLV'].median() and row['flights'] > seg_means['flights'].median():
        return 'Champions'
    elif row['CLV'] > seg_means['CLV'].median() and row['flights'] <= seg_means['flights'].median():
        return 'High-Value Sleepers'
    elif row['flights'] > seg_means['flights'].median():
        return 'Active Budget Flyers'
    else:
        return 'At-Risk Inactives'

features_clean['segment_name'] = features_clean.apply(
    lambda r: name_segment(seg_means.loc[r['segment_id']]), axis=1
)

# ── 7. BUILD MASTER OUTPUT TABLE ──────────────────────────────────────────────
print("Building master output table...")

# Rejoin demographics for display
master = features_clean.join(
    lh.set_index('Loyalty Number')[
        ['Gender', 'Education', 'Marital Status', 'Loyalty Card',
         'Province', 'City', 'Enrollment Year', 'Enrollment Month',
         'Cancellation Year', 'Cancellation Month']
    ]
)

# Round probabilities
master['churn_prob_pct'] = (master['churn_prob'] * 100).round(1)

# Save outputs
master.to_csv(os.path.join(OUTPUT_DIR, "master_output.csv"))
print(f"✅ Saved master_output.csv ({len(master)} members)")

# Segment summary
seg_summary = master.groupby('segment_name').agg(
    member_count=('churn', 'count'),
    avg_flights=('flights', 'mean'),
    avg_clv=('CLV', 'mean'),
    avg_churn_prob=('churn_prob', 'mean'),
    churn_rate=('churn', 'mean'),
    avg_salary=('salary_filled', 'mean'),
    avg_tenure=('tenure_years', 'mean'),
    avg_pts_redemption=('pts_redemption_rate', 'mean')
).round(2)
seg_summary.to_csv(os.path.join(OUTPUT_DIR, "segment_summary.csv"))
print("✅ Saved segment_summary.csv")

# Feature importances
feat_imp = pd.Series(rf.feature_importances_, index=MODEL_FEATURES).sort_values(ascending=False)
feat_imp.to_csv(os.path.join(OUTPUT_DIR, "feature_importance.csv"))
print("✅ Saved feature_importance.csv")

# Save model
with open(os.path.join(OUTPUT_DIR, "model.pkl"), 'wb') as f:
    pickle.dump({'model': rf, 'scaler': scaler, 'features': MODEL_FEATURES, 'auc': auc}, f)
print("✅ Saved model.pkl")

print(f"\n🎉 Pipeline complete! ROC-AUC = {auc:.3f}")
print(f"Churn rate: {master['churn'].mean()*100:.1f}%")
print(f"\nSegment distribution:")
print(master['segment_name'].value_counts())
print(f"\nRisk distribution:")
print(master['risk_tier'].value_counts())
