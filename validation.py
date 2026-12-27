"""Evaluate on unseen members. Only aggregates leave the pipeline."""
import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_recall_curve,
                             auc, recall_score, f1_score)


def metrics(y, p, threshold=.5):
    precision, recall, _ = precision_recall_curve(y, p)
    return dict(roc_auc=roc_auc_score(y, p), average_precision=average_precision_score(y, p),
                pr_auc=auc(recall, precision), recall=recall_score(y, p >= threshold),
                f1=f1_score(y, p >= threshold))


def scenario(y, scores, clv, cost=25, recovery=.05):
    """What if outreach recovers a fraction of CLV for actual churners?"""
    if cost < 0 or not 0 <= recovery <= 1:
        raise ValueError("Invalid scenario")
    idx = np.argsort(-np.asarray(scores), kind="stable")[:max(1, len(y)//10)]
    exposure = float(np.dot(np.asarray(y)[idx], np.asarray(clv)[idx]))
    return dict(contacts=len(idx), cost=len(idx)*cost, churned_clv=exposure,
                assumed_recovery=recovery, hypothetical_net=exposure*recovery-len(idx)*cost)


def evaluate(rf, train, labels, test, y, clv, names):
    import shap
    from xgboost import XGBClassifier
    from sklearn.model_selection import cross_val_predict
    xgb = XGBClassifier(max_depth=3, n_estimators=100, learning_rate=.05, random_state=42,
                        n_jobs=1).fit(train, labels)
    report = dict(train=len(train), test=len(y), prevalence=float(y.mean()))
    for key, model in [('forest', rf), ('xgboost', xgb)]:
        p = model.predict_proba(test)[:, 1]
        oof = cross_val_predict(model, train, labels, cv=4, method='predict_proba')[:, 1]
        threshold = max(np.arange(.01, 1, .01), key=lambda t: f1_score(labels, oof >= t))
        report[key] = dict(metrics(y,p,threshold), threshold=threshold,
                           default_f1=f1_score(y,p >= .5), default_recall=recall_score(y,p >= .5), scenarios=[scenario(y,p,clv,recovery=r)
                                                  for r in (0, .01, .05)])
    impacts = shap.TreeExplainer(xgb).shap_values(test)
    report['xgb_mean_absolute_shap_log_odds'] = dict(zip(names, np.abs(impacts).mean(0).tolist()))
    return report
