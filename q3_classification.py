import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from common import *

FIG = '../figs2/'
df = load_raw()
T = transform_rows(df)
X_all = T[BEHAVIOR].values
y_all = T['s'].values
print('pairs:', len(T), ' fraction correct: %.3f' % y_all.mean())

model_makers = {
    'Gaussian Naive Bayes': lambda: GaussianNB(),
    'kNN (k=10)': lambda: KNeighborsClassifier(n_neighbors=10),
    'Logistic regression': lambda: LogisticRegression(max_iter=1000),
}


def cv_predict(make, X, y, k=5, seed=0):
    proba = np.zeros(len(y))
    for tr, te in kfold_indices(len(y), k, seed, y):
        Xtr, Xte = normalize(X[tr], X[te])
        m = make().fit(Xtr, y[tr])
        proba[te] = m.predict_proba(Xte)[:, 1]
    return proba


rows = []
for vid, g in T.groupby('VidID'):
    X, y = g[BEHAVIOR].values, g['s'].values
    if len(g) < 50 or min(np.bincount(y, minlength=2)) < 10:
        continue
    row = dict(VidID=vid, n=len(g), base_rate=max(y.mean(), 1 - y.mean()))
    for name, make in model_makers.items():
        p = cv_predict(make, X, y)
        row[name + '_acc'] = accuracy_score(y, p >= 0.5)
        row[name + '_auc'] = roc_auc_score(y, p)
    rows.append(row)
pv = pd.DataFrame(rows)
pv.to_csv('../q3_per_video.csv', index=False)
print('\nper-video models:', len(pv), 'videos')
print('always predict majority: mean acc %.4f' % pv.base_rate.mean())
for name in model_makers:
    d = pv[name + '_acc'] - pv.base_rate
    print(f'{name:22s} mean acc {pv[name + "_acc"].mean():.4f}  mean AUC {pv[name + "_auc"].mean():.4f}  beats majority in {(d > 0).sum()}/{len(pv)} videos  AUC>0.6 in {(pv[name + "_auc"] > 0.6).sum()} videos')
print(pv.sort_values('Logistic regression_auc', ascending=False).head(5)[['VidID', 'n', 'base_rate', 'Logistic regression_auc']].round(3).to_string(index=False))

print('\npooled models, all student-video pairs, 5-fold CV')
res = [dict(model='Always predict correct', accuracy=y_all.mean(), precision=y_all.mean(), recall=1.0, f1=2 * y_all.mean() / (1 + y_all.mean()), auc=0.5)]
preds = {}
for name, make in model_makers.items():
    p = cv_predict(make, X_all, y_all)
    pred = (p >= 0.5).astype(int)
    preds[name] = pred
    res.append(dict(model=name, accuracy=accuracy_score(y_all, pred), precision=precision_score(y_all, pred), recall=recall_score(y_all, pred),
                    f1=f1_score(y_all, pred), auc=roc_auc_score(y_all, p)))
for k in [5, 25, 50, 100]:
    p = cv_predict(lambda: KNeighborsClassifier(n_neighbors=k), X_all, y_all)
    pred = (p >= 0.5).astype(int)
    res.append(dict(model=f'kNN (k={k})', accuracy=accuracy_score(y_all, pred), precision=precision_score(y_all, pred), recall=recall_score(y_all, pred),
                    f1=f1_score(y_all, pred), auc=roc_auc_score(y_all, p)))
pool = pd.DataFrame(res)
print(pool.round(4).to_string(index=False))
pool.to_csv('../q3_pooled.csv', index=False)
print('confusion matrix, logistic regression:\n', confusion_matrix(y_all, preds['Logistic regression']))

Z = normalize(X_all)
lr = LogisticRegression(max_iter=1000).fit(Z, y_all)
coef = pd.DataFrame({'coef': lr.coef_[0], 'odds_factor': np.exp(lr.coef_[0])}, index=BEHAVIOR)
print('\nlogistic regression on normalized features:')
print(coef.round(3).to_string())
coef.to_csv('../q3_coefficients.csv')

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].scatter(pv.base_rate, pv['Logistic regression_acc'], s=pv.n / 15, alpha=.6)
ax[0].plot([.4, 1], [.4, 1], 'k--')
ax[0].set(xlabel='accuracy of always predicting the majority answer', ylabel='logistic regression accuracy', title='Per-video models vs. baseline\n(marker size = # students)')
ax[1].hist(pv['Logistic regression_auc'], bins=20, color='C1', edgecolor='k')
ax[1].axvline(.5, c='k', ls='--')
ax[1].set(xlabel='AUROC (logistic regression, 5-fold CV)', ylabel='# videos', title='AUROC across videos')
plt.tight_layout()
plt.savefig(FIG + 'q3_per_video.png', dpi=160)
plt.close()
