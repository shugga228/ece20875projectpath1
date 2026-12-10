from itertools import combinations_with_replacement
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from common import *

FIG = '../figs2/'
df = load_raw()
st = student_table(df, 5)
X = st[BEHAVIOR].values
y = st['avg_score'].values
print('students:', len(st), 'mean score %.3f std %.3f' % (y.mean(), y.std()))
print(st[BEHAVIOR + ['avg_score']].corr()['avg_score'].round(3).to_string())


def poly(Z, degree):
    cols = [np.ones(len(Z))]
    for d in range(1, degree + 1):
        for combo in combinations_with_replacement(range(Z.shape[1]), d):
            cols.append(np.prod(Z[:, combo], axis=1))
    return np.column_stack(cols[1:])


def build(Xtr, Xte, degree, k_clusters):
    Ztr, Zte = normalize(Xtr, Xte)
    Ptr, Pte = poly(Ztr, degree), poly(Zte, degree)
    if k_clusters:
        km = KMeans(k_clusters, n_init=20, random_state=0).fit(Ztr)
        Ptr = np.hstack([Ptr, np.eye(k_clusters)[km.labels_]])
        Pte = np.hstack([Pte, np.eye(k_clusters)[km.predict(Zte)]])
    return Ptr, Pte


def make_model(lam):
    return LinearRegression() if lam == 0 else Ridge(alpha=lam)


lambdas = [0, 0.1, 1, 10, 100, 1000]
rows = []
for degree in [1, 2, 3]:
    for k_clusters in [0, 3]:
        for lam in lambdas:
            res = []
            for tr, te in kfold_indices(len(X), 5):
                Ptr, Pte = build(X[tr], X[te], degree, k_clusters)
                m = make_model(lam).fit(Ptr, y[tr])
                res.append([mean_squared_error(y[tr], m.predict(Ptr)), mean_squared_error(y[te], m.predict(Pte)),
                            r2_score(y[tr], m.predict(Ptr)), r2_score(y[te], m.predict(Pte))])
            r = np.mean(res, axis=0)
            rows.append(dict(degree=degree, clusters='yes (k=3)' if k_clusters else 'no', lam=lam,
                             train_MSE=r[0], test_MSE=r[1], train_R2=r[2], test_R2=r[3]))
res = pd.DataFrame(rows)
res.to_csv('../q2_results.csv', index=False)
print('baseline (predict the mean) MSE: %.4f' % y.var())
print(res.round(4).to_string(index=False))

best = res.loc[res.groupby(['degree', 'clusters']).test_MSE.idxmin()].reset_index(drop=True)
print('\nbest lambda per setting (lowest CV test MSE):')
print(best.round(4).to_string(index=False))
best.to_csv('../q2_best.csv', index=False)

fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for a, degree in zip(ax, [1, 2, 3]):
    for clusters, ls in [('no', '-'), ('yes (k=3)', '--')]:
        s = res[(res.degree == degree) & (res.clusters == clusters)]
        a.plot(range(len(lambdas)), s.train_MSE, 'o' + ls, c='C0', label=f'train, clusters: {clusters}')
        a.plot(range(len(lambdas)), s.test_MSE, 's' + ls, c='C1', label=f'test, clusters: {clusters}')
    a.set_xticks(range(len(lambdas)))
    a.set_xticklabels([str(l) for l in lambdas])
    a.set(title=f'polynomial degree {degree}', xlabel='lambda')
ax[0].set_ylabel('MSE (5-fold CV)')
ax[0].legend(fontsize=6)
plt.tight_layout()
plt.savefig(FIG + 'q2_mse.png', dpi=160)
plt.close()
