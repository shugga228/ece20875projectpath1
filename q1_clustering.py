import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from common import *

FIG = '../figs2/'
df = load_raw()
st = student_table(df, 5)
print('students with >= 5 videos:', len(st))
X = normalize(st[BEHAVIOR].values)

rows = []
for k in range(1, 11):
    km = KMeans(n_clusters=k, n_init=20, random_state=0).fit(X)
    cv_km, cv_gmm = [], []
    for tr, te in kfold_indices(len(X), 5):
        kmf = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X[tr])
        cv_km.append(-kmf.score(X[te]) / len(te))
        gm = GaussianMixture(k, n_init=3, random_state=0).fit(X[tr])
        cv_gmm.append(gm.score(X[te]))
    rows.append(dict(k=k, inertia=km.inertia_, avg_dist_train=km.inertia_ / len(X), avg_dist_test=np.mean(cv_km), gmm_test_loglik=np.mean(cv_gmm)))
sel = pd.DataFrame(rows)
print(sel.round(3).to_string(index=False))
sel.to_csv('../q1_k_selection.csv', index=False)

fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].plot(sel.k, sel.avg_dist_train, 'o-', label='training data')
ax[0].plot(sel.k, sel.avg_dist_test, 's--', label='held-out (5-fold CV)')
ax[0].set(xlabel='k (number of clusters)', ylabel='avg squared distance to centroid', title='K-means elbow plot')
ax[0].legend()
ax[1].plot(sel.k, sel.gmm_test_loglik, 'o-', c='C2')
ax[1].set(xlabel='k (number of Gaussians)', ylabel='held-out log-likelihood per student', title='GMM, 5-fold CV')
plt.tight_layout()
plt.savefig(FIG + 'q1_k_selection.png', dpi=160)
plt.close()

K = int(sys.argv[1]) if len(sys.argv) > 1 else 3
km = KMeans(n_clusters=K, n_init=50, random_state=0).fit(X)
st['cluster'] = km.labels_

raw = df[df.userID.isin(st.index)].copy()
raw['cluster'] = raw.userID.map(st['cluster'])
raw['fracComp'] = raw.fracComp.clip(0, 1)
prof = raw.groupby('cluster')[BEHAVIOR].median()
prof['n_students'] = st.groupby('cluster').size()
prof['avg_score(mean)'] = st.groupby('cluster')['avg_score'].mean()
print(prof.round(3).to_string())
prof.to_csv('../q1_cluster_profile.csv')

cent = pd.DataFrame(km.cluster_centers_, columns=BEHAVIOR)
fig, ax = plt.subplots(figsize=(7.5, 3.2))
im = ax.imshow(cent.values, cmap='RdBu_r', vmin=-2.5, vmax=2.5, aspect='auto')
ax.set_xticks(range(len(BEHAVIOR)))
ax.set_xticklabels(BEHAVIOR, rotation=30, ha='right')
ax.set_yticks(range(K))
ax.set_yticklabels([f'C{c} (n={n})' for c, n in enumerate(np.bincount(km.labels_))])
for i in range(K):
    for j in range(len(BEHAVIOR)):
        ax.text(j, i, f'{cent.values[i, j]:.1f}', ha='center', va='center', fontsize=8)
plt.colorbar(im, label='z-score')
ax.set_title('Cluster centroids (normalized features)')
plt.tight_layout()
plt.savefig(FIG + 'q1_centroids.png', dpi=160)
plt.close()

gp = st.groupby('cluster')[BEHAVIOR].agg(['mean', 'std']).round(3)
print(gp.to_string())
gp.to_csv('../q1_gaussian_params.csv')
st[['cluster']].to_csv('../q1_student_clusters.csv')
