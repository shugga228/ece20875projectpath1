import numpy as np
import pandas

BEHAVIOR = ['fracSpent', 'fracComp', 'fracPaused', 'numPauses', 'avgPBR', 'numRWs', 'numFFs']
LOG_FEATURES = ['fracSpent', 'fracPaused', 'numPauses', 'numRWs', 'numFFs']


def load_raw(path='behavior-performance.txt'):
    with open(path, 'r') as f:
        raw_data = [x.strip().split('\t') for x in f.readlines()]
    df = pandas.DataFrame.from_records(raw_data[1:], columns=raw_data[0])
    for c in df.columns:
        if c != 'userID':
            df[c] = pandas.to_numeric(df[c])
    return df


def transform_rows(df):
    out = df.copy()
    out['fracComp'] = out['fracComp'].clip(0, 1)
    for c in LOG_FEATURES:
        out[c] = np.log1p(out[c])
    return out


def student_table(df, min_videos=5):
    t = transform_rows(df)
    g = t.groupby('userID')
    feats = g[BEHAVIOR].mean()
    feats['n_videos'] = g.size()
    feats['avg_score'] = g['s'].mean()
    return feats[feats['n_videos'] >= min_videos]


def normalize(X_train, X_other=None):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1
    if X_other is None:
        return (X_train - mean) / std
    return (X_train - mean) / std, (X_other - mean) / std


def kfold_indices(n, k=5, seed=0, y=None):
    rng = np.random.RandomState(seed)
    if y is None:
        folds = np.array_split(rng.permutation(n), k)
    else:
        folds = [[] for _ in range(k)]
        for c in np.unique(y):
            for i, part in enumerate(np.array_split(rng.permutation(np.where(y == c)[0]), k)):
                folds[i].append(part)
        folds = [np.concatenate(f) for f in folds]
    for i in range(k):
        test = folds[i]
        train = np.concatenate([folds[j] for j in range(k) if j != i])
        yield train, test
