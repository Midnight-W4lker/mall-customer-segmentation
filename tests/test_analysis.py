import pandas as pd
from run_analysis import choose_k
from sklearn.preprocessing import StandardScaler


def test_k_selection_returns_candidate():
    sample = pd.DataFrame({"a": [0, 0, 1, 1, 9, 9], "b": [0, 1, 0, 1, 9, 10]})
    k, scores = choose_k(StandardScaler().fit_transform(sample), range(2, 4))
    assert k in {2, 3}
    assert set(scores.columns) == {"k", "inertia", "silhouette"}

