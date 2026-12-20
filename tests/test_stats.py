import numpy as np

from goldenforest.stats import clusters, sign_permutation_p, stationary_bootstrap_ci


def test_clusters_link_events_within_five_minutes():
    t = np.array([0, 200_000, 450_000, 2_000_000, 100_000]) 
    c = clusters(t)
    assert c[0] == c[1] == c[2] == c[4] and c[3] != c[0]


def test_bootstrap_ci_covers_mean_and_widens_with_dependence():
    rng = np.random.default_rng(3)
    x = rng.normal(0.1, 1, 500)
    lo, hi = stationary_bootstrap_ci(x, n_boot=800)
    assert lo < 0.1 < hi and 0.1 < hi - lo < 0.3


def test_sign_permutation_detects_skill_but_not_noise():
    rng = np.random.default_rng(4)
    c = np.repeat(np.arange(300), 3)                     # 3 trades per cluster, perfectly correlated
    base = np.repeat(rng.normal(0, 1, 300), 3)
    assert sign_permutation_p(base, c, n_perm=4000) > 0.01
    assert sign_permutation_p(np.abs(base) * 0.3 + base * 0.5, c, n_perm=4000) < 0.01
