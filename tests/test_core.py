import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neurofuzzy.monthly import r2  # noqa: E402
from neurofuzzy import ANFIS, causal_vmd_features, chrono_split, make_features, pso_anfis, synthetic_load, vmd  # noqa: E402


def _toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, (n, 2))
    y = np.sin(X[:, 0]) * X[:, 1] + 0.05 * rng.normal(size=n)
    return X, y


def test_anfis_beats_linear_on_nonlinear_target():
    X, y = _toy()
    m = ANFIS(n_rules=6, epochs=150).fit(X[:400], y[:400], X[400:500], y[400:500])
    rmse_anfis = np.sqrt(np.mean((m.predict(X[500:]) - y[500:]) ** 2))
    A = np.c_[X, np.ones(len(X))]
    w = np.linalg.lstsq(A[:400], y[:400], rcond=None)[0]
    rmse_lin = np.sqrt(np.mean((A[500:] @ w - y[500:]) ** 2))
    assert rmse_anfis < 0.5 * rmse_lin


def test_premise_gradient_matches_finite_difference():
    X, y = _toy(80)
    m = ANFIS(n_rules=3)
    m.init_premise(X)
    m.fit_consequents(X, y)

    def loss():
        return np.mean((m.predict(X) - y) ** 2)

    wbar = m._normalise(m._log_firing(X))
    f = m._rule_outputs(X)
    yhat = (wbar * f).sum(1)
    g_logw = (2 / len(X)) * (yhat - y)[:, None] * wbar * (f - yhat[:, None])
    diff = X[:, None] - m.centers_[None]
    s = m._sigmas()
    g_c = np.einsum("nr,nrd->rd", g_logw, diff / s[None] ** 2)

    eps = 1e-6
    m.centers_[1, 0] += eps
    up = loss()
    m.centers_[1, 0] -= 2 * eps
    down = loss()
    m.centers_[1, 0] += eps
    assert np.isclose(g_c[1, 0], (up - down) / (2 * eps), rtol=1e-4, atol=1e-8)


def test_pso_improves_on_initialisation():
    X, y = _toy()
    m = ANFIS(n_rules=4)
    m.init_premise(X[:400])
    m.fit_consequents(X[:400], y[:400])
    before = np.sqrt(np.mean((m.predict(X[400:]) - y[400:]) ** 2))
    pso_anfis(m, X[:400], y[:400], X[400:], y[400:], n_particles=10, iters=10)
    after = np.sqrt(np.mean((m.predict(X[400:]) - y[400:]) ** 2))
    assert after <= before + 1e-9


def test_vmd_separates_and_reconstructs():
    t = np.arange(1024)
    slow, fast = np.sin(2 * np.pi * t / 64), 0.5 * np.sin(2 * np.pi * t / 8)
    modes = vmd(slow + fast, K=2)
    assert modes.shape == (2, 1024)
    inner = slice(100, -100)  # ignore boundary effects
    assert np.corrcoef(modes[0, inner], slow[inner])[0, 1] > 0.95
    assert np.corrcoef(modes[1, inner], fast[inner])[0, 1] > 0.95
    assert np.sqrt(np.mean((modes.sum(0) - slow - fast)[inner] ** 2)) < 0.1


def test_causal_vmd_has_no_lookahead():
    x = np.random.default_rng(0).normal(size=300)
    a = causal_vmd_features(x, window=48, K=2, max_iter=50)
    x2 = x.copy()
    x2[200:] += 100  # change the future only
    b = causal_vmd_features(x2, window=48, K=2, max_iter=50)
    assert np.allclose(a[:200], b[:200], equal_nan=True)


def test_features_and_split_are_chronological():
    df = synthetic_load(30)
    X, y = make_features(df, horizon=24, lags=(0, 144))
    assert X.index.is_monotonic_increasing
    # target at origin t equals load at t+24
    t = X.index[10]
    assert np.isclose(y.loc[t], df["load"].loc[t + np.timedelta64(24, "h")])
    s = chrono_split(X, y)
    assert len(s.y_tr) + len(s.y_val) + len(s.y_te) == len(y)
    assert np.allclose(s.X_tr.mean(0), 0, atol=1e-9)


def test_monthly_features_use_only_past_data():
    from neurofuzzy.monthly import build_samples, to_monthly

    df = synthetic_load(5 * 365)
    m = to_monthly(df)
    S = build_samples(m, h=3, clim_end="2026-12-31")
    m2 = m.copy()
    cut = m.index[40]
    m2.loc[cut:, ["load", "temperature"]] += 1000  # change everything from month 40 on
    S2 = build_samples(m2, h=3, clim_end="2026-12-31")
    early = S["pos"] < 40  # origins before the change
    feats = ["y_same_month_ly", "y_last", "growth", "temp_anom"]
    # same_month_ly for target t+3 lies at t-9 < 40 -> unchanged; climatology differs, so skip temp
    assert np.allclose(S.loc[early, feats[:3]], S2.loc[early, feats[:3]])


def test_diebold_mariano_detects_clear_difference():
    from neurofuzzy.monthly import diebold_mariano

    rng = np.random.default_rng(0)
    e_good, e_bad = rng.normal(0, 1, 80), rng.normal(0, 3, 80)
    assert diebold_mariano(e_good, e_bad, 1) < 0.01
    assert diebold_mariano(e_good, rng.normal(0, 1, 80), 1) > 0.05


def test_uniform_sample_weights_match_unweighted_fit():
    X, y = _toy(200)
    a = ANFIS(n_rules=3, epochs=30).fit(X, y)
    b = ANFIS(n_rules=3, epochs=30).fit(X, y, sample_weight=np.full(len(X), 7.0))
    assert np.allclose(a.predict(X), b.predict(X), atol=1e-8)


def test_sample_weights_shift_fit_towards_weighted_points():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (300, 1))
    y = np.r_[np.zeros(150), np.ones(150)]  # same inputs, two regimes
    w = np.r_[np.full(150, 0.01), np.ones(150)]
    m = ANFIS(n_rules=2, order=0, epochs=20).fit(X, y, sample_weight=w)
    assert m.predict(X).mean() > 0.9


def test_recent_error_uses_only_known_residuals():
    import pandas as pd
    from neurofuzzy.monthly import add_recent_error

    n, h = 30, 3
    S = pd.DataFrame({"pos": np.arange(n)}, index=pd.date_range("2020-01-05", periods=n, freq="W"))
    resid = pd.Series(np.arange(n, dtype=float), index=S.index)
    out = add_recent_error(S, resid, h, k=2)["recent_err"].to_numpy()
    # at origin t, known residuals are those with pos <= t-h; mean of the last two
    t = 10
    assert out[t] == np.mean([t - h - 1, t - h])
    assert np.isnan(out[h - 1])


def test_stafc_wording_fixed_and_only_values_change():
    from neurofuzzy.stafc import STAFC

    rng = np.random.default_rng(0)
    Z = np.c_[rng.uniform(0, 25, 300), rng.normal(0, 2, 300), rng.normal(0, 0.03, 300)]
    r = 0.02 * (Z[:, 0] > 18) - 0.5 * Z[:, 2] + 0.005 * rng.normal(size=300)
    m = STAFC().define_terms(Z[:200])
    texts, centers = m.rule_texts(), [c.copy() for c in m.centers]
    m.update(Z[:100], r[:100])
    p1 = m.percentages().copy()
    m.update(Z[:300], r[:300])
    assert m.rule_texts() == texts and len(texts) == 28
    assert all(np.array_equal(a, b) for a, b in zip(m.centers, centers))
    assert not np.array_equal(p1, m.percentages())
    # the correction learns the signal and the published table reproduces it
    assert r2(r, m.correction(Z)) > 0.8
    assert np.max(np.abs(m.correction(Z) - m.correction_from_table(Z))) < 0.0015


def test_stafc_firing_is_normalised():
    from neurofuzzy.stafc import STAFC

    Z = np.random.default_rng(1).normal(size=(50, 3))
    w = STAFC().define_terms(Z).firing(Z)
    assert w.shape == (50, 27) and np.allclose(w.sum(1), 1)


def test_numpy_lstm_gradients_match_finite_differences():
    from neurofuzzy.baselines import NumpyLSTM

    rng = np.random.default_rng(0)
    seq, stat, y = rng.normal(size=(7, 5)), rng.normal(size=(7, 2)), rng.normal(size=7)
    net = NumpyLSTM(hidden=3, l2=1e-3)
    net._init(2)
    _, g = net.loss_and_grads(seq, stat, y)
    eps = 1e-6
    for k, idx in [("Wx", (0, 4)), ("Wh", (1, 7)), ("b", (2,)), ("Wo", (1, 0)), ("bo", (0,))]:
        net.p[k][idx] += eps
        up = net.loss_and_grads(seq, stat, y)[0]
        net.p[k][idx] -= 2 * eps
        down = net.loss_and_grads(seq, stat, y)[0]
        net.p[k][idx] += eps
        assert np.isclose(g[k][idx], (up - down) / (2 * eps), rtol=1e-4, atol=1e-7), k


def test_numpy_lstm_learns_sequence_signal():
    from neurofuzzy.baselines import NumpyLSTM

    rng = np.random.default_rng(1)
    seq = rng.normal(size=(300, 6))
    y = seq[:, -1] - 0.5 * seq[:, -3]
    net = NumpyLSTM(hidden=8, epochs=300, lr=0.02).fit(seq[:250], np.zeros((250, 1)), y[:250])
    pred = net.predict(seq[250:], np.zeros((50, 1)))
    assert r2(y[250:], pred) > 0.8


def test_noninferiority():
    from neurofuzzy.monthly import noninferiority_p

    rng = np.random.default_rng(0)
    e_ref = rng.normal(0, 1, 300)
    same = e_ref * rng.uniform(0.97, 1.03, 300)
    assert noninferiority_p(same, e_ref, h=1, margin=0.10) < 0.05  # within 10 %
    assert noninferiority_p(1.5 * e_ref, e_ref, h=1, margin=0.10) > 0.5  # clearly worse


def test_ets_recursive_potentials_match_batch_formula():
    from neurofuzzy.ets import ETS
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 4))
    y = np.sin(X[:, 0]) + 0.5 * X[:, 1] + 0.1 * rng.normal(size=300)
    m = ETS(r=0.4).set_scaling(X, y)
    Z = np.c_[(X - m.xlo) / m.xsp, (y - m.ylo) / m.ysp]
    m.partial_fit(X, y)
    batch = [1.0] + [1 / (1 + ((Z[k] - Z[:k]) ** 2).sum(1).sum() / k) for k in range(1, len(Z))]
    assert np.allclose(m.potential_log, batch, atol=1e-9)
    centre_batch = [1 / (1 + ((c - Z) ** 2).sum(1).sum() / (len(Z) - 1)) for c in m.centers]
    assert np.allclose(m.P, centre_batch, atol=1e-9)


def test_ets_single_rule_rls_matches_least_squares():
    from neurofuzzy.ets import ETS
    rng = np.random.default_rng(2)
    X = rng.normal(size=(400, 3))
    y = 1.0 + X @ np.array([0.5, -0.3, 0.2]) + 0.05 * rng.normal(size=400)
    m = ETS(r=100.0, omega=1e6).set_scaling(X, y)
    m.partial_fit_one(X[0], y[0])
    for x, t in zip(X[1:], y[1:]):  # keep one rule: recursive least squares only
        xs = m._sx(x)[0]; xe = np.r_[1.0, xs]; ys = (t - m.ylo) / m.ysp
        C = m.C[0]; Cx = C @ xe
        m.C[0] = C - np.outer(Cx, Cx) / (1 + xe @ Cx)
        m.theta[0] += m.C[0] @ xe * (ys - xe @ m.theta[0])
    A = np.c_[np.ones(len(X)), m._sx(X)]
    theta_ls = np.linalg.lstsq(A, (y - m.ylo) / m.ysp, rcond=None)[0]
    assert np.allclose(m.theta[0], theta_ls, atol=1e-3)
