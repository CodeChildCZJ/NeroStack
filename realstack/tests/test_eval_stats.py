from scipy.stats import fisher_exact

from realstack.eval.stats import fisher_exact_two_sided, fmt_rate, wilson_ci


def test_wilson_known_values():
    lo, hi = wilson_ci(16, 20)
    assert round(lo, 3) == 0.584 and round(hi, 3) == 0.919


def test_wilson_edges():
    assert wilson_ci(0, 10)[0] == 0.0 and wilson_ci(10, 10)[1] == 1.0 and wilson_ci(0, 0) == (0.0, 1.0)


def test_fmt_rate():
    assert fmt_rate(0, 0) == "no trials"
    assert fmt_rate(16, 20) == "16/20 (80%, 95% CI 58–92%)"


def test_fisher_matches_scipy():
    assert fisher_exact_two_sided(16, 20, 8, 20) == fisher_exact([[16, 4], [8, 12]])[1]
    assert fisher_exact_two_sided(5, 10, 5, 10) == 1.0
