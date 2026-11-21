"""评测统计: Wilson 区间 / Fisher 精确检验 / 率的格式化 (一律报原始计数 k/n)。

对标: Kress-Gazit et al. 2024 (机器人学习评测规范: 报 k/n + 置信区间) / TRI LBM 评测 (Wilson + 假设检验)。
差异: 只提供真机少样本 (n=10~50) 所需的三个函数; Fisher 直接委托 scipy.stats.fisher_exact (双侧)。
"""
from __future__ import annotations

import math


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    lo, hi = centre - half, centre + half
    if k == 0:
        lo = 0.0
    if k == n:
        hi = 1.0
    return (max(0.0, lo), min(1.0, hi))


def fisher_exact_two_sided(k1: int, n1: int, k2: int, n2: int) -> float:
    from scipy.stats import fisher_exact
    return float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")[1])


def fmt_rate(k: int, n: int) -> str:
    if n <= 0:
        return "no trials"
    lo, hi = wilson_ci(k, n)
    return f"{k}/{n} ({round(100 * k / n)}%, 95% CI {round(100 * lo)}–{round(100 * hi)}%)"
