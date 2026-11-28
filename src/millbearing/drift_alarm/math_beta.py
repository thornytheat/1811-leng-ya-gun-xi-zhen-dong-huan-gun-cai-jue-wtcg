"""贝塔-二项可信区间（Jeffreys 先验），纯标准库实现。

历史基线是有限样本下的异常比例，不能当作确定值：样本越少，可信区间越宽。
Jeffreys 先验 Beta(1/2, 1/2) 在 n=0、k=0、k=n 等退化情形下仍给出有限区间，
避免把“没见过”误当成“不可能发生”。
"""
from math import lgamma, log, exp

_EPS = 1e-12


def _log_beta(a, b):
    return lgamma(a) + lgamma(b) - lgamma(a + b)


def _beta_continued_fraction(x, a, b):
    """Numerical Recipes betacf（第 6 版 6.4 节）：修正 Lentz 法。"""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < tiny:
        d = tiny
    d = 1.0 / d
    f = d
    for m in range(1, 1001):
        m2 = 2 * m
        even = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + even * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + even / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        f *= d * c
        odd = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + odd * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + odd / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        f *= delta
        if abs(delta - 1.0) < 1e-13:
            break
    return f


def _regularized_incomplete_beta(x, a, b):
    """正则化不完全贝塔函数 I_x(a,b)。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    # 对称关系：x 越过均值时从另一端算，连分式收敛更快
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _regularized_incomplete_beta(1.0 - x, b, a)
    front = exp(a * log(x) + b * log(1.0 - x) - _log_beta(a, b)) / a
    return front * _beta_continued_fraction(x, a, b)


def _beta_quantile(p, a, b):
    """对 I_x(a,b)=p 二分求逆，区间 (0,1) 上单调。"""
    low, high = _EPS, 1.0 - _EPS
    for _ in range(80):
        middle = (low + high) / 2.0
        if _regularized_incomplete_beta(middle, a, b) < p:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def rolling_jeffreys_band(abnormal, total, credibility=0.95):
    """返回 (posterior_mean, lower, upper)；total=0 时退化为先验域宽区间。"""
    if total < 0 or abnormal < 0 or abnormal > total:
        raise ValueError('异常笔数与总笔数不一致')
    if not 0.0 < credibility < 1.0:
        raise ValueError('可信水平须落在 (0,1)')
    a = abnormal + 0.5
    b = total - abnormal + 0.5
    mean = a / (a + b)
    tail = (1.0 - credibility) / 2.0
    lower = _beta_quantile(tail, a, b)
    upper = _beta_quantile(1.0 - tail, a, b)
    return mean, lower, upper
