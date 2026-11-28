from collections import Counter

from ..strip_features.service import rolling_to_standard
from ..strip_features.derivations import rolling_scaled_inputs
from ..profile import rolling_AREA_NAMES
from .contracts import (rolling_AreaAlarm, rolling_AlarmReport, rolling_MARGIN, rolling_MIN_HISTORY,
                        rolling_CREDIBILITY, rolling_ALERT, rolling_CLEAR, rolling_PENDING)
from .math_beta import rolling_jeffreys_band

# 与 strip_features.rolling_support_check 的读数边界保持同一把尺
_READING_LOW, _READING_HIGH = -0.18, 1.18
_SUPPORT_DISTANCE = 4.2


def rolling_reading_abnormal(signal, geometry):
    """只用训练尺度判读异常；分区陌生本身不构成异常。

    历史训练样本与线上读数走同一套尺度（原始读数包络 + 训练窗中位数/分位宽），
    新分区的单据仅因为 area 未在训练中出现时，读数仍按同一把尺判，不自动判异常。
    返回 (is_abnormal, reasons)。
    """
    standard = rolling_to_standard(signal.number, geometry)
    raw_positions = rolling_scaled_inputs(signal.source_values)
    reasons = []
    if any(not _READING_LOW <= position <= _READING_HIGH for position in raw_positions):
        reasons.append('OUTSIDE_READING_ENVELOPE')
    if max(abs(value) for value in standard) > _SUPPORT_DISTANCE:
        reasons.append('OUTSIDE_TRAINING_SUPPORT')
    return bool(reasons), tuple(reasons)


def _area_history(historical):
    """按工位汇总成熟历史样本的真实异常笔数（outcome=1）。"""
    totals, abnormals = Counter(), Counter()
    for row in historical:
        if row.target is None or row.censored:
            continue
        totals[row.area] += 1
        if row.target >= 0.5:
            abnormals[row.area] += 1
    return totals, abnormals


def _area_verdict(area, live_signals, geometry, hist_total, hist_abnormal,
                  margin, min_history, credibility):
    live = tuple(signal for signal in live_signals if signal.area == area)
    live_total = len(live)
    flags = [(signal, rolling_reading_abnormal(signal, geometry)) for signal in live]
    abnormal_refs = tuple(signal.reference for signal, (is_bad, _) in flags if is_bad)
    live_abnormal = len(abnormal_refs)
    live_rate = live_abnormal / live_total if live_total else None
    missing = []

    if live_total == 0:
        # 本班该工位无单据，无预警对象；不参与超线判断
        return rolling_AreaAlarm(area, 0, 0, None, hist_total, hist_abnormal,
                                 None, None, None, margin, rolling_CLEAR, ('NO_LIVE_SAMPLE',), ())

    if hist_total < min_history:
        missing.append('BASELINE_NOT_ESTABLISHED' if hist_total == 0 else 'BASELINE_LOW_SUPPORT')
        # 不拿别区代替：基线未知时，后验取 Jeffreys 先验的全宽域，最保守地检查翻转可能
        mean, low, high = rolling_jeffreys_band(hist_abnormal, hist_total, credibility)
    else:
        mean, low, high = rolling_jeffreys_band(hist_abnormal, hist_total, credibility)

    threshold_low = low + margin
    threshold_high = high + margin
    # 即使基线后验取到上界，本班率仍超线 → 结论不会被补证翻转
    if live_rate > threshold_high:
        verdict = rolling_ALERT
    # 即使基线后验取到下界，本班率仍未超线 → 结论不会被补证翻转
    elif live_rate <= threshold_low:
        verdict = rolling_CLEAR
    else:
        # 缺失/稀疏基线的取值仍可能让结论越过预警线 → 待补证
        verdict = rolling_PENDING
        if not missing:
            missing.append('BASELINE_BAND_CROSSES_LINE')

    return rolling_AreaAlarm(area, live_total, live_abnormal, live_rate, hist_total, hist_abnormal,
                             mean, low, high, margin, verdict, tuple(missing), abnormal_refs)


def _pool_band(pieces, credibility):
    """按工位构成加权汇总各分区基线后验，返回构成匹配的总体基线与可信带。"""
    total_weight = sum(weight for weight, _ in pieces)
    if total_weight == 0:
        return None, None, None
    mean = sum(weight * band[0] for weight, band in pieces) / total_weight
    low = sum(weight * band[1] for weight, band in pieces) / total_weight
    high = sum(weight * band[2] for weight, band in pieces) / total_weight
    return mean, low, high


def rolling_drift_alarm(live_signals, historical, geometry, area_names=rolling_AREA_NAMES,
                        margin=rolling_MARGIN, min_history=rolling_MIN_HISTORY,
                        credibility=rolling_CREDIBILITY):
    """当班漂移区异常率预警。

    live_signals: 截止时点可见的当班单据信号（迟到修订已在回放层排除）。
    historical:   截止时点前已成熟的历史信号（fit+calibration+audit），含真实标签。
    geometry:      训练窗锁定的缩放尺度，历史与线上共用。
    """
    if margin <= 0 or margin >= 1:
        raise ValueError('预警幅度须落在 (0,1)')
    if min_history < 1:
        raise ValueError('基线最少样本数须为正整数')
    live_signals = tuple(live_signals)
    hist_totals, hist_abnormals = _area_history(historical)

    area_reports = tuple(
        _area_verdict(area, live_signals, geometry, hist_totals.get(area, 0),
                      hist_abnormals.get(area, 0), margin, min_history, credibility)
        for area in area_names)

    live_count = sum(report.live_total for report in area_reports)
    live_abnormal = sum(report.live_abnormal for report in area_reports)
    live_rate = live_abnormal / live_count if live_count else None

    # 相同工位构成下的历史异常率：以本班各工位笔数为权重，对历史分区率加权
    pieces = tuple((report.live_total, rolling_jeffreys_band(report.history_abnormal,
                                                             report.history_total, credibility))
                   for report in area_reports if report.live_total > 0)
    matched_mean, matched_low, matched_high = _pool_band(pieces, credibility)

    missing_reasons = tuple(sorted({reason for report in area_reports for reason in report.missing_reasons
                                    if reason != 'NO_LIVE_SAMPLE'}))

    if live_count == 0:
        verdict = rolling_CLEAR
    elif any(report.verdict == rolling_PENDING for report in area_reports):
        verdict = rolling_PENDING
    elif live_rate > matched_high + margin:
        verdict = rolling_ALERT
    elif live_rate <= matched_low + margin:
        verdict = rolling_CLEAR
    else:
        verdict = rolling_PENDING
        if not missing_reasons:
            missing_reasons = ('BASELINE_BAND_CROSSES_LINE',)

    return rolling_AlarmReport(area_reports, live_count, live_abnormal, live_rate,
                               matched_mean, matched_low, matched_high, margin, verdict, missing_reasons)
