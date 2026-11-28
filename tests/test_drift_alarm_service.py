from dataclasses import replace

import pytest

from millbearing.drift_alarm.contracts import rolling_ALERT, rolling_CLEAR, rolling_PENDING
from millbearing.drift_alarm.service import rolling_drift_alarm, rolling_reading_abnormal
from millbearing.strip_features.contracts import rolling_Signals, rolling_Scaling
from millbearing.strip_features.derivations import rolling_derive, rolling_scaled_inputs

# 固定一把训练尺度：中心 0.5、宽度 0.12，历史与线上共用
_GEOMETRY = rolling_Scaling(tuple([0.5] * 8), tuple([0.12] * 8), (), 40)
_KNOWN = ('甲工位', '乙工位')
_ALL = ('甲工位', '乙工位', '新工位')


def _signal(reference, area, readings, target=None, censored=False):
    return rolling_Signals(reference, area, rolling_derive(readings), tuple(readings), target, censored)


def _normal(reference, area, target=None):
    # 落在物理量程中段，原始位置约 0.5，标准化距离为 0
    return _signal(reference, area, (14.5, 12.0, 25.5, 27.5), target)


def _abnormal_reading(reference, area, target=None):
    # rms=200 远超训练包络（原始位置 >1.18），同一把尺判异常
    return _signal(reference, area, (200.0, 12.0, 25.5, 27.5), target)


def _history(area, total, abnormal):
    rows = [_normal(f'H-{area}-{i}', area, target=1.0 if i < abnormal else 0.0) for i in range(total)]
    return tuple(rows)


def test_reading_abnormal_uses_one_scale_and_ignores_area_novelty():
    normal = _normal('L1', '从未见过的工位')
    extreme = _abnormal_reading('L2', '从未见过的工位')
    is_bad_normal, reasons_normal = rolling_reading_abnormal(normal, _GEOMETRY)
    is_bad_extreme, reasons_extreme = rolling_reading_abnormal(extreme, _GEOMETRY)
    assert is_bad_normal is False and reasons_normal == ()
    assert is_bad_extreme is True and 'OUTSIDE_READING_ENVELOPE' in reasons_extreme
    # 同一读数在已知工位与陌生工位结论一致：分区陌生不单独判异常
    assert rolling_reading_abnormal(replace(normal, area='甲工位'), _GEOMETRY)[0] is False
    assert rolling_reading_abnormal(replace(extreme, area='甲工位'), _GEOMETRY)[0] is True


def test_clear_when_rate_below_matched_baseline_plus_margin():
    historical = _history('甲工位', 20, 10) + _history('乙工位', 20, 10)
    live = tuple(_normal(f'L{i}', '甲工位') for i in range(10))
    report = rolling_drift_alarm(live, historical, _GEOMETRY, area_names=_KNOWN)
    assert report.verdict == rolling_CLEAR
    assert report.live_abnormal == 0 and report.live_rate == 0.0
    assert all(area.verdict == rolling_CLEAR for area in report.areas)


def test_alert_when_rate_robustly_exceeds_line():
    # 历史甲工位 0/20，可信上界仍远低于本班 50%
    historical = _history('甲工位', 20, 0)
    live = tuple(_abnormal_reading(f'L{i}', '甲工位') if i < 5 else _normal(f'L{i}', '甲工位')
                 for i in range(10))
    report = rolling_drift_alarm(live, historical, _GEOMETRY, area_names=_KNOWN)
    area = next(item for item in report.areas if item.area == '甲工位')
    assert area.verdict == rolling_ALERT and area.live_abnormal == 5
    assert report.verdict == rolling_ALERT
    # 即便基线后验取到上界，仍越过 +10pp 线
    assert area.live_rate > area.baseline_high + report.margin


def test_composition_shift_alone_does_not_alarm():
    # 两工位历史异常率都约 50%；本班工位构成变化，但各工位内部率（30%）明显低于历史+10pp 线
    historical = _history('甲工位', 30, 15) + _history('乙工位', 30, 15)
    live = tuple((_abnormal_reading(f'A{i}', '甲工位') if i < 3 else _normal(f'A{i}', '甲工位'))
                 for i in range(10)) + tuple(
                (_abnormal_reading(f'B{i}', '乙工位') if i < 3 else _normal(f'B{i}', '乙工位'))
                for i in range(10))
    report = rolling_drift_alarm(live, historical, _GEOMETRY, area_names=_KNOWN)
    assert report.live_rate == pytest.approx(0.3)
    assert report.matched_baseline == pytest.approx(0.5, abs=0.02)
    assert report.verdict == rolling_CLEAR
    assert all(area.verdict == rolling_CLEAR for area in report.areas)


def test_new_area_without_baseline_is_pending_when_flip_possible():
    historical = _history('甲工位', 20, 2)
    live = tuple(_abnormal_reading(f'N{i}', '新工位') if i < 3 else _normal(f'N{i}', '新工位')
                 for i in range(10))
    report = rolling_drift_alarm(live, historical, _GEOMETRY, area_names=_ALL)
    new_area = next(item for item in report.areas if item.area == '新工位')
    assert new_area.verdict == rolling_PENDING
    assert 'BASELINE_NOT_ESTABLISHED' in new_area.missing_reasons
    assert new_area.history_total == 0 and new_area.baseline_rate is not None
    assert report.verdict == rolling_PENDING


def test_new_area_zero_rate_cannot_flip_to_alert_and_is_clear():
    # 基线后验下界仍对应约 10pp 的预警线，本班 0% 永远在线下
    historical = _history('甲工位', 20, 2)
    live = tuple(_normal(f'N{i}', '新工位') for i in range(10))
    report = rolling_drift_alarm(live, historical, _GEOMETRY, area_names=_ALL)
    new_area = next(item for item in report.areas if item.area == '新工位')
    assert new_area.verdict == rolling_CLEAR
    assert 'BASELINE_NOT_ESTABLISHED' in new_area.missing_reasons


def test_sparse_baseline_pending_when_band_crosses_line():
    # 仅 3 条历史（低于 8 条门槛），基线带很宽，0.2 的本班率可能被翻转
    historical = _history('甲工位', 3, 0)
    live = tuple(_abnormal_reading(f'L{i}', '甲工位') if i < 2 else _normal(f'L{i}', '甲工位')
                 for i in range(10))
    report = rolling_drift_alarm(live, historical, _GEOMETRY, area_names=_KNOWN)
    area = next(item for item in report.areas if item.area == '甲工位')
    assert area.verdict == rolling_PENDING
    assert 'BASELINE_LOW_SUPPORT' in area.missing_reasons


def test_empty_live_batch_is_clear_without_fabricating_baseline():
    historical = _history('甲工位', 20, 5)
    report = rolling_drift_alarm((), historical, _GEOMETRY, area_names=_KNOWN)
    assert report.verdict == rolling_CLEAR and report.live_count == 0
    assert report.matched_baseline is None


def test_margin_validation():
    with pytest.raises(ValueError):
        rolling_drift_alarm((), (), _GEOMETRY, margin=0.0)
    with pytest.raises(ValueError):
        rolling_drift_alarm((), (), _GEOMETRY, margin=1.0)
    with pytest.raises(ValueError):
        rolling_drift_alarm((), (), _GEOMETRY, min_history=0)


def test_censored_and_unlabeled_history_excluded_from_baseline():
    clean = _history('甲工位', 20, 2)
    polluted = clean + (
        _signal('C1', '甲工位', (14.5, 12.0, 25.5, 27.5), target=1.0, censored=True),
        _signal('U1', '甲工位', (14.5, 12.0, 25.5, 27.5), target=None),
    )
    live = tuple(_normal(f'L{i}', '甲工位') for i in range(10))
    report_clean = rolling_drift_alarm(live, clean, _GEOMETRY, area_names=_KNOWN)
    report_polluted = rolling_drift_alarm(live, polluted, _GEOMETRY, area_names=_KNOWN)
    area_clean = next(item for item in report_clean.areas if item.area == '甲工位')
    area_polluted = next(item for item in report_polluted.areas if item.area == '甲工位')
    assert area_polluted.history_total == area_clean.history_total == 20
