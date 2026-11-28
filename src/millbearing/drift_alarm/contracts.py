from dataclasses import dataclass

# 预警线：本班异常率高出相同工位构成下历史异常率的最小幅度（百分点）
rolling_MARGIN = 0.10
# 历史基线可用的最少成熟样本数；不足视为基线缺失
rolling_MIN_HISTORY = 8
# 贝塔-二项可信区间水平
rolling_CREDIBILITY = 0.95

rolling_ALERT = 'ALERT'          # 已超线
rolling_CLEAR = 'CLEAR'          # 未超线
rolling_PENDING = 'PENDING'      # 待补证：缺失基线仍可能翻转结论


@dataclass(frozen=True, slots=True)
class rolling_AreaAlarm:
    area: str
    live_total: int
    live_abnormal: int
    live_rate: float | None
    history_total: int
    history_abnormal: int
    baseline_rate: float | None
    baseline_low: float | None
    baseline_high: float | None
    margin: float
    verdict: str
    missing_reasons: tuple[str, ...]
    abnormal_refs: tuple[str, ...]

    def public(self):
        return {
            'area': self.area,
            'live_total': self.live_total,
            'live_abnormal': self.live_abnormal,
            'live_rate': None if self.live_rate is None else round(self.live_rate, 6),
            'history_total': self.history_total,
            'history_abnormal': self.history_abnormal,
            'baseline_rate': None if self.baseline_rate is None else round(self.baseline_rate, 6),
            'baseline_band': (None if self.baseline_low is None else round(self.baseline_low, 6),
                              None if self.baseline_high is None else round(self.baseline_high, 6)),
            'margin': self.margin,
            'threshold_rate': None if self.baseline_rate is None else round(self.baseline_rate + self.margin, 6),
            'verdict': self.verdict,
            'missing_reasons': list(self.missing_reasons),
            'abnormal_refs': list(self.abnormal_refs),
        }


@dataclass(frozen=True, slots=True)
class rolling_AlarmReport:
    areas: tuple[rolling_AreaAlarm, ...]
    live_count: int
    live_abnormal: int
    live_rate: float | None
    matched_baseline: float | None
    baseline_low: float | None
    baseline_high: float | None
    margin: float
    verdict: str
    missing_reasons: tuple[str, ...]

    def public(self):
        return {
            'verdict': self.verdict,
            'margin': self.margin,
            'live_count': self.live_count,
            'live_abnormal': self.live_abnormal,
            'live_rate': None if self.live_rate is None else round(self.live_rate, 6),
            'matched_baseline': None if self.matched_baseline is None else round(self.matched_baseline, 6),
            'baseline_band': (None if self.baseline_low is None else round(self.baseline_low, 6),
                              None if self.baseline_high is None else round(self.baseline_high, 6)),
            'threshold_rate': None if self.matched_baseline is None else round(self.matched_baseline + self.margin, 6),
            'missing_reasons': list(self.missing_reasons),
            'areas': [area.public() for area in self.areas],
        }
