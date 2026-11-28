from fastapi.testclient import TestClient

from millbearing.api import app
from millbearing.workflow import Session
from millbearing.drift_alarm.contracts import rolling_ALERT, rolling_CLEAR, rolling_PENDING


def test_session_alarm_uses_only_cutoff_visible_tickets(session):
    # 截止时点可见的当班单据才进入预警；迟到修订（如 MIL-00276 rev3）已在回放层排除
    report = session.shift_alarm()
    live_refs = {ticket.reference for ticket in session.replay.live}
    counted = {ref for area in report['areas'] for ref in area['abnormal_refs']}
    assert counted.issubset(live_refs)
    assert report['live_count'] == len(session.replay.live)
    # 样本数据各工位当班异常率均低于历史 +10pp 线
    assert report['verdict'] == rolling_CLEAR
    assert report['margin'] == 0.10
    assert all(area['verdict'] == rolling_CLEAR for area in report['areas'])


def test_alarm_baseline_uses_mature_history_and_matched_composition(session):
    report = session.shift_alarm()
    historical_n = len(session.training) + len(session.calibration_rows) + len(session.audit)
    assert sum(area['history_total'] for area in report['areas']) == historical_n
    # 相同工位构成基线：以本班各工位笔数为权重
    live = tuple(session.live_signals.values())
    weights = {area: sum(signal.area == area for signal in live) for area in
               ('单机架', '入口辊组', '出口辊组')}
    expected = sum(weights[area['area']] * area['baseline_rate'] for area in report['areas']) / sum(weights.values())
    assert report['matched_baseline'] == round(expected, 6)


def test_alarm_reading_scale_matches_training_geometry(session):
    # 线上判异常与训练几何同尺；新分区陌生本身不进异常原因
    from millbearing.drift_alarm.service import rolling_reading_abnormal
    for signal in session.live_signals.values():
        is_bad, reasons = rolling_reading_abnormal(signal, session.geometry)
        assert 'AREA_WITHOUT_HISTORY' not in reasons
    flagged = sum(rolling_reading_abnormal(signal, session.geometry)[0]
                  for signal in session.live_signals.values())
    assert flagged == session.shift_alarm()['live_abnormal']


def test_shift_alarm_endpoint_served(monkeypatch, tmp_path):
    monkeypatch.setenv('DECISION_LOG', str(tmp_path / 'decisions.db'))
    client = TestClient(app)
    response = client.get('/api/shift-alarm')
    assert response.status_code == 200
    body = response.json()
    assert body['verdict'] in (rolling_ALERT, rolling_CLEAR, rolling_PENDING)
    assert {'verdict', 'margin', 'live_count', 'live_abnormal', 'live_rate', 'matched_baseline',
            'baseline_band', 'threshold_rate', 'missing_reasons', 'areas'} == set(body)
    # 同一结论也出现在诊断视图中
    diagnostics = client.get('/api/diagnostics').json()
    assert diagnostics['drift_alarm']['verdict'] == body['verdict']


def test_late_revision_cannot_change_alarm(session):
    # MIL-00276 的 rev3 在截止后收件：回放不可见，预警只能基于 rev2
    from millbearing.bearing_history.service import rolling_revision_chain
    chain = rolling_revision_chain(session.source.rows, 'MIL-00276', session.clock.scored)
    assert [row['state'] for row in chain] == ['已替代', '使用中', '未到达']
    visible = {ticket.reference for ticket in session.replay.live}
    assert 'MIL-00276' in visible
    assert session.shift_alarm()['live_count'] == len(session.replay.live)
