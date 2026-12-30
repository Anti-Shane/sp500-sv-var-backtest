"""Checks for run_daily_nuts.py that need no CmdStan: a fake cmdstanpy stands in for the sampler.

Run: python -m pytest test_daily_runner.py -q   (from python_nuts_sv/)
"""
import json
import sys
import types
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest


class FakeFit:
    """Mimics the parts of a CmdStanMCMC object the runner reads."""

    def __init__(self, n_obs, chains, draws, rhat, seed):
        rng = np.random.default_rng(seed)
        self.column_names = ['mu', 'phi', 'sigma', f'h[{n_obs}]']
        centre = np.array([-0.5, 0.95, 0.3, -0.5])
        self._draws = centre + 0.02 * rng.standard_normal((draws, chains, 4))
        self._rhat = rhat
        self._method = {'divergent__': np.zeros((draws, chains)),
                        'treedepth__': np.full((draws, chains), 3),
                        'energy__': rng.standard_normal((draws, chains))}

    def draws(self, concat_chains=False):
        return self._draws

    def summary(self):
        return pd.DataFrame({'R_hat': self._rhat, 'ESS_bulk': 1000.0, 'ESS_tail': 1000.0},
                            index=['mu', 'phi', 'sigma'])

    def method_variables(self):
        return self._method


class FakeModel:
    calls = []          # one dict of sample() keyword arguments per fit
    rhat_queue = []     # R-hat to report for the next fits; 1.001 once empty
    crash_calls = set() # 1-based call numbers on which sample() raises

    def __init__(self, stan_file):
        pass

    def sample(self, **kw):
        FakeModel.calls.append(kw)
        if len(FakeModel.calls) in FakeModel.crash_calls:
            raise RuntimeError('fake sampler crash')
        rhat = FakeModel.rhat_queue.pop(0) if FakeModel.rhat_queue else 1.001
        return FakeFit(kw['data']['T'], kw['chains'], kw['iter_sampling'], rhat, kw['seed'])


def fake_cmdstan_version():
    return (2, 40)


try:                       # machines with CmdStan import the real package; the fixture swaps it out
    import cmdstanpy  # noqa: F401
except ImportError:
    fake = types.ModuleType('cmdstanpy')
    fake.CmdStanModel, fake.cmdstan_version = FakeModel, fake_cmdstan_version
    sys.modules['cmdstanpy'] = fake

import run_daily_nuts as rd  # noqa: E402  (must come after the fake module is installed)

PILOT = ['--profile', 'pilot', '--chains', '2', '--warmup', '10', '--draws', '200']


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(rd, 'RESULTS', tmp_path)
    monkeypatch.setattr(rd, 'CmdStanModel', FakeModel)              # never run real Stan in tests
    monkeypatch.setattr(rd, 'cmdstan_version', fake_cmdstan_version)
    FakeModel.calls, FakeModel.rhat_queue, FakeModel.crash_calls = [], [], set()
    return tmp_path


def run(*extra, name='t'):
    rd.main(['--run-name', name, *PILOT, *extra])


def summary(tmp_path, name='t'):
    return pd.read_csv(tmp_path / name / 'daily_summary.csv')


def test_resume_skips_finished_dates(isolated):
    run('--dates', '2024-01-02')
    assert len(FakeModel.calls) == 1
    run('--dates', '2024-01-02,2024-01-03')          # interrupted run picked up again
    assert len(FakeModel.calls) == 2                   # only the new date was fitted
    table = summary(isolated)
    assert list(table.target_date) == ['2024-01-02', '2024-01-03']
    assert set(table.status) == {'ok'}
    manifest = json.loads((isolated / 't' / 'run_metadata.json').read_text())
    assert manifest['status_counts'] == {'ok': 2}
    draws = pd.read_csv(isolated / 't' / 'draws' / '2024-01-03.csv')
    assert len(draws) == 2 * 200 and draws.origin_date.iloc[0] == '2024-01-02'


def test_changed_settings_refuse_to_mix(isolated):
    run('--dates', '2024-01-02')
    with pytest.raises(ValueError, match='warmup_per_chain'):
        run('--dates', '2024-01-02', '--warmup', '11')
    rd.main(['--run-name', 'p', '--profile', 'production', '--chains', '4', '--dates', '2024-01-02'])
    with pytest.raises(ValueError, match='profile'):
        rd.main(['--run-name', 'p', '--profile', 'pilot', '--chains', '4', '--dates', '2024-01-02'])


def test_production_minimums_enforced():
    with pytest.raises(ValueError, match='production'):
        rd.parse_args(['--run-name', 'x', '--profile', 'production', '--warmup', '200'])


@pytest.mark.parametrize('limit', ['0', '-3'])
def test_limit_must_be_positive(limit):
    with pytest.raises(ValueError, match='limit'):
        rd.parse_args(['--run-name', 'x', '--profile', 'pilot', '--limit', limit])


def test_policy_boundaries():
    good = {'rhat_max': 1.01, 'ess_bulk_min': 400.0, 'ess_tail_min': 400.0, 'divergences': 0,
            'ebfmi_min': 0.3, 'max_treedepth_hits': 0}
    assert rd.classify(good) == ('ok', [])
    assert rd.classify({**good, 'max_treedepth_hits': 1}) == ('warn', ['max_treedepth'])
    assert rd.classify({**good, 'rhat_max': 1.0101}) == ('fail', ['rhat'])
    assert rd.classify({**good, 'ess_tail_min': 399.9, 'divergences': 2}) == ('fail', ['ess_tail', 'divergences'])
    assert rd.classify({**good, 'rhat_max': float('nan')}) == ('fail', ['rhat'])
    assert rd.classify({**good, 'ebfmi_min': 0.29}) == ('fail', ['ebfmi'])


def test_one_retry_then_flag(isolated):
    FakeModel.rhat_queue = [1.05, 1.001]               # first fit fails, retry passes
    run('--dates', '2024-01-02')
    assert len(FakeModel.calls) == 2
    assert FakeModel.calls[1]['adapt_delta'] == 0.99
    assert FakeModel.calls[1]['seed'] == FakeModel.calls[0]['seed'] + 100000
    row = summary(isolated).iloc[0]
    assert (row.status, row.attempt, row.adapt_delta_used) == ('ok', 2, 0.99)

    FakeModel.rhat_queue = [1.05, 1.05]                # both fail: flagged, draws kept, exit code 1
    with pytest.raises(SystemExit):
        run('--dates', '2024-01-02,2024-01-03')
    row = summary(isolated).iloc[1]
    assert (row.status, row.fail_reasons) == ('fail', 'rhat')
    assert (isolated / 't' / 'draws' / '2024-01-03.csv').exists()


def test_error_is_recorded_and_retried_on_resume(isolated):
    FakeModel.crash_calls = {1}
    with pytest.raises(SystemExit):
        run('--dates', '2024-01-02')
    assert summary(isolated).status.iloc[0] == 'error'
    run('--dates', '2024-01-02')                       # resume fits it again
    assert summary(isolated).status.iloc[0] == 'ok'


def test_retry_crash_keeps_first_attempt_as_fail(isolated):
    FakeModel.rhat_queue, FakeModel.crash_calls = [1.05], {2}
    with pytest.raises(SystemExit):
        run('--dates', '2024-01-02')
    row = summary(isolated).iloc[0]
    assert (row.status, row.attempt, row.fail_reasons) == ('fail', 1, 'rhat')
    assert (isolated / 't' / 'draws' / '2024-01-02.csv').exists()


def test_exit_code_judges_only_selected_dates(isolated):
    FakeModel.rhat_queue = [1.05, 1.05]
    with pytest.raises(SystemExit):
        run('--dates', '2024-01-02')                   # this date ends in fail
    run('--dates', '2024-01-03')                       # a clean later date in the same folder exits 0


def test_exact_risk_single_normal():
    mean, sd = 0.04, 1.2
    risk = rd.one_day_risk(mean, np.full(10, sd), np.array([0.0, 1.0]))
    n = NormalDist()
    assert risk['var_99_pct'] == pytest.approx(-(mean + sd * n.inv_cdf(.01)), abs=1e-9)
    assert risk['var_95_pct'] == pytest.approx(-(mean + sd * n.inv_cdf(.05)), abs=1e-9)
    z = n.inv_cdf(.025)
    assert risk['es_975_pct'] == pytest.approx(-(mean - sd * n.pdf(z) / .025), abs=1e-9)


def test_exact_risk_matches_many_draws():
    rng = np.random.default_rng(3)
    vol = np.exp(rng.normal(-0.3, 0.4, 4000))
    draws = 0.04 + np.repeat(vol, 50) * rng.standard_normal(4000 * 50)
    risk = rd.one_day_risk(0.04, vol, draws)
    for key in ('var_99_pct', 'var_95_pct', 'es_975_pct'):
        assert risk[key] == pytest.approx(risk[key + '_mc'], rel=0.02)
