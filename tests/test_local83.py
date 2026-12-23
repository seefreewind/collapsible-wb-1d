"""Local proof controls use the production operators, without changing them."""
from pathlib import Path
import pytest

@pytest.fixture
def audit83(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import check83
    return check83

def test_transfer_limits(audit83):
    rows=list(audit83.contact())
    assert len(rows)==14
    minus,plus=rows[-2:]
    assert minus["fraction"]==0 and plus["fraction"]>.999999
    for r in (minus,plus):
        assert abs(r["quotient"]-r["limit"])<5e-8

def test_two_state_sign(audit83):
    rows=list(audit83.jumps())
    assert len(rows)==56 and max(r["error"] for r in rows)<1.e-12
    assert all(r["direct"]<0 for r in rows)

def test_zero_span_control(audit83):
    r=next(audit83.scope())
    assert r["flux"]==pytest.approx(1.000039375876857,abs=1e-13)
