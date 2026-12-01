import numpy as np
from radiation_phylo.roef_connections import (
    fit_connections,population_connections,save_connections,load_connections)


def fixture():
    rng=np.random.default_rng(81713)
    x=rng.integers(0,4,(12,45),dtype=np.uint8)
    x[rng.random(x.shape)<.1]=4
    return x


def test_query_does_not_use_unread_bases_to_select_next_site():
    x=fixture();m=fit_connections(x)
    a=m.query(x[:1],budget=6)
    q=x[:1].copy();unread=np.setdiff1d(np.flatnonzero(q[0]<4),a['sites'][0])
    q[0,unread]=(q[0,unread]+1)%4
    b=m.query(q,budget=6)
    assert a['sites']==b['sites']
    np.testing.assert_allclose(a['weights'],b['weights'])


def test_population_replication_does_not_multiply_evidence():
    x=fixture();groups=np.arange(len(x)).astype(str)
    a=fit_connections(x,populations=groups)
    b=fit_connections(np.r_[x,x[:1],x[:1]],populations=np.r_[groups,groups[:1],groups[:1]])
    np.testing.assert_allclose(a.pool,b.pool)
    for budget in [8,None]:
        la,wa=population_connections(a,a.query(x[3:5],budget=budget))
        lb,wb=population_connections(b,b.query(x[3:5],budget=budget))
        assert la.tolist()==lb.tolist()
        np.testing.assert_allclose(wa,wb,atol=1e-12)


def test_unknown_calls_and_excluded_populations_supply_no_identity():
    x=fixture();groups=np.repeat(np.arange(6),2).astype(str)
    m=fit_connections(x,populations=groups)
    r=m.query(np.full_like(x[:2],4))
    assert not r['known'].any() and not r['weights'].any()
    r=m.query(x[:1],exclude_populations=['0'])
    assert np.all(r['weights'][0,:2]==0)
    assert np.isnan(r['log_evidence'][0,:2]).all()


def test_complete_adaptive_panel_equals_full_density_and_roundtrip(tmp_path):
    x=fixture();m=fit_connections(x)
    a=m.query(x[:2],budget=10000);b=m.query(x[:2],budget=None)
    np.testing.assert_allclose(a['weights'],b['weights'],atol=1e-12)
    np.testing.assert_allclose(a['log_evidence'],b['log_evidence'],atol=1e-12)
    path=tmp_path/'model.npz';save_connections(path,m);c=load_connections(path).query(x[:2],budget=8)
    np.testing.assert_allclose(c['weights'],m.query(x[:2],budget=8)['weights'])
