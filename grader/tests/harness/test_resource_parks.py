"""A resource assessment may stop work, but can never confer acceptance."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from kbv import stages as S,entrybuild,config
from kbv.config import ConfigError

ROOT=Path(__file__).resolve().parents[2]
CFG=config.Config(ROOT)

@pytest.fixture
def parked_entry(tmp_path,monkeypatch):
    d=tmp_path/'L1-999-example';d.mkdir()
    (d/'manifest.toml').write_text('[status]\nvalue="IN-PROGRESS"\nstage="S2"\nclaims=[]\nopen=["not frozen"]\n')
    e=entrybuild.Entry(d);records=[]
    def write(cfg,e,stage,result,details):
        record={'stage':stage,'result':result,'details':details,'sources':{'provenance/reference.py':None}}
        (e.dir/'evidence').mkdir(exist_ok=True)
        (e.dir/'evidence'/f'{stage}.json').write_text(json.dumps(record))
        records.append(record)
    monkeypatch.setattr(S,'write_evidence',write)
    monkeypatch.setattr(S.ENT,'ledger',lambda cfg:None)
    return e,records

def test_park_keeps_missing_checks_and_blocks_acceptance(parked_entry,monkeypatch):
    e,records=parked_entry
    assert S.park(CFG,e,100,50,'original inputs exceed capacity',log=lambda *_:None)==S.BLOCKED
    assert records[-1]['result']==S.BLOCKED
    import tomllib
    status=tomllib.loads((e.dir/'manifest.toml').read_text())['status']
    assert status['claims']==[] and status['resource_parked']
    assert 'not frozen' in status['open']
    monkeypatch.setattr(S,'_entry_gates',lambda *a:pytest.fail('park cannot reach acceptance gates'))
    assert S.accept(CFG,e,log=lambda *_:None)=='IN-PROGRESS'

def test_unpark_does_not_accept(parked_entry):
    e,records=parked_entry
    S.park(CFG,e,100,50,'bound',log=lambda *_:None)
    assert S.unpark(CFG,e,'resources reassessed',log=lambda *_:None)==S.PASS
    assert S.resource_park(e) is None
    import tomllib
    assert tomllib.loads((e.dir/'manifest.toml').read_text())['status']['value']=='IN-PROGRESS'

@pytest.mark.parametrize('required,available,reason',[(50,50,'equal'),(49,50,'fits'),(100,0,'invalid'),(100,50,'')])
def test_invalid_park_is_rejected_without_writes(parked_entry,required,available,reason):
    e,records=parked_entry
    with pytest.raises(ConfigError):S.park(CFG,e,required,available,reason)
    assert records==[]

def test_regenerate_does_not_execute_parked_workloads(parked_entry,monkeypatch):
    e,records=parked_entry
    S.park(CFG,e,100,50,'bound',log=lambda *_:None)
    monkeypatch.setattr(S.EB,'entries',lambda cfg:[e])
    for name in ['spec_check','run_verify','gpu_test','mutate','v1']:
        monkeypatch.setattr(S,name,lambda *a,**k:pytest.fail('parked workload executed'))
    assert S.regenerate(CFG,log=lambda *_:None)


def test_checks_only_regeneration_never_accepts(tmp_path,monkeypatch):
    e=SimpleNamespace(dir=tmp_path/'L1-999-example',has_code=lambda:True)
    monkeypatch.setattr(S.EB,'entries',lambda cfg:[e])
    for name in ['spec_check','run_verify','gpu_test','mutate','v1']:
        monkeypatch.setattr(S,name,lambda *a,**k:S.PASS)
    from kbv import adapters
    monkeypatch.setattr(adapters,'load_adapter',lambda d:SimpleNamespace(EXHAUSTIVE_UNARY=False))
    monkeypatch.setattr(S,'accept',lambda *a,**k:pytest.fail('checks-only accepted an entry'))
    assert S.regenerate(CFG,log=lambda *_:None,checks_only=True)
    monkeypatch.setattr(S,'v1',lambda *a,**k:S.FAIL)
    assert not S.regenerate(CFG,log=lambda *_:None,checks_only=True)


def test_lint_draft_checks_existing_sources_but_build_stays_gated(tmp_path,monkeypatch):
    from kbv import commands
    e=entrybuild.Entry(tmp_path/'L1-999-example')
    e.spec.root.parent.mkdir(parents=True)
    e.spec.root.write_text('verus! { pub open spec fn pre()->bool {true} }')
    monkeypatch.setattr(commands,'code_entries',lambda cfg:[e])
    cfg=SimpleNamespace(root=tmp_path,data={})
    assert commands.lint_files(cfg)==[e.spec.root]
    with pytest.raises(ConfigError,match='public contract'):
        entrybuild.build_device(CFG,e)


def test_resource_stage_can_record_an_imported_entry_without_code(parked_entry,monkeypatch):
    from kbv import commands
    e,records=parked_entry
    monkeypatch.setattr(commands.entries,'entry_dir',lambda cfg,tid:e.dir)
    args=SimpleNamespace(id=999)
    run=commands._stage(lambda cfg,e,a:S.park(cfg,e,100,50,'input bound'),require_code=False)
    assert run(args,CFG)==1
    assert records[-1]['result']==S.BLOCKED
    with pytest.raises(ConfigError,match='no spec/spec.rs'):
        commands._entry(CFG,999)


def test_park_preserves_stale_results_as_history_and_never_as_passes(parked_entry,monkeypatch):
    e,records=parked_entry
    old={'stage':'v1_original','result':S.FAIL,'details':{'counterexample':'retained'},'sources':{}}
    (e.dir/'evidence').mkdir()
    (e.dir/'evidence/v1_original.json').write_text(json.dumps(old))
    monkeypatch.setattr(S,'stale',lambda *a:True)
    S.park(CFG,e,100,50,'original input and reference output exceed capacity',log=lambda *_:None)
    current=S.read_evidence(e,'v1_original')
    assert current['result']==S.SKIP
    assert current['details']['previous_evidence']==old
    assert 'not rerun' in current['details']['reason']
    S.park(CFG,e,100,50,'same bound',log=lambda *_:None)
    assert S.read_evidence(e,'v1_original')['details']['previous_evidence']==old
    S.unpark(CFG,e,'new capacity',log=lambda *_:None)
    reasons=[];blocked=[]
    monkeypatch.setattr(S,'stale',lambda *a:False)
    S._check_evidence(CFG,e,'v1_original',reasons,blocked)
    assert reasons and 'SKIP' in reasons[0]


def test_device_repository_check_reports_drafts_and_rejects_missing_accepted_sources(parked_entry,monkeypatch):
    from kbv import commands
    e,records=parked_entry
    monkeypatch.setattr(commands.device,'available',lambda cfg:(True,''))
    monkeypatch.setattr(commands,'kernel_files',lambda cfg:[])
    monkeypatch.setattr(commands,'code_entries',lambda cfg:[e])
    status,detail=commands.step_device(CFG)
    assert status=='PASS' and 'draft, device build not run' in detail
    man=(e.dir/'manifest.toml').read_text().replace('IN-PROGRESS','ACCEPTED')
    (e.dir/'manifest.toml').write_text(man)
    with pytest.raises(ConfigError,match='accepted entry missing'):
        commands.step_device(CFG)


@pytest.mark.parametrize('previous,child_result,exit_code,expected',[
    (None,None,1,S.FAIL),(S.PASS,None,1,S.FAIL),
    (None,S.PASS,0,S.PASS),(None,S.BLOCKED,1,S.BLOCKED),
    (None,S.FAIL,0,S.FAIL),
])
def test_isolated_stage_requires_a_fresh_consistent_child_result(parked_entry,monkeypatch,previous,child_result,exit_code,expected):
    e,records=parked_entry
    monkeypatch.setattr(S,'stale',lambda *a:False)
    if previous:S.write_evidence(CFG,e,'gpu_test',previous,{})
    def run(args,**kwargs):
        assert args[-1]=='--exhaustive' and args[-3:-1]==['test','999']
        if child_result:S.write_evidence(CFG,e,'gpu_test',child_result,{})
        return SimpleNamespace(returncode=exit_code,stdout='child output',stderr='')
    monkeypatch.setattr(S.subprocess,'run',run)
    assert S._isolated_evidence_stage(CFG,e,'gpu_test',exhaustive=True)==expected
    assert S.read_evidence(e,'gpu_test')['result']==expected


@pytest.mark.parametrize('exit_code,complete,expected',[
    (-11,False,S.FAIL),(3221225477,False,S.FAIL),
    (1,False,S.FAIL),(0,False,S.FAIL),
    (-11,True,S.FAIL),(1,True,S.BLOCKED),(2,True,S.BLOCKED),
])
def test_interrupted_cuda_cleanup_record_is_not_infrastructure_success(parked_entry,monkeypatch,exit_code,complete,expected):
    e,records=parked_entry
    monkeypatch.setattr(S,'stale',lambda *a:False)
    def run(*args,**kwargs):
        S.write_evidence(CFG,e,'gpu_test',S.BLOCKED,{'stage_complete':complete,'reason':'pending' if not complete else 'CUDA unavailable'})
        return SimpleNamespace(returncode=exit_code,stdout='',stderr='')
    monkeypatch.setattr(S.subprocess,'run',run)
    assert S._isolated_evidence_stage(CFG,e,'gpu_test')==expected
    assert S.read_evidence(e,'gpu_test')['result']==expected
