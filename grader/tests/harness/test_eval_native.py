"""Native grading uses the construction toolchain and preserves its inputs."""
from pathlib import Path
import pytest

from kbv import eval_native


def test_loading_packed_lint_never_mutates_pack(tmp_path,monkeypatch):
    import shutil,sys
    from kbv.commands import load_lint
    from kbv.config import Config
    root=Path(__file__).resolve().parents[2]
    (tmp_path/'lint').mkdir()
    shutil.copyfile(root/'lint/kernel_lint.py',tmp_path/'lint/kernel_lint.py')
    monkeypatch.setattr(sys,'dont_write_bytecode',False)
    before={p.relative_to(tmp_path):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    load_lint(Config(tmp_path))
    after={p.relative_to(tmp_path):p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    assert before==after


def test_native_missing_executable_records_infrastructure(monkeypatch,tmp_path):
    from kbv.config import Config
    def missing(*a,**kw): raise FileNotFoundError('pinned runtime unavailable')
    monkeypatch.setattr(eval_native.subprocess,'Popen',missing)
    monkeypatch.setattr(eval_native,'environment',lambda cfg: {})
    result=eval_native.run(Config(tmp_path),tmp_path,tmp_path,tmp_path/'run')
    assert result['outcome']=='INFRA_BLOCKED'
    assert result['boundary']=='native-process'


def test_native_runs_all_four_sanitizers_and_preserves_failure(monkeypatch,tmp_path):
    original=eval_native.run;seen=[]
    def one(cfg,pack,submission,work,gpu=False,sanitizer=False):
        seen.append(sanitizer)
        return {'outcome':'WORKER_FAILURE' if sanitizer=='racecheck' else 'PASS','seconds':1}
    monkeypatch.setattr(eval_native,'run',one)
    result=original(None,tmp_path,tmp_path,tmp_path/'sanitizer',gpu=True,sanitizer=True)
    assert seen==['memcheck','racecheck','synccheck','initcheck']
    assert result['outcome']=='WORKER_FAILURE'
    assert result['sanitizers']['racecheck']['outcome']=='WORKER_FAILURE'


@pytest.mark.parametrize('condition',['E3','E1-E'])
def test_known_good_kernel_bootstraps_clean_host_and_device_workspace(condition, monkeypatch):
    """Accepted kernels survive dependency rebuilds and fresh host/device setup."""
    import shutil,uuid
    from kbv.config import Config
    from kbv import entrybuild as EB,evaluate,eval_worker,toolchain
    cfg=Config(Path(__file__).resolve().parents[2])
    if toolchain.locate_verus(cfg) is None:
        pytest.skip('pinned Verus unavailable for native worker integration')
    # The production native runner supplies the selected toolchain to the
    # isolated workspace; calling grade directly needs the same environment.
    monkeypatch.setenv('KBV_VERUS_DIR', str(toolchain.require_verus(cfg).dir))
    ok,why=toolchain.rust_available(cfg.rust_toolchain_version,cfg.device_target)
    if not ok:pytest.skip(why)
    e=next(e for e in EB.entries(cfg) if e.id==1)
    pack=evaluate.pack(cfg,e,condition,development=True)
    root=cfg.build/'eval/native-regression'/uuid.uuid4().hex
    candidate=root/'candidate';candidate.mkdir(parents=True)
    shutil.copyfile(e.kernel.root,candidate/'kernel.rs')
    if condition=='E1-E':shutil.copyfile(e.spec.root,candidate/'spec.rs')
    result=eval_worker.grade(pack,candidate,root/'fresh-workspace')
    assert result['axes']['kernel_reference']['outcome']=='PROVED'
    if condition=='E1-E':
        assert result['axes']['spec_formal']['verdict']=='EQUIVALENT'
        assert result['axes']['kernel_submitted_spec']['outcome']=='PROVED'
    assert result['axes']['build']['outcome']=='PASS'
    assert result['axes']['ptx']['outcome']=='PASS'
    assert result['device_artifact']['sha256']==result['axes']['ptx']['sha256']
    # The check itself must not add bytecode or change the immutable pack.
    evaluate.read_pack(pack)
