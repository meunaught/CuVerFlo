"""Run the existing grader in a temporary copy, preserving the answer key."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid
from .config import ConfigError
from .toolchain import require_verus


def environment(cfg):
    env=os.environ.copy()
    env['PYTHONPATH']=str(Path(__file__).resolve().parents[1])
    env['KBV_VERUS_DIR']=str(require_verus(cfg).dir)
    return env


def stop(child):
    if os.name=='posix':
        try: os.killpg(child.pid,signal.SIGKILL)
        except ProcessLookupError: pass
    else:
        subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True,timeout=15)
    child.wait(timeout=30)


def run(cfg,pack,submission,work,gpu=False,sanitizer=False):
    if sanitizer is True:
        results=[]
        for tool in ('memcheck','racecheck','synccheck','initcheck'):
            results.append((tool,run(cfg,pack,submission,work/tool,gpu,tool)))
        failed=next((r for _,r in results if r['outcome']!='PASS'),None)
        result=dict(failed or results[0][1])
        result['sanitizers']={tool:{k:v for k,v in r.items() if k!='record'} for tool,r in results}
        result['seconds']=sum(r['seconds'] for _,r in results)
        if not failed and all('record' in r for _,r in results):
            records=[r['record'] for _,r in results]
            if any(r.get('outcome')!='PASS' or r.get('ptx_sha256')!=records[0].get('ptx_sha256') for r in records):
                result.update(outcome='WORKER_FAILURE',detail='sanitizer PTX/worker record mismatch')
            else:
                result['record']=dict(records[0],case_runs=[r['cases'] for r in records])
        return result
    work=Path(work).resolve();work.mkdir(parents=True,exist_ok=False)
    nonce=uuid.uuid4().hex
    seconds=14400
    limit=32<<20
    start=time.monotonic();log=work/'worker.log'
    try:
        env=environment(cfg)
        if gpu:
            cmd=[sys.executable,'-m','kbv.eval_gpu_worker','--request',str((pack/'request.json').resolve()),
                 '--ptx',str((pack/'kernel.ptx').resolve()),'--nonce',nonce]
            if sanitizer:
                tool=env.get('KBV_COMPUTE_SANITIZER','compute-sanitizer')
                cmd=[tool,'--tool',sanitizer,'--error-exitcode','99']+(['--leak-check','full'] if sanitizer=='memcheck' else [])+cmd
        else:
            cmd=[sys.executable,'-m','kbv.eval_worker','--pack',str(pack.resolve()),'--submission',str(submission.resolve()),
                 '--workspace',str(work/'repo'),'--nonce',nonce]
        with log.open('wb') as stream:
            child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=stream,stderr=stream,env=env,cwd=work,
                                   start_new_session=os.name=='posix')
            outcome='COMPLETED'
            while child.poll() is None:
                if time.monotonic()-start>seconds or log.stat().st_size>limit:
                    outcome='TIMEOUT' if time.monotonic()-start>seconds else 'OUTPUT_LIMIT'
                    stop(child);break
                time.sleep(.1)
            child.wait(timeout=30)
        result={'outcome':outcome if outcome!='COMPLETED' else 'PASS' if child.returncode==0 else 'WORKER_FAILURE',
                'returncode':child.returncode,'seconds':time.monotonic()-start,'log':str(log),
                'boundary':'native-process'}
        if result['outcome']=='PASS':
            prefix='KBV_EVAL_RESULT:'+nonce+':'
            rows=[line[len(prefix):] for line in log.read_text(encoding='utf-8',errors='replace').splitlines() if line.startswith(prefix)]
            if len(rows)!=1: result.update(outcome='WORKER_FAILURE',detail='missing or ambiguous grading record')
            else:
                try: result['record']=json.loads(rows[0])
                except ValueError: result.update(outcome='WORKER_FAILURE',detail='malformed grading record')
        return result
    except (ConfigError,OSError,subprocess.TimeoutExpired) as err:
        return {'outcome':'INFRA_BLOCKED','detail':str(err),'seconds':time.monotonic()-start,'boundary':'native-process'}
