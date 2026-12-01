"""Detached, low-priority, checkpoint-recoverable comparison supervisor."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
import psutil

from suite import OUT, ROOT, read, atomic_json, verify, summarize


# The venv's Windows launcher can introduce an extra console process. Launch
# the actual interpreter directly; PYTHONPATH already selects frozen sources.
PYTHON=Path(sys.base_prefix)/'python.exe'
PYTHONW=Path(sys.base_prefix)/'pythonw.exe'


def environment():
    env=os.environ.copy()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        env[key]='1'
    env.update(PYTHONPATH=os.pathsep.join([str(OUT/'source_snapshot/src'),str(ROOT/'.venv/Lib/site-packages')]),
        PYTHONUNBUFFERED='1',RADIATION_FAST_COMPARE_OUT=str(OUT))
    return env


def alive(record):
    try: return abs(psutil.Process(record['pid']).create_time()-record['created'])<1.
    except (psutil.NoSuchProcess,KeyError): return False


def descendants(pid):
    try:
        p=psutil.Process(pid); return [p]+p.children(recursive=True)
    except psutil.NoSuchProcess: return []


def terminate(pid):
    for p in reversed(descendants(pid)):
        try: p.kill()
        except (psutil.NoSuchProcess,psutil.AccessDenied): pass


def memory(pid):
    total=0.
    for p in descendants(pid):
        try: total+=p.memory_info().rss/1024**3
        except (psutil.NoSuchProcess,psutil.AccessDenied): pass
    return total


def queue():
    jobs=[]
    for spec in read(OUT/'protocol.json')['cases']:
        folder=OUT/'cases'/spec['name']
        for method,deps,timeout in [('inputs',(),120),('fast',(),1800),('region',('fast',),1800),('genes',('inputs',),1800),('astral',('genes',),1200),('caster',('inputs',),1200),('iqtree_jc',('inputs',),1200)]:
            jobs.append(dict(key=spec['name']+'.'+method,name=spec['name'],method=method,
                done=folder/f'{method}.DONE.json',dependencies=[folder/f'{d}.DONE.json' for d in deps],timeout=timeout))
    for spec in read(OUT/'protocol.json')['cases']:
        if spec['n']==24:
            folder=OUT/'cases'/spec['name'];method='random'
            jobs.append(dict(key=spec['name']+'.random',name=spec['name'],method=method,done=folder/'random.DONE.json',dependencies=[folder/'region.DONE.json'],timeout=1800))
    return jobs


def launch(workers,retry_failed=False):
    lock=OUT/'supervisor_identity.json'
    if lock.exists() and alive(read(lock)):
        print('Already running:',json.dumps(read(lock))); return
    if retry_failed:
        for task in queue():
            if task['done'].exists() and read(task['done'])['status']!='success':
                archive=task['done'].with_name(task['done'].name+'.previous.'+str(time.time_ns()))
                os.replace(task['done'],archive)
    watcher=OUT/'watchdog_identity.json'
    if watcher.exists() and alive(read(watcher)):
        print('Watchdog already running:',json.dumps(read(watcher))); return
    command=[str(PYTHONW if PYTHONW.exists() else PYTHON),
        str(OUT/'source_snapshot/research/adaptive_regional/watchdog.py'),'--out',str(OUT),'--workers',str(workers)]
    previous=read(OUT/'STATUS.json') if (OUT/'STATUS.json').exists() else {}
    atomic_json(OUT/'STATUS.json',dict(previous,status='resuming',updated=time.strftime('%Y-%m-%d %H:%M:%S')))
    flags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_NO_WINDOW
    with (OUT/'supervisor.log').open('a',encoding='utf8') as log:
        try:
            process=subprocess.Popen(command,cwd=ROOT,env=environment(),stdin=subprocess.DEVNULL,stdout=log,
                stderr=subprocess.STDOUT,close_fds=True,creationflags=flags|subprocess.CREATE_BREAKAWAY_FROM_JOB)
        except OSError:
            process=subprocess.Popen(command,cwd=ROOT,env=environment(),stdin=subprocess.DEVNULL,stdout=log,
                stderr=subprocess.STDOUT,close_fds=True,creationflags=flags)
    atomic_json(OUT/'launch.json',dict(pid=process.pid,launched=time.strftime('%Y-%m-%d %H:%M:%S'),
        command=command,detached=True,workers=workers,threads_per_job=1))
    print(json.dumps(dict(status='launched',pid=process.pid,status_file=str(OUT/'STATUS.json'))))


def run(workers):
    verify()
    lock=OUT/'supervisor_identity.json'
    if lock.exists() and alive(read(lock)): raise RuntimeError('Another supervisor is running')
    identity=dict(pid=os.getpid(),created=psutil.Process().create_time()); atomic_json(lock,identity)
    try: psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except (psutil.AccessDenied,AttributeError): pass
    tasks=queue(); active=[]; logs=OUT/'logs'; logs.mkdir(exist_ok=True)
    # If an earlier supervisor crashed while its own workers survived, stop
    # only those verified experiment workers before restarting their caches.
    if (OUT/'STATUS.json').exists():
        for entry in read(OUT/'STATUS.json').get('active',[]):
            try:
                prior=psutil.Process(entry['pid']); command=' '.join(prior.cmdline())
                if str(OUT/'source_snapshot') in command and '--case' in command:
                    terminate(prior.pid)
            except (psutil.NoSuchProcess,psutil.AccessDenied): pass
    # A worker terminated by OS shutdown is retried; completed steps are retained.
    for task in tasks:
        if task['done'].exists() and read(task['done'])['status']=='interrupted': task['done'].unlink()
    while True:
        running={e['task']['key'] for e in active}
        pending=[j for j in tasks if not j['done'].exists() and j['key'] not in running]
        for task in list(pending):
            failed=[p for p in task['dependencies'] if p.exists() and read(p)['status']!='success']
            if failed:
                atomic_json(task['done'],dict(status='dependency_failed',case=task['name'],method=task['method'],
                    seconds=0.,dependencies=[str(p) for p in failed])); pending.remove(task)
        free=psutil.virtual_memory().available/1024**3
        while len(active)<workers and free>=3.:
            task=next((j for j in pending if all(p.exists() and read(p)['status']=='success' for p in j['dependencies'])),None)
            if task is None: break
            pending.remove(task); command=[str(PYTHON),str(Path(__file__).with_name('suite.py')),
                'job','--case',task['name'],'--method',task['method']]
            stream=(logs/(task['key']+'.log')).open('a',encoding='utf8')
            p=subprocess.Popen(command,cwd=ROOT,env=environment(),stdin=subprocess.DEVNULL,stdout=stream,
                stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
            try: psutil.Process(p.pid).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            except (psutil.NoSuchProcess,psutil.AccessDenied): pass
            active.append(dict(task=task,process=p,stream=stream,start=time.time(),peak=0.,paused=False,pause_seconds=0.))
            print('START',task['key'],p.pid,flush=True); free-=1.5
        changed=False
        for e in list(active):
            p=e['process']; elapsed=time.time()-e['start']; e['peak']=max(e['peak'],memory(p.pid))
            if elapsed-e['pause_seconds']>e['task']['timeout']:
                terminate(p.pid); atomic_json(e['task']['done'],dict(status='timeout',case=e['task']['name'],
                    method=e['task']['method'],seconds=elapsed,checkpoint='Candidate and per-gene caches retained'))
            if p.poll() is None: continue
            e['stream'].close()
            if not e['task']['done'].exists():
                atomic_json(e['task']['done'],dict(status='interrupted',case=e['task']['name'],method=e['task']['method'],
                    seconds=elapsed,returncode=p.returncode,checkpoint='Fine checkpoints retained; retry on resume'))
            result=read(e['task']['done']); result['resource_measurement']=dict(peak_process_tree_rss_gb=e['peak'],
                wall_seconds=elapsed,pause_seconds=e['pause_seconds'],threads=1)
            atomic_json(e['task']['done'],result); active.remove(e); changed=True
            print('END',e['task']['key'],result['status'],round(elapsed),flush=True)
        if changed:
            try: summarize()
            except Exception:
                atomic_json(OUT/'summary_error.json',dict(error=traceback.format_exc(),updated=time.strftime('%Y-%m-%d %H:%M:%S')))
        free=psutil.virtual_memory().available/1024**3
        if free<1.2 and len(active)>1 and not active[-1]['paused']:
            for p in reversed(descendants(active[-1]['process'].pid)):
                try: p.suspend()
                except (psutil.NoSuchProcess,psutil.AccessDenied): pass
            active[-1]['paused']=True
        for e in active:
            if not e['paused']: continue
            e['pause_seconds']+=2.
            if free>3. or len(active)==1:
                for p in descendants(e['process'].pid):
                    try: p.resume()
                    except (psutil.NoSuchProcess,psutil.AccessDenied): pass
                e['paused']=False
        if free<.6 and active:
            e=active[-1]; atomic_json(e['task']['done'],dict(status='memory_limit',case=e['task']['name'],method=e['task']['method'],
                seconds=time.time()-e['start'],checkpoint='Retained; retry with --retry-failed at lower concurrency')); terminate(e['process'].pid)
        finished=[j for j in tasks if j['done'].exists()]
        atomic_json(OUT/'STATUS.json',dict(status='running' if len(finished)<len(tasks) or active else 'complete',
            pid=os.getpid(),updated=time.strftime('%Y-%m-%d %H:%M:%S'),workers=workers,total=len(tasks),finished=len(finished),
            success=sum(read(j['done'])['status']=='success' for j in finished),available_memory_gb=free,
            active=[dict(job=e['task']['key'],pid=e['process'].pid,wall_seconds=time.time()-e['start'],peak_rss_gb=e['peak'],paused=e['paused']) for e in active]))
        if len(finished)==len(tasks) and not active: break
        time.sleep(2)
    summarize(); print('COMPLETE',flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['launch','run','status'])
    p.add_argument('--workers',type=int,choices=[1,2],default=2); p.add_argument('--retry-failed',action='store_true'); a=p.parse_args()
    if a.command=='launch': launch(a.workers,a.retry_failed)
    elif a.command=='run': run(a.workers)
    else: print((OUT/'STATUS.json').read_text(encoding='utf8'))


if __name__=='__main__': main()
