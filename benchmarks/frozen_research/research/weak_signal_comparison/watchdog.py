"""Console-free supervisor recovery; deliberately does not import NumPy/MKL."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import time
import psutil


def read(path):
    try: return json.loads(Path(path).read_text(encoding='utf8'))
    except (OSError,ValueError): return {}


def write(path,value):
    path=Path(path); temp=path.with_name(path.name+f'.{os.getpid()}.part')
    with temp.open('w',encoding='utf8') as f:
        json.dump(value,f,ensure_ascii=False); f.flush(); os.fsync(f.fileno())
    for attempt in range(20):
        try: os.replace(temp,path); return
        except PermissionError:
            if attempt==19: raise
            time.sleep(.1)


def alive(record):
    try: return abs(psutil.Process(record['pid']).create_time()-record['created'])<1.
    except (psutil.NoSuchProcess,KeyError): return False


def run(out,workers):
    out=Path(out); identity=out/'watchdog_identity.json'
    if alive(read(identity)): return
    write(identity,dict(pid=os.getpid(),created=psutil.Process().create_time()))
    try: psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except psutil.AccessDenied: pass
    env=os.environ.copy()
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        env[key]='1'
    env.update(PYTHONPATH=os.pathsep.join([str(out/'source_snapshot/src'),str(out.parent.parent/'.venv/Lib/site-packages')]),
        PYTHONUNBUFFERED='1',RADIATION_FAST_COMPARE_OUT=str(out))
    interpreter=Path(sys.base_prefix)/'pythonw.exe'
    if not interpreter.exists(): interpreter=Path(sys.base_prefix)/'python.exe'
    script=out/'source_snapshot/research/weak_signal_comparison/background.py'
    root=out.parent.parent; starts=[]
    while True:
        if (out/'STOP_REQUESTED').exists():
            write(out/'watchdog_status.json',dict(status='stopped_by_request',pid=os.getpid())); return
        state=read(out/'STATUS.json')
        supervisor_alive=alive(read(out/'supervisor_identity.json'))
        if not supervisor_alive and state.get('status')=='complete':
            write(out/'watchdog_status.json',dict(status='complete',pid=os.getpid())); return
        if not supervisor_alive:
            starts=[t for t in starts if time.time()-t<600]
            if len(starts)>=3:
                write(out/'watchdog_status.json',dict(status='restart_backoff',pid=os.getpid(),recent_restarts=len(starts)))
                time.sleep(30); continue
            command=[str(interpreter),str(script),'run','--workers',str(workers)]
            with (out/'supervisor.log').open('a',encoding='utf8') as log:
                log.write('\nWATCHDOG_START '+time.strftime('%Y-%m-%d %H:%M:%S')+'\n'); log.flush()
                process=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP,close_fds=True)
            starts.append(time.time())
            write(out/'watchdog_status.json',dict(status='supervisor_launched',pid=os.getpid(),supervisor_pid=process.pid,
                recent_restarts=len(starts),updated=time.strftime('%Y-%m-%d %H:%M:%S')))
        else:
            write(out/'watchdog_status.json',dict(status='watching',pid=os.getpid(),
                supervisor_pid=read(out/'supervisor_identity.json').get('pid'),updated=time.strftime('%Y-%m-%d %H:%M:%S')))
        time.sleep(15)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); p.add_argument('--workers',type=int,choices=[1,2],default=2)
    args=p.parse_args(); run(args.out,args.workers)
