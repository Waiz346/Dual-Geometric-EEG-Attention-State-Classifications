"""Run the frozen primary protocol in isolated participant shards, then verify/merge.

This changes execution scheduling only, not any training or evaluation rule.
Use the documented bundled environment. Three local processes, four threads each.
"""
from __future__ import annotations
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

SCRIPT_DIR=Path(__file__).resolve().parent
ROOT=SCRIPT_DIR.parents[1] if (SCRIPT_DIR.parents[1]/'EEG Data').exists() else SCRIPT_DIR
DEST=ROOT/'training_results/primary'
SHARDS=ROOT/'training_results/shards'
LOGS=ROOT/'tmp/primary_shards'
ENV=os.environ.copy()
ENV.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',CUBLAS_WORKSPACE_CONFIG=':4096:8')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2),encoding='utf-8')

def worker(subject):
    output=SHARDS/f'subject_{subject}'
    log=LOGS/f'subject_{subject}.log'
    command=[sys.executable,str(SCRIPT_DIR/'loso_training_pipeline.py'),'--run','--device','cpu','--threads','4',
             '--subjects',str(subject),'--output',str(output),'--resume']
    with log.open('a',encoding='utf-8') as stream:
        process=subprocess.Popen(command,cwd=ROOT,env=ENV,stdout=stream,stderr=subprocess.STDOUT,
                                 creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        write(LOGS/f'subject_{subject}_process.json',dict(pid=process.pid,command=command,started_utc=time.time()))
        print(f'Started participant {subject}, PID {process.pid}, log {log}',flush=True)
        result=process.wait()
    write(LOGS/f'subject_{subject}_exit.json',dict(exit_code=result,finished_utc=time.time()))
    if result:
        raise RuntimeError(f'Participant {subject} exited {result}; inspect {log}')
    print(f'Completed participant {subject}',flush=True)
    return subject

def merge():
    manifests=[]
    for subject in range(1,6):
        source=SHARDS/f'subject_{subject}/definitive/primary'
        manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
        if manifest['config']['smoke'] or manifest['config']['seeds'] != [2026,2027,2028]:
            raise ValueError('Unexpected smoke or seed configuration')
        if manifest['code_sha256'] != sha(SCRIPT_DIR/'loso_training_pipeline.py'):
            raise ValueError('Experiment code changed after launch')
        manifests.append(manifest)
        expected={(c,m,s) for c in ['zero_calibration','calibrated'] for m in
                  ['amplitude_only','covariance_only','fused_euclidean','fused_poincare'] for s in [2026,2027,2028]}
        found=set()
        for marker in source.glob('*/*/seed_*/subject_*/metrics.json'):
            run=json.loads(marker.read_text(encoding='utf-8'))
            if run['signature'] != manifest['signature'] or run['held_out_subject'] != subject:
                raise ValueError(f'Unmatched shard result {marker}')
            found.add((run['condition'],run['model_name'],run['seed']))
            for name in ['model.pt','transforms.npz','predictions.npz']:
                if not (marker.parent/name).is_file():
                    raise ValueError(f'Missing {name} in {marker.parent}')
        if found != expected:
            raise ValueError(f'Incomplete participant {subject}: {len(found)}/24')
    if len({m['signature'] for m in manifests}) != 1:
        raise ValueError('Shard manifests differ; refusing merge')
    DEST.mkdir(parents=True,exist_ok=True)
    if (DEST/'manifest.json').exists():
        if json.loads((DEST/'manifest.json').read_text())['signature'] != manifests[0]['signature']:
            raise ValueError('Destination manifest differs')
    reference=SHARDS/'subject_1/definitive/primary'
    for path in reference.iterdir():
        if path.is_file() and path.name not in ['summary.json','execution_request.json'] and path.suffix != '.csv':
            destination=DEST/path.name
            if destination.exists() and sha(path)!=sha(destination):
                raise ValueError(f'Conflicting shared artifact {path.name}')
            if not destination.exists():
                shutil.copy2(path,destination)
    for subject in range(1,6):
        source=SHARDS/f'subject_{subject}/definitive/primary'
        for marker in source.glob('*/*/seed_*/subject_*/metrics.json'):
            target=DEST/marker.parent.relative_to(source)
            if target.exists():
                for path in marker.parent.iterdir():
                    if (target/path.name).exists() and sha(path)!=sha(target/path.name):
                        raise ValueError(f'Conflicting completed artifact {target/path.name}')
            shutil.copytree(marker.parent,target,dirs_exist_ok=True)
    write(DEST/'shard_execution.json',dict(scope='Full primary; scheduling-only participant isolation',
        workers=3,threads_per_worker=4,manifest_signature=manifests[0]['signature'],
        source_shards=[str(SHARDS/f'subject_{s}') for s in range(1,6)],
        completed_final_fits=120,completed_inner_fits=480,orchestrator_sha256=sha(__file__)))
    subprocess.run([sys.executable,str(SCRIPT_DIR/'loso_training_pipeline.py'),'--aggregate','--output',
                    str(ROOT/'training_results')],cwd=ROOT,env=ENV,check=True)
    subprocess.run([sys.executable,str(SCRIPT_DIR.parent/'03_evaluation'/'objective_evaluation.py'),'--results',str(DEST),
                    '--output',str(ROOT/'evaluation_results')],cwd=ROOT,env=ENV,check=True)

if __name__=='__main__':
    LOGS.mkdir(parents=True,exist_ok=True)
    write(LOGS/'launch.json',dict(started_utc=time.time(),engine_sha256=sha(SCRIPT_DIR/'loso_training_pipeline.py'),
        supervisor_pid=os.getpid(),workers=3,threads_per_worker=4,
        protocol='primary',scope='5 participants, 3 seeds, 4 models, 2 calibration conditions'))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(worker,range(1,6)))
    merge()
    write(LOGS/'complete.json',dict(completed_utc=time.time(),final_fits=120,inner_fits=480))
    print('FULL PRIMARY COMPLETE: 120 final fits, 480 inner fits; merged and objective reports generated.',flush=True)
