#!/usr/bin/env python
from __future__ import annotations
import argparse, os, queue, subprocess, sys, threading
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'experiments'/'run_experiment.py'

def jobs(suite, datasets):
    out=[]
    for ds in datasets:
        if suite=='diagnostic':
            out.append((ds,'comparison','legacy_oc_ndplvm','full'))
            for v in ['base_reproduction','slow_only','jump_only','hamiltonian_only','no_slow','no_jump','no_hamiltonian','full']:
                sn='main' if v=='full' else ('component' if v in {'slow_only','jump_only','hamiltonian_only'} else 'ablation')
                out.append((ds,sn,'tts_oc_ndplvm',v))
            for v in ['full_no_slow_gate','full_no_moment','full_no_jump_innovation','full_no_jump_sparsity']:
                out.append((ds,'mechanism','tts_oc_ndplvm',v))
        if suite in ('main','all'): out.append((ds,'main','tts_oc_ndplvm','full'))
        if suite in ('component','all'):
            for v in ['slow_only','jump_only','hamiltonian_only']:
                out.append((ds,'component','tts_oc_ndplvm',v))
        if suite in ('ablation','all','complete_ablation'):
            for v in ['no_slow','no_jump','no_hamiltonian','slow_jump']:
                out.append((ds,'ablation','tts_oc_ndplvm',v))
        if suite in ('mechanism','all','complete_ablation'):
            for v in ['full_no_slow_gate','full_no_moment','full_no_jump_innovation','full_no_jump_sparsity']:
                out.append((ds,'mechanism','tts_oc_ndplvm',v))
        if suite == 'complete_ablation':
            out.append((ds,'diagnostic','tts_oc_ndplvm','base_reproduction'))
            out.append((ds,'comparison','legacy_oc_ndplvm','full'))
            for v in ['slow_only','jump_only','hamiltonian_only']:
                out.append((ds,'component','tts_oc_ndplvm',v))
            out.append((ds,'main','tts_oc_ndplvm','full'))
        if suite in ('comparison','all'):
            for m in ['legacy_oc_ndplvm','ndplvm','dplvm','nplvr','pdtm','dbpsfa','dmvaer']:
                out.append((ds,'comparison',m,'full'))
        if suite=='auxiliary':
            for m in ['gru','lstm','tcn','transformer']:
                out.append((ds,'auxiliary',m,'full'))
    return out

def tag(ds,m,v,seed): return f'{ds}_H1_KNOWN_{m}_{v}_s{seed}'

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--suite',choices=['diagnostic','main','component','ablation','mechanism','complete_ablation','comparison','auxiliary','all'],default='all')
    ap.add_argument('--gpus',default='0,1,2,3,4,5')
    ap.add_argument('--datasets',default='REFORMER,HLT4,CO2ABS,CO2COMP',help='comma-separated active teacher dataset codes: REFORMER,HLT4,CO2ABS,CO2COMP')
    ap.add_argument('--seed',type=int,default=2048)
    ap.add_argument('--epochs',type=int,default=40)
    ap.add_argument('--force',action='store_true')
    ap.add_argument('--extra',nargs=argparse.REMAINDER,default=[])
    args=ap.parse_args()
    gpus=[x.strip() for x in args.gpus.split(',') if x.strip()]
    if not gpus: raise ValueError('No GPU ids supplied')
    datasets=[x.strip() for x in args.datasets.split(',') if x.strip()]
    q=queue.Queue()
    for j in jobs(args.suite,datasets):
        ds,sn,m,v=j
        metrics=ROOT/'result'/tag(ds,m,v,args.seed)/'metrics.csv'
        if metrics.exists() and not args.force:
            print(f'[resume-skip] {metrics.parent.name}',flush=True); continue
        q.put(j)
    fails=[]; lock=threading.Lock()
    def worker(gpu):
        while True:
            try: ds,sn,m,v=q.get_nowait()
            except queue.Empty: return
            t=tag(ds,m,v,args.seed)
            cmd=[sys.executable,str(RUN),'--dataset',ds,'--horizon','1','--suite',sn,'--model',m,'--variant',v,
                 '--seed',str(args.seed),'--device','cuda:0','--epochs',str(args.epochs),*args.extra]
            if args.force: cmd.append('--overwrite')
            env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=str(gpu); env.setdefault('OMP_NUM_THREADS','4')
            logs=ROOT/'result'/'_logs'; logs.mkdir(parents=True,exist_ok=True); lp=logs/f'{t}.log'
            print(f'[launch gpu={gpu}] {t} -> {lp}',flush=True)
            with lp.open('w',encoding='utf-8') as f:
                rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
            if rc:
                with lock: fails.append((t,gpu,rc,str(lp)))
                print(f'[FAILED gpu={gpu}] {t} rc={rc}',flush=True)
            else: print(f'[done gpu={gpu}] {t}',flush=True)
            q.task_done()
    th=[threading.Thread(target=worker,args=(g,),daemon=False) for g in gpus]
    [t.start() for t in th]; [t.join() for t in th]
    if fails:
        print('\nFAILED JOBS:',file=sys.stderr)
        for x in fails: print(x,file=sys.stderr)
        sys.exit(1)
    print('[done] requested jobs completed')

if __name__=='__main__': main()
