#!/usr/bin/env python
from __future__ import annotations
import argparse, csv, os, queue, subprocess, sys, threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'experiments' / 'run_experiment.py'


def tag(ds, model, variant, seed):
    return f'{ds}_H1_KNOWN_{model}_{variant}_s{seed}'


def load_jobs(path: Path):
    rows=[]
    with path.open(newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            rows.append({
                'dataset': r['dataset'], 'suite': r['suite'], 'model': r['model'],
                'variant': r['variant'], 'seed': int(r['seed']),
                'display_name': r.get('display_name',''),
            })
    return rows


def main():
    ap=argparse.ArgumentParser(description='Run an explicit experiment CSV matrix on multiple GPUs.')
    ap.add_argument('--matrix', required=True)
    ap.add_argument('--gpus', default='0,1,2,3,4,5')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--extra', nargs=argparse.REMAINDER, default=[])
    args=ap.parse_args()

    matrix=Path(args.matrix)
    if not matrix.is_absolute(): matrix=ROOT/matrix
    jobs=load_jobs(matrix)
    gpus=[x.strip() for x in args.gpus.split(',') if x.strip()]
    if not gpus: raise ValueError('No GPU ids supplied')

    q=queue.Queue()
    for j in jobs:
        metrics=ROOT/'result'/tag(j['dataset'],j['model'],j['variant'],j['seed'])/'metrics.csv'
        if metrics.exists() and not args.force:
            print(f'[resume-skip] {metrics.parent.name}', flush=True)
            continue
        q.put(j)

    fails=[]; lock=threading.Lock()
    def worker(gpu):
        while True:
            try: j=q.get_nowait()
            except queue.Empty: return
            t=tag(j['dataset'],j['model'],j['variant'],j['seed'])
            cmd=[sys.executable,str(RUN),'--dataset',j['dataset'],'--horizon','1',
                 '--suite',j['suite'],'--model',j['model'],'--variant',j['variant'],
                 '--seed',str(j['seed']),'--device','cuda:0','--epochs',str(args.epochs),*args.extra]
            if args.force: cmd.append('--overwrite')
            env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=str(gpu); env.setdefault('OMP_NUM_THREADS','4')
            logs=ROOT/'result'/'_logs'; logs.mkdir(parents=True,exist_ok=True); lp=logs/f'{t}.log'
            print(f'[launch gpu={gpu}] {t} {j["display_name"]} -> {lp}',flush=True)
            with lp.open('w',encoding='utf-8') as f:
                rc=subprocess.run(cmd,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
            if rc:
                with lock: fails.append((t,gpu,rc,str(lp)))
                print(f'[FAILED gpu={gpu}] {t} rc={rc}',flush=True)
            else:
                print(f'[done gpu={gpu}] {t}',flush=True)
            q.task_done()

    th=[threading.Thread(target=worker,args=(g,),daemon=False) for g in gpus]
    [t.start() for t in th]; [t.join() for t in th]
    if fails:
        print('\nFAILED JOBS:',file=sys.stderr)
        for x in fails: print(x,file=sys.stderr)
        sys.exit(1)
    print(f'[done] matrix completed: {matrix}')

if __name__=='__main__':
    main()
