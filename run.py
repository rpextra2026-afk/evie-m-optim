"""Run one neutral shard from the selected experimental scope."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--shard',default='shard-001');parser.add_argument('--device',choices=('cpu','cuda'),default='cuda');parser.add_argument('--seconds',type=int,default=37800);parser.add_argument('--output',type=Path);parser.add_argument('--resume',type=Path);args=parser.parse_args()
    manifest=ROOT/'manifests'/(args.shard+'.jsonl')
    if not manifest.is_file():parser.error('Unknown shard; see manifests/shards.json')
    if not 600<=args.seconds<=37800:parser.error('Runtime budget must be between 600 and 37800 seconds; scientific horizons remain unchanged')
    allowed={j['run_id'] for name in ('selected-science.jsonl',) for j in map(json.loads,(ROOT/'manifests'/name).read_text().splitlines()) if j['stage']!='tune'}
    records=list(map(json.loads,manifest.read_text().splitlines()))
    if any(j['run_id'] not in allowed for j in records if j['stage']!='tune'):parser.error('Manifest contains experiments outside the selected scope')
    resume=args.resume.resolve() if args.resume else None;output=(args.output or ROOT/'artifacts'/args.shard).resolve();os.chdir(ROOT);sys.path.insert(0,str(ROOT));os.environ['DDE_BACKEND']='pytorch';os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
    from pde_campaign.execution.worker import main as worker
    sys.argv=['worker','--device',args.device,'--manifest',str(manifest),'--data-lock',str(ROOT/'data-lock.json'),'--pinnacle',str(ROOT/'pinnacle'),'--output',str(output),'--seconds',str(args.seconds),'--export-period','1200']
    if resume:sys.argv+=['--resume',str(resume)]
    worker()
if __name__=='__main__':main()
