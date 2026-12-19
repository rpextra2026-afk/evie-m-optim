"""Select configurations using a validated, full-horizon evaluation ledger."""
import argparse,csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('ledger',type=Path);p.add_argument('--output',type=Path,default=ROOT/'manifests/completed-science.jsonl');a=p.parse_args()
    with a.ledger.open() as f:valid={r['run_id'] for r in csv.DictReader(f) if r.get('verified_full_result','').lower()=='true'}
    records={j['run_id']:j for n in ('selected-science.jsonl',) for j in map(json.loads,(ROOT/'manifests'/n).read_text().splitlines())};science=[j for j in records.values() if j['stage']!='tune' and j['run_id'] in valid];keys={j['tune_key'] for j in science};trials=[j for j in records.values() if j['stage']=='tune' and j['tune_key'] in keys];raw=''.join(json.dumps(j,sort_keys=True,separators=(',',':'))+'\n' for j in trials+science).encode();a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_bytes(raw);a.output.with_suffix('.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n');print('Exported',len(science),'validated full-horizon scientific configurations')
if __name__=='__main__':main()
