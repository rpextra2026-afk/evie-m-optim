"""Fetch only checksum-locked public dependencies and the selected reference inputs."""
import argparse,concurrent.futures,hashlib,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,default=ROOT/'manifests/selected-science.jsonl');p.add_argument('--source-only',action='store_true');args=p.parse_args();lock=json.loads((ROOT/'data-lock.json').read_text());records=list(map(json.loads,args.manifest.read_text().splitlines()));cases={j['case'] for j in records};wanted=dict(lock['sources'])
    if not args.source_only:
        for case in cases:
            if case in lock['cases']:wanted.update(lock['cases'][case]['reference_files'])
            elif not case.startswith(('manufactured_poisson/','forced_burgers/')):raise ValueError('Case has no locked public inputs: '+case)
    base='https://raw.githubusercontent.com/i207M/PINNacle/'+lock['commit']+'/'
    def one(item):
        name,sha=item;path=ROOT/'pinnacle'/name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==sha:return
        req=urllib.request.Request(base+name,headers={'User-Agent':'anonymous-reproduction'})
        with urllib.request.urlopen(req,timeout=120) as response:data=response.read()
        if hashlib.sha256(data).hexdigest()!=sha:raise ValueError('Public input checksum mismatch: '+name)
        path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp');temp.write_bytes(data);temp.replace(path)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(one,wanted.items()))
    print('Verified',len(wanted),'public files at the pinned upstream commit')
if __name__=='__main__':main()
