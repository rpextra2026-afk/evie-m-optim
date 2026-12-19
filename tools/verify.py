"""Offline integrity, anonymity, optimizer, and checkpoint replay checks."""
import ast,hashlib,json,re,sys,tempfile
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
def main():
    forbidden=[re.compile(r'KGAT_[A-Za-z0-9_-]{12,}'),re.compile(r'/(?:Users|home)/[A-Za-z0-9_.-]+/'),re.compile(r'-----BEGIN [A-Z ]*PRIVATE KEY-----')]
    files=[p for p in ROOT.rglob('*') if p.is_file() and p.suffix not in ('.pyc',)]
    for path in files:
        if any(part in ('.git','__pycache__','artifacts','pinnacle') for part in path.relative_to(ROOT).parts):continue
        if path.suffix=='.py':ast.parse(path.read_text())
        text=path.read_text()
        for pattern in forbidden:
            if pattern.search(text):raise AssertionError('Identifying path or credential pattern in '+str(path.relative_to(ROOT)))
    from pde_campaign.execution.worker import signed_manifest
    from pde_campaign.execution.package import source_hash
    manifests=sorted((ROOT/'manifests').glob('*.jsonl'))+sorted((ROOT/'design').glob('*.jsonl'))
    for path in manifests:signed_manifest(path)
    scope=json.loads((ROOT/'SCOPE.json').read_text());assert scope['source_hash']==source_hash()
    selected=[j for j in map(json.loads,(ROOT/'manifests/selected-science.jsonl').read_text().splitlines()) if j['stage']!='tune']
    assert len(selected)==scope['scientific_configurations']==312
    shards=json.loads((ROOT/'manifests/shards.json').read_text())
    ids=[r for shard in shards for r in shard['run_ids']]
    assert len(shards)==scope['execution_shards']==49
    assert len(ids)==len(set(ids))==312
    assert set(ids)=={j['run_id'] for j in selected}
    import torch
    from pde_campaign.execution.preflight import canonical
    from pde_campaign.execution.training import Run
    torch.set_num_threads(1)
    for dtype in (torch.float32,torch.float64):
        for k in (2,3):canonical('cpu',dtype,k)
    # Engineering-only tiny manufactured problem: actual optimizer/RNG checkpoint replay.
    job=dict(case='manufactured_poisson/3',method='Evie-M',dtype='float64',lr=.003,preference=[.5,.5],width=8,depth=2,fourier=False,batch=16,seed=71,stage='tune',tier='engineering',run_id='engineering-only',steps=12,milestones=[0,12],audit_draws=0)
    with tempfile.TemporaryDirectory(prefix='anonymous-check-') as temporary:
        base=Path(temporary);a=Run(job,base/'continuous','cpu',ROOT/'pinnacle');b=Run(job,base/'resume','cpu',ROOT/'pinnacle')
        for _ in range(10):a.update();b.update()
        b.checkpoint();restored=Run(job,base/'resume','cpu',ROOT/'pinnacle');assert restored.restore() and restored.step==10
        for _ in range(2):a.update();restored.update()
        for left,right in zip(a.params,restored.params):torch.testing.assert_close(left,right,rtol=0,atol=0)
        assert a.calls==restored.calls and a.examples==restored.examples and a.step==restored.step==12
        for left,right in zip(a.streams,restored.streams):assert torch.equal(left.get_state(),right.get_state())
    result=dict(passed=True,scientific_configurations=312,anonymous_shards=49,manifests_verified=len(manifests),source_hash=source_hash(),canonical_cpu_checks='float32/float64, K=2/K=3',checkpoint_replay='exact CPU parameters, RNG streams and work counters after restore',credential_and_personal_path_scan='passed',scientific_benchmark_claims='not evaluated by this engineering check',torch=torch.__version__)
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
