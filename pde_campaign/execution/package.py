"""Hash the self-contained anonymous source snapshot."""
from pathlib import Path
from pde_campaign.execution.io import digest,identity
HERE=Path(__file__).resolve().parents[2]
def source_paths():
    package=HERE/'pde_campaign'
    local=[p for p in package.rglob('*') if p.is_file() and (p.suffix=='.py' or p.name.endswith('_LICENSE'))]
    fixed=[HERE/'evie_m.py',HERE/'revision/current_projected/optimizer.py',HERE/'revision/current_projected/gate.py']
    return sorted(local+fixed)
def source_hash():
    return identity({str(p.relative_to(HERE)):digest(p) for p in source_paths()})
