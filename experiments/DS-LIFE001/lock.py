import hashlib, json, subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
FILES=['experiments/DS-LIFE001/experiment.py','experiments/DS-LIFE001/config.json',
       'experiments/DS-LIFE001/PROTOCOL.md','experiments/DS-LIFE001/test_experiment.py',
       'experiments/DS-LIFE001/summarize.py','experiments/DS-LIFE001/lock.py','digital_seed/local_mixture.py','digital_seed/lifelong.py']
def sha(b): return hashlib.sha256(b.replace(b'\r\n',b'\n')).hexdigest()
def verify():
    manifest=json.loads((HERE/'manifest.json').read_text(encoding='utf8'))
    for f in FILES+['experiments/DS-LIFE001/manifest.json']:
        disk=sha((ROOT/f).read_bytes())
        committed=sha(subprocess.check_output(['git','show','HEAD:'+f],cwd=ROOT))
        if disk!=committed: raise RuntimeError('Uncommitted executable: '+f)
        if f in FILES and disk!=manifest[f]: raise RuntimeError('Hash mismatch: '+f)
if __name__=='__main__':
    (HERE/'manifest.json').write_text(json.dumps({f:sha((ROOT/f).read_bytes()) for f in FILES},indent=2),encoding='utf8')
