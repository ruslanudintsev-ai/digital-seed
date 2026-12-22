"""Resumable DANDI cohort ingest. No learner fits or holdout performance."""
import argparse,concurrent.futures,hashlib,json,os,time
from pathlib import Path
import requests
import numpy as np
from .human_reference import load_sweeps,measure

ROOT=Path(__file__).resolve().parents[1]
BASE='https://api.dandiarchive.org/api/dandisets/001281/versions/0.251110.1752/'
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):h.update(data)
    return h.hexdigest()

def fetch(a,root):
    path=root/Path(a['path']).name
    if path.exists() and path.stat().st_size==a['size']:return path
    partial=path.with_suffix('.nwb.part')
    if path.exists():raise RuntimeError('existing file size mismatch; original retained')
    for retry in range(3):
        offset=partial.stat().st_size if partial.exists() else 0
        if offset==a['size']:partial.replace(path);return path
        if offset>a['size']:raise RuntimeError('partial file larger than manifest')
        try:
            with requests.get(BASE+'assets/'+a['asset_id']+'/download/',stream=True,headers={'Range':f'bytes={offset}-'} if offset else {},timeout=(20,60)) as res:
                res.raise_for_status()
                # If the server ignores range, restart only our .part file.
                if offset and res.status_code==206:
                    if not res.headers.get('Content-Range','').startswith(f'bytes {offset}-'):raise RuntimeError('range mismatch')
                    mode='ab'
                elif res.status_code==200:mode='wb'
                else:raise RuntimeError(f'unexpected status {res.status_code}')
                with partial.open(mode) as f:
                    for chunk in res.iter_content(1024*1024):
                        if chunk:f.write(chunk)
            if partial.stat().st_size==a['size']:partial.replace(path);return path
        except (requests.RequestException,OSError) as e:
            if retry==2:raise
            time.sleep(2**retry)
    raise RuntimeError('incomplete download')

def one(a,root,features):
    import h5py
    path=fetch(a,root)
    content=dict(asset_id=a['asset_id'],path=a['path'],partition=a['partition'],size=path.stat().st_size,sha256=digest(path))
    with h5py.File(path) as f:
        age=f.get('general/subject/age');content['age']=age[()].decode() if age is not None and isinstance(age[()],bytes) else str(age[()]) if age is not None else None
        content['sweeps']=len(f.get('acquisition',{}));content['unit_metadata']=[]
        for k,g in f.get('acquisition',{}).items():
            v=g.get('data')
            if v is not None:
                content['unit_metadata'].append(dict(sweep=k,unit=str(v.attrs.get('unit')),conversion=float(v.attrs.get('conversion',1)),offset=float(v.attrs.get('offset',0))))
    # No holdout responses or numerical scores are examined prior to calibration.
    if a['partition']=='development':
        rows=[]
        for idx,v,i,rate,units in load_sweeps(path):
            r=measure(v,i,rate)
            if r is not None:
                r.pop('raw_peak_indices',None);r.update(sweep=idx,rate_hz=rate,units=units);rows.append(r)
        content['exploratory_features']=rows
    dst=features/(a['asset_id']+'.json');tmp=dst.with_suffix('.tmp')
    tmp.write_text(json.dumps(content,allow_nan=False,separators=(',',':')),encoding='utf8');tmp.replace(dst)
    return content

def main():
    ap=argparse.ArgumentParser();ap.add_argument('directory',type=Path);ap.add_argument('--workers',type=int,default=2);ap.add_argument('--limit',type=int,default=457)
    args=ap.parse_args();root=args.directory;root.mkdir(parents=True,exist_ok=True);features=root/'features';features.mkdir(exist_ok=True)
    catalog=json.loads((ROOT/'experiments/DS-B001/cohort-split.json').read_text())['catalog']
    if not 1<=args.workers<=3:raise ValueError('workers must be 1..3')
    queue=[a for a in catalog if not (features/(a['asset_id']+'.json')).exists()][:args.limit];errors=[]
    with concurrent.futures.ThreadPoolExecutor(args.workers) as e:
        fs={e.submit(one,a,root,features):a for a in queue}
        for future in concurrent.futures.as_completed(fs):
            a=fs[future]
            try:
                v=future.result();print('OK',a['asset_id'],v['partition'],v['size'],flush=True)
            except Exception as err:
                errors.append(dict(asset_id=a['asset_id'],error=f'{type(err).__name__}: {err}'));print('ERROR',errors[-1],flush=True)
    (root/'last-ingest-errors.json').write_text(json.dumps(errors,indent=2),encoding='utf8')
if __name__=='__main__':main()
