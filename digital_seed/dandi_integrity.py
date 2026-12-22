"""Compare locally computed NWB SHA-256 against DANDI's authoritative metadata.

Only manifest/hash metadata is accessed, never holdout responses.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time
import requests

BASE = "https://api.dandiarchive.org/api/dandisets/001281/versions/0.251110.1752/assets/"

def compare(manifest, remote):
    expected = remote.get("digest",{}).get("dandi:sha2-256")
    if not isinstance(expected,str) or not re.fullmatch("[a-fA-F0-9]{64}",expected):
        return "missing_authoritative_sha256"
    if remote.get("path") != manifest["path"] or remote.get("contentSize") != manifest["size"]:
        return "metadata_mismatch"
    return "match" if manifest["sha256"].lower() == expected.lower() else "hash_mismatch"

def check(manifest):
    for attempt in range(3):
        try:
            r=requests.get(BASE+manifest["asset_id"]+"/",timeout=(10,25))
            r.raise_for_status()
            j=r.json()
            return dict(asset_id=manifest["asset_id"],status=compare(manifest,j),
                        expected_sha256=j.get("digest",{}).get("dandi:sha2-256"),
                        local_sha256=manifest["sha256"])
        except (requests.RequestException,ValueError) as e:
            if attempt==2:
                return dict(asset_id=manifest["asset_id"],status="request_error",error=type(e).__name__)
            time.sleep(attempt+1)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("--workers",type=int,default=2)
    args=p.parse_args()
    if not 1<=args.workers<=3:raise ValueError("workers must be 1..3")
    root=args.directory
    out=root/"integrity"
    out.mkdir(exist_ok=True)
    jobs=[]
    for f in sorted((root/"features").glob("*.json")):
        m=json.loads(f.read_text(encoding="utf8"))
        dest=out/f.name
        if dest.exists():
            old=json.loads(dest.read_text(encoding="utf8"))
            if old.get("status")=="match" and old.get("local_sha256")==m["sha256"]:
                continue
        jobs.append(m)
    with ThreadPoolExecutor(args.workers) as e:
        for result in e.map(check,jobs):
            dest=out/(result["asset_id"]+".json")
            tmp=dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(result,indent=2),encoding="utf8")
            tmp.replace(dest)
            print(result["asset_id"],result["status"],flush=True)
if __name__=="__main__":
    main()
