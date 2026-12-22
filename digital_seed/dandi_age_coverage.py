"""Audit frozen donor age coverage from metadata only; never use holdout responses."""
from collections import Counter, defaultdict
import argparse
import json
from pathlib import Path
from .dandi_summary import age_group, GROUPS

def coverage(split, direct, archived):
    subjects=split["subjects"]
    ages=defaultdict(set)
    for m in direct:
        donor=m["path"].split("/")[0]
        if donor not in subjects:raise ValueError("Unexpected donor")
        ages[donor].add(age_group(m.get("age")))
    for m in archived:
        donor=m["donor"]
        if donor not in subjects:raise ValueError("Unexpected donor")
        ages[donor].update(age_group(a) for a in m["age"])
    counts=Counter()
    files=Counter()
    by_donor={}
    for donor,part in subjects.items():
        groups=ages.get(donor,set())-{"unknown"}
        g=next(iter(groups)) if len(groups)==1 else "conflict" if len(groups)>1 else "unknown"
        by_donor[donor]=g
        counts[part,g]+=1
    for a in split["catalog"]:
        donor=a["path"].split("/")[0]
        files[subjects[donor],by_donor[donor]]+=1
    table=[dict(partition=p,age_group=g,donors=counts[p,g],catalog_files=files[p,g])
           for p in sorted(set(subjects.values())) for g in (*GROUPS,"conflict")]
    return dict(scope="metadata only, frozen split unchanged",
                subjects=len(subjects),known=sum(g not in ("unknown","conflict") for g in by_donor.values()),
                rows=table)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("split",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    def records(d):return [json.loads(f.read_text(encoding="utf8")) for f in sorted(d.glob("*.json"))]
    result=coverage(json.loads(a.split.read_text(encoding="utf8")),records(a.directory/"features"),
                    records(a.directory/"donor-metadata"))
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":
    main()
