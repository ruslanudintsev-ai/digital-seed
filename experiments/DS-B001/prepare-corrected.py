"""Rewrite only trap0 in verified original MOD files, leaving parameters unchanged."""
import sys,re,hashlib
from pathlib import Path
src,dst=map(Path,sys.argv[1:])
for file,sha in (("k_human.mod","d299b3430ecda7a94f6d1c37ac76b2878052c7d5"),("na_human.mod","b199d70c3d0e7a2e991fd8d26c54b1318e3c0970")):
 p=src/file
 assert hashlib.sha1(p.read_bytes()).hexdigest()==sha
 s=p.read_text()
 new='''FUNCTION trap0(v,th,a,q) {
    if (fabs((v-th)/q) > 1e-6) {
        trap0 = a*(v-th)/(1-exp(-(v-th)/q))
    } else {
        trap0 = a*q*(1+(v-th)/q/2+((v-th)/q)^2/12)
    }
}
'''
 s,n=re.subn(r'FUNCTION trap0\(v,th,a,q\)\s*\{[\s\S]*?\n\}',new.rstrip(),s)
 assert n==1
 (dst/file).write_text(s)