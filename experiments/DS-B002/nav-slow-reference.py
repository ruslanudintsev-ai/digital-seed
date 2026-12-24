"""Read published eLife 109327 v1 source data using standard-library XLSX parser."""
import hashlib,json,pathlib,re,sys,statistics as st,zipfile,xml.etree.ElementTree as ET
root=pathlib.Path(sys.argv[1]);ns={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
def read(name):
    p=root/name
    with zipfile.ZipFile(p) as z:
        ss=[''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('s:si',ns)] if 'xl/sharedStrings.xml' in z.namelist() else []
        out={}
        for row in ET.fromstring(z.read('xl/worksheets/sheet1.xml')).findall('s:sheetData/s:row',ns):
            d={}
            for c in row.findall('s:c',ns):
                v=c.find('s:v',ns)
                if v is None:continue
                zval=v.text
                if c.get('t')=='s':zval=ss[int(zval)]
                else:
                    try:zval=float(zval)
                    except (ValueError,TypeError):pass
                col=re.match('[A-Z]+',c.get('r')).group();d[col]=zval
            out[int(row.get('r'))]=d
    return out,hashlib.sha256(p.read_bytes()).hexdigest()
def series(rows,start,stop,cols):
    out=[]
    for i in range(start,stop+1):
        r=rows.get(i,{})
        if not isinstance(r.get('A'),float):continue
        vals=[r[c] for c in cols if isinstance(r.get(c),float)]
        if vals:out.append(dict(x=r['A'],n=len(vals),mean=st.mean(vals),sem=st.stdev(vals)/len(vals)**.5 if len(vals)>1 else 0))
    return out
f1='elife-109327-fig1-data3-v1.xlsx';f4='elife-109327-fig4-data1-v1.xlsx';fs='elife-109327-fig1-figsupp1-data1-v1.xlsx'
a,h1=read(f1);b,h4=read(f4);c,hs=read(fs)
res={
 'nav12_entry':{'control':series(a,32,53,'BCDEFG'),'mouse_PRRT2':series(a,32,53,'IJKLMN')},
 'nav12_recovery':{'control':series(a,56,max(a),'BCDEFG'),'mouse_PRRT2':series(a,56,max(a),'IJKLMN')},
 'nav16_entry':{'control':series(b,51,64,'BCDEF'),'human_PRRT2':series(b,51,64,'HIJK')},
 'nav16_recovery':{'control':series(b,106,max(b),'BCDEF'),'human_PRRT2':series(b,106,max(b),'HIJK')},
 'nav12_voltage':{'control':series(c,4,18,'BCDEFGHIJKL'),'mouse_PRRT2':series(c,4,18,'NOPQRSTUVWXYZ')}}
print(json.dumps(dict(source="eLife reviewed preprint 109327 v1; human NaV1.2/1.6 expressed in HEK293T, not native human neuron. Relative peak currents, not absolute gate probabilities. Control EGFP and auxiliary PRRT2 conditions separated.",files={f1:h1,f4:h4,fs:hs},results=res),indent=2))