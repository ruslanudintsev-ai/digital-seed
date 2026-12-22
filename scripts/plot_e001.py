"""Create transparent figures from stored DS-E001 trace files; no simulation."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import json,sys

run=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
a=json.loads((run/"results.json").read_text(encoding="utf8"))
font_paths=[Path(r"C:\Windows\Fonts\segoeui.ttf"),Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),Path("/System/Library/Fonts/Supplemental/Arial.ttf")]
font_path=next((p for p in font_paths if p.exists()),None)
if font_path is None: raise RuntimeError("Install a Cyrillic-capable font to render DS-E001 figures")
font=ImageFont.truetype(str(font_path),21)
small=ImageFont.truetype(str(font_path),17)
im=Image.new("RGB",(1440,1060),"#101c2c");d=ImageDraw.Draw(im)
d.text((45,22),"DS-E001 · реальные траектории при 1,25 × порогового тока",font=font,fill="#e4f2ff")
for i,(kind,title) in enumerate([("lif","LIF"),("izh_rs","Izhikevich RS"),("izh_ib","Izhikevich IB"),("hh","Hodgkin–Huxley")]):
    r=a["models"][kind];y0=80+245*i
    level=next((x for x in r.get("s1",[]) if x["relative"]==1.25),None)
    if not level:
        d.text((105,y0),f"{title}: NOT RUN / not calibrated",font=font,fill="#e4f2ff");continue
    p=level["level"][-1]
    z=np.load(run/"traces"/(p["name"]+".npz"));ts=z["t_ms"];v=z["state"][:,0];sp=z["spikes_ms"]
    mask=ts<=1000;ts,v=ts[mask],v[mask];y0=80+245*i;x0=105;x1=1395;y1=y0+180
    lo=min(-90.,float(v.min()));hi=max(40.,float(v.max()))
    xx=lambda t:x0+(x1-x0)*float(t)/1000
    yy=lambda v:y1-(y1-y0)*(float(v)-lo)/(hi-lo)
    d.text((x0,y0-30),f"{title} · I={p['input']:g} {p['unit']} · {p['metrics']['count']} спайков",font=font,fill="#e4f2ff")
    for n in range(5):
        y=lo+(hi-lo)*n/4;d.line((x0,yy(y),x1,yy(y)),fill="#304258");d.text((30,yy(y)-10),f"{y:.0f}",font=small,fill="#afc5d9")
    # Preserve minima/maxima in each pixel bucket rather than decimate spikes.
    bins=np.minimum((ts*(x1-x0)/1000).astype(int),x1-x0)
    starts=np.r_[0,np.flatnonzero(np.diff(bins))+1];ends=np.r_[starts[1:],len(v)]
    for start,end in zip(starts,ends):
        bin=bins[start];samples=v[start:end];d.line((x0+int(bin),yy(samples.min()),x0+int(bin),yy(samples.max())),fill="#50d9b2",width=2)
    for t in sp:
        if t<1000:d.line((xx(t),y0,xx(t),y0+12),fill="#ffcc66",width=2)
    for t in (0,250,500,750,1000):d.text((xx(t)-10,y1+3),str(t),font=small,fill="#afc5d9")
d.text((45,1030),"мВ по вертикали, мс по горизонтали; золотой — зарегистрированное событие спайка.",font=small,fill="#afc5d9")
im.save(out/"DS-E001-voltages.png")
im=Image.new("RGB",(1200,560),"#101c2c");d=ImageDraw.Draw(im)
d.text((45,22),"H1 · отношение медиан последних и первых трёх интервалов",font=font,fill="#e4f2ff")
x0,x1,y0,y1=100,1140,85,470
maxa=max(1.5,max((v for row in a["h1"]["conditions"] for v in (row["lif_A"],row["rs_A"]) if v is not None),default=1.5)*1.1)
yy=lambda v:y1-(y1-y0)*v/maxa
for target in (0,.5,1,1.25,maxa):
    d.line((x0,yy(target),x1,yy(target)),fill="#ffcc66" if target==1.25 else "#304258");d.text((35,yy(target)-10),f"{target:.2f}",font=small,fill="#afc5d9")
for i,row in enumerate(a["h1"]["conditions"]):
    xx=x0+(i+.5)*(x1-x0)/len(a["h1"]["conditions"])
    for j,(key,col) in enumerate([("lif_A","#78a7fa"),("rs_A","#50d9b2")]):
        v=row[key];x=xx+(j-.5)*30
        if v is not None:d.ellipse((x-6,yy(v)-6,x+6,yy(v)+6),fill=col)
        else:d.text((x-8,y1-25),"–",font=small,fill=col)
    d.text((xx-16,y1+8),f"{row['relative']:g}",font=small,fill="#afc5d9")
d.text((100,510),"Синий LIF, зелёный RS; — недостаточно спайков; золотая линия = порог 1,25.",font=small,fill="#afc5d9")
im.save(out/"DS-E001-H1.png")
