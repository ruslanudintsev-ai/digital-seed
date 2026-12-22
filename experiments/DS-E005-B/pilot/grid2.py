from pathlib import Path
s=Path(__file__).with_name('grid1.py').read_text(encoding='utf-8-sig').split('for cap,inh,amp,tau in itertools.product')[0]
s=s.replace('Edge(i,6,300,2,15)','Edge(i,6,250,5,10)').replace('Edge(6,i,-inh,2,15)','Edge(6,i,-inh,8,8)')
exec(s)
for cap,inh,amp,tau in [(400,150,15,12),(500,150,15,12),(400,300,15,20),(500,300,15,12),(500,300,15,8),(500,300,30,8),(500,500,30,8),(400,500,30,12)]:
 n,p=net7(12345,.1,cap,inh,amp,tau)
 try:
  for _ in range(40):go(n,p['A'])
  a=sum(test(n,[i for i in p['A'] if i!=j])==set(p['A']) for j in p['A'])
  for _ in range(40):go(n,p['B'])
  v=[sum(test(n,[i for i in p[k] if i!=j])==set(p[k]) for j in p[k]) for k in ('A','B')]
  print(cap,inh,amp,tau,a,v,flush=True)
 except Exception as e: print(cap,inh,amp,tau,'STOP',e,flush=True)
