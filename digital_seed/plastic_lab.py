"""Exploratory DS-E004: real weight updates and frozen before/after probes."""
import tkinter as tk
from tkinter import ttk
from pathlib import Path
import json,time
from .plasticity import PlasticNetwork
from .synapse import Edge
from .official_e004 import train_cycle,probe

class PlasticLab:
    def __init__(self,root,export_root=None):
        self.root=root;self.export_root=export_root or Path(__file__).resolve().parents[1]/'.lab-runs';self.net=None;self.timer=None;self.running=False;self.cycles=0;self.probes=[]
        self.mode=tk.StringVar(value='STDP');self.order=tk.StringVar(value='A → B');self.soft=tk.BooleanVar(value=True);self.science=tk.BooleanVar(value=False)
        root.title('Digital Seed · Пластичность');root.geometry('1000x720');root.minsize(760,550)
        body=ttk.Frame(root,padding=15);body.pack(fill='both',expand=True);ttk.Label(body,text='Связь изменяется от опыта',font=('Segoe UI',20,'bold')).pack(anchor='w');ttk.Label(body,text='Нейроны рассчитывают собственные импульсы. Вес меняется только по времени их активности.').pack(anchor='w',pady=5)
        bar=ttk.Frame(body);bar.pack(fill='x');
        for title,var,vals in [('Правило',self.mode,['STDP','Хебб','Без пластичности']),('Порядок стимула',self.order,['A → B','B → A'])]:
            ttk.Label(bar,text=title).pack(side='left',padx=5);cb=ttk.Combobox(bar,textvariable=var,values=vals,state='readonly',width=18);cb.pack(side='left');cb.bind('<<ComboboxSelected>>',lambda _:self.reset())
        ttk.Checkbutton(bar,text='Мягкие границы',variable=self.soft,command=self.reset).pack(side='left',padx=7)
        controls=ttk.Frame(body);controls.pack(fill='x',pady=8)
        for label,fn in [('Один цикл',self.one),('20 циклов',self.train),('Пауза',self.pause),('Проверить реакцию',self.test),('Сброс',self.reset),('Сохранить',self.export)]:ttk.Button(controls,text=label,command=fn).pack(side='left',padx=3)
        ttk.Checkbutton(body,text='Научный режим',variable=self.science,command=self.draw).pack(anchor='w');self.note=ttk.Label(body,wraplength=900);self.note.pack(anchor='w',pady=4)
        self.canvas=tk.Canvas(body,bg='#101c2c',highlightthickness=0);self.canvas.pack(fill='both',expand=True);self.canvas.bind('<Configure>',lambda _:self.draw());self.reset();root.protocol('WM_DELETE_WINDOW',self.close)
    def pause(self):
        self.running=False
        if self.timer:self.root.after_cancel(self.timer);self.timer=None
    def reset(self):
        self.pause()
        try:self.export()
        except OSError as e:self.note.configure(text=str(e));return
        self.net=PlasticNetwork(2,[Edge(0,1,250,5,20)],.05,rule={'STDP':'stdp','Хебб':'hebb','Без пластичности':'fixed'}[self.mode.get()],soft=self.soft.get());self.cycles=0;self.probes=[];self.weights=[250.];self.note.configure(text='Вес 250 пА. Обучите связь и затем проверьте тот же сигнал A.');self.draw()
    def one(self):
        if self.cycles>=100:self.pause();self.note.configure(text='Достигнут предел 100 циклов; сохраните или сбросьте.');return
        try:train_cycle(self.net,'causal' if self.order.get()=='A → B' else 'anti');self.cycles+=1;self.weights.append(self.net.rules[0].w);self.note.configure(text=f'Цикл {self.cycles}: вес {self.weights[-1]:.2f} пА.');self.draw()
        except (ValueError,ArithmeticError) as e:self.pause();self.note.configure(text=str(e))
    def train(self):
        self.pause();self.running=True;self.goal=min(100,self.cycles+20);self.tick()
    def tick(self):
        self.timer=None
        if not self.running:return
        self.one()
        if self.running and self.cycles<self.goal:self.timer=self.root.after(100,self.tick)
        else:self.running=False
    def test(self):
        self.pause();before=probe(250,.05);after=probe(self.net.rules[0].w,.05);self.probes=[before.snapshot(),after.snapshot()];self.note.configure(text=f'Одинаковый сигнал A: до опыта B дал {len(before.spikes[1])}, после — {len(after.spikes[1])} импульсов. Проба не изменяет вес.');self.draw()
    def export(self):
        if not self.net or not self.net.inputs:return
        self.export_root.mkdir(parents=True,exist_ok=True);p=self.export_root/f'plastic-explore-{time.time_ns()}.json';p.write_text(json.dumps({'mode':'exploratory','rule':self.net.rules[0].rule,'soft':self.net.rules[0].soft,'order':self.order.get(),'weights':self.weights,'training':self.net.snapshot(),'probes':self.probes},ensure_ascii=False),encoding='utf8');self.note.configure(text=f'Сохранено: {p.name}')
    def close(self):
        self.pause()
        try:self.export()
        except OSError as e:self.note.configure(text=str(e));return
        self.root.destroy()
    def draw(self):
        if not self.net:return
        c=self.canvas;c.delete('all');w=max(550,c.winfo_width());h=max(360,c.winfo_height());weight=self.net.rules[0].w;x1=.23*w;x2=.77*w;y=64;r=30;col='#50d9b2' if weight>=250 else '#fb8393'
        c.create_line(x1+r,y,x2-r,y,fill=col,width=max(1,weight/50),arrow='last');c.create_text(w/2,y-19,text=f'{weight:.1f} пА',fill=col,font=('Segoe UI',16,'bold'))
        for x,label in ((x1,'A'),(x2,'B')):c.create_oval(x-r,y-r,x+r,y+r,fill='#253b54',outline='#78a7fa',width=2);c.create_text(x,y,text=label,fill='white',font=('Segoe UI',20,'bold'))
        c.create_text(w/2,115,text='Толщина связи соответствует вычисленному весу. Зелёная — усиление, красная — ослабление.',fill='#afc5d9',width=w-20)
        x0,xr,y0,y1=60,w-30,155,h*.62 if self.probes else h-35;xx=lambda i:x0+(xr-x0)*i/max(20,self.cycles);yy=lambda q:y1-(y1-y0)*q/500
        for z in (0,250,500):c.create_line(x0,yy(z),xr,yy(z),fill='#304258');c.create_text(48,yy(z),text=str(z),fill='#afc5d9',anchor='e')
        pts=[q for i,v in enumerate(self.weights) for q in (xx(i),yy(v))]
        if len(pts)>=4:c.create_line(*pts,fill='#50d9b2',width=3)
        c.create_text(w/2,y0-12,text='Вес синапса после каждого цикла (пА)',fill='#e4f2ff')
        if self.science.get():c.create_text(xr,y0+11,text=f'dt=.05 мс | τ=20 мс | A+=30, A−=36 | updates={len(self.net.rules[0].log)}',fill='#afc5d9',anchor='e')
        if self.probes:
            top=y1+35;bot=h-25;c.create_text(w/2,top-12,text='Одинаковая проба B (синий до, зелёный после), 100 мс',fill='#dce8f7');
            for z in (-65,-50):c.create_line(x0,bot-(z+70)*(bot-top)/25,xr,bot-(z+70)*(bot-top)/25,fill='#304258')
            for k,p in enumerate(self.probes):
                v=[q for row in p['rows'][::3] for q in (x0+(xr-x0)*row['t_ms']/100,bot-(row['voltage_mv'][1]+70)*(bot-top)/25)];c.create_line(*v,fill='#78a7fa' if k==0 else '#50d9b2',width=2)
                for t in p['spikes_ms'][1]:c.create_line(x0+(xr-x0)*t/100,top,x0+(xr-x0)*t/100,top+12,fill='#ffcc66',width=2)

def main():
    root=tk.Tk();PlasticLab(root);root.mainloop()
if __name__=='__main__':main()
