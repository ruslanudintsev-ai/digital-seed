"""Exploratory memory lab: shared real network, no official result mutation."""
import tkinter as tk
from tkinter import ttk
from pathlib import Path
import json,time
from .memory_c import *

class MemoryLab:
    def __init__(self,root,export_root=None):
        self.root=root;self.export_root=export_root or Path(__file__).resolve().parents[1]/'.lab-runs'
        self.net=None;self.timer=None;self.records=[];self.probes=[];self.trained=0;self.running=False
        self.mode=tk.StringVar(value='Хебб + стабилизация');self.pattern=tk.StringVar(value='A')
        root.title('Digital Seed · Память');root.geometry('1000x730');root.minsize(760,620)
        body=ttk.Frame(root,padding=14);body.pack(fill='both',expand=True)
        ttk.Label(body,text='Память нескольких паттернов',font=('Segoe UI',20,'bold')).pack(anchor='w')
        ttk.Label(body,text='Сеть получает сигналы. При обучении меняются только связи. При проверке веса заморожены.').pack(anchor='w',pady=5)
        bar=ttk.Frame(body);bar.pack(fill='x')
        for title,var,vals in [('Правило',self.mode,['Хебб + стабилизация','Хебб','Без пластичности','По одному']),('Паттерн',self.pattern,['A','B','C'])]:
            ttk.Label(bar,text=title).pack(side='left',padx=5)
            cb=ttk.Combobox(bar,textvariable=var,values=vals,state='readonly',width=23);cb.pack(side='left')
            if var==self.mode:cb.bind('<<ComboboxSelected>>',lambda _:self.reset())
        bar=ttk.Frame(body);bar.pack(fill='x',pady=8)
        for label,fn in [('1 повтор',lambda:self.train(1)),('40 повторов',lambda:self.train(40)),('Пауза',self.pause),('Проверить 3 подсказки',self.test),('1 с тишины',self.rest),('Сброс',self.reset),('Сохранить',self.export)]:
            ttk.Button(bar,text=label,command=fn).pack(side='left',padx=2)
        self.note=ttk.Label(body,wraplength=900);self.note.pack(anchor='w',pady=5)
        self.canvas=tk.Canvas(body,bg='#101c2c',highlightthickness=0);self.canvas.pack(fill='both',expand=True);self.canvas.bind('<Configure>',lambda _:self.draw())
        self.reset();root.protocol('WM_DELETE_WINDOW',self.close)
    def pause(self):
        self.running=False
        if self.timer:self.root.after_cancel(self.timer);self.timer=None
    def reset(self):
        self.pause()
        if self.net and self.records:self.export()
        self.active_mode=self.mode.get()
        self.scaled=self.active_mode=='Хебб + стабилизация'
        self.seed=SEEDS_C[0] if self.scaled else SEEDS_B[0]
        self.net=build_c(self.seed,'hebb',.05) if self.scaled else build_b(self.seed,{'Хебб':'hebb','Без пластичности':'fixed','По одному':'sequential'}[self.mode.get()],.05)
        self.patterns,_=design_b(self.seed);self.records=[];self.probes=[];self.trained=0;self.stopped=False
        self.note.configure(text='Выберите A или B, обучите сеть, затем проверьте неполный сигнал. C пересекается с A и B.')
        self.draw()
    def train(self,count):
        self.pause()
        if self.stopped:return
        self.remaining=min(count,240-self.trained);self.learning_pattern=self.pattern.get();self.running=True;self.tick()
    def tick(self):
        self.timer=None
        if not self.running or self.remaining<=0:self.pause();return
        try:
            p=self.learning_pattern;(exposure_c if self.scaled else exposure_b)(self.net,self.patterns[p],self.mode.get()=='По одному')
            self.trained+=1;self.remaining-=1;self.records.append({'type':'train','pattern':p,'time':self.net.time,'weights':weights(self.net)})
            self.net.rows=[self.net.sample()];self.net.inputs.clear()
            self.note.configure(text=f'Обучение: {p}, всего повторов {self.trained}. Вес — реальное состояние синапса.');self.draw()
            self.timer=self.root.after(30,self.tick)
        except (ArithmeticError,ValueError) as e:self.stopped=True;self.pause();self.note.configure(text=f'Защитная остановка: {e}');self.records.append({'type':'stop','error':str(e),'time':self.net.time})
    def rest(self):
        self.pause()
        if self.stopped:return
        before=weights(self.net)
        try:
            for _ in range(10):
                self.net.run(100,[0.]*7);self.net.rows=[self.net.sample()];self.net.inputs.clear()
            delta=max(abs(a-b) for a,b in zip(before,weights(self.net)))
            self.records.append({'type':'rest','time':self.net.time,'weights':weights(self.net),'max_delta':delta})
            self.note.configure(text=f'После 1 с без внешних сигналов максимальное изменение: {delta:.6f} пА.');self.draw()
        except (ArithmeticError,ValueError) as e:self.stopped=True;self.note.configure(text=str(e));self.records.append({'type':'stop','error':str(e),'time':self.net.time})
    def test(self):
        self.pause();p=self.pattern.get();target=self.patterns[p];self.probes=[]
        try:
            for omit in target:
                cue=tuple(i for i in target if i!=omit);n=probe_b(self.net,cue);s=score_b(n,target,cue)
                self.probes.append({'pattern':p,'cue':cue,'target':target,**s})
            self.records.append({'type':'probe','weights':weights(self.net),'results':self.probes})
            self.note.configure(text=f'{p}: точное восстановление {sum(v["exact"] for v in self.probes)}/3. Веса не менялись.');self.draw()
        except (ArithmeticError,ValueError) as e:self.note.configure(text=f'Проба остановлена: {e}');self.records.append({'type':'probe-stop','error':str(e)})
    def draw(self):
        if self.net is None:return
        c=self.canvas;c.delete('all');w=max(680,c.winfo_width());h=max(350,c.winfo_height())
        s=min(42,(h-100)/7);x=65;y=65
        c.create_text(x+3*s,22,text='Матрица реальных весов (пА)',fill='white',font=('Segoe UI',13,'bold'))
        lookup={(e.source,e.target):self.net._weight(j) for j,e in enumerate(self.net.edges)}
        for i in range(6):
            c.create_text(x+(i+.5)*s,y-12,text=f'{i+1}',fill='#b5c9e0');c.create_text(x-12,y+(i+.5)*s,text=f'{i+1}',fill='#b5c9e0')
            for j in range(6):
                v=lookup.get((i,j),0);g=int(40+v/500*175);color=f'#1c{g:02x}{int(70+v/500*100):02x}'
                if i==j:color='#223242'
                c.create_rectangle(x+j*s,y+i*s,x+(j+1)*s-1,y+(i+1)*s-1,fill=color,outline='')
                c.create_text(x+(j+.5)*s,y+(i+.5)*s,text=f'{v:.0f}' if i!=j else '—',fill='white')
        c.create_text(x+3*s,y+6*s+15,text='Строка: откуда · столбец: куда',fill='#afc5d9')
        c.create_text(x+3*s,y+6*s+35,text='7-й нейрон тормозит сеть; его связи фиксированы.',fill='#afc5d9',width=290)
        rx=x+6*s+42;span=max(260,w-rx-12)
        c.create_text(rx+span/2,22,text='Реальные импульсы при проверке',fill='white',font=('Segoe UI',13,'bold'))
        if not self.probes:
            c.create_text(rx+span/2,h/2,text='Подайте неполный сигнал.\nЗдесь появятся импульсы всех 7 нейронов.',fill='#afc5d9',width=span);return
        block=(h-45)/3
        for k,p in enumerate(self.probes):
            top=42+k*block;bottom=top+block-18
            c.create_text(rx,top,text=f'Подсказка: {", ".join(str(i+1) for i in p["cue"])} · '+('точно' if p['exact'] else 'нет'),fill='#50d9b2' if p['exact'] else '#fbbf74',anchor='w')
            for i,sp in enumerate(p['spikes']):
                yy=top+14+(bottom-top-14)*(i+.5)/7
                c.create_text(rx,yy,text=str(i+1),fill='#afc5d9',anchor='w')
                c.create_line(rx+20,yy,rx+span-5,yy,fill='#304258')
                for t in sp:
                    xx=rx+20+(span-25)*t/100
                    c.create_line(xx,yy-4,xx,yy+4,fill='#78a7fa' if i in p['cue'] else '#50d9b2' if i in p['target'] else '#fbbf74',width=2)
    def export(self):
        if not self.records:return
        self.export_root.mkdir(parents=True,exist_ok=True)
        p=self.export_root/f'memory-explore-{time.time_ns()}.json'
        p.write_text(json.dumps({'mode':'exploratory','rule':self.active_mode,'seed':self.seed,'patterns':self.patterns,'records':self.records,'spikes':self.net.spikes,'events':self.net.events,'scaling':getattr(self.net,'scaling',[])},ensure_ascii=False),encoding='utf8')
        self.note.configure(text=f'Сохранено: {p.name}')
    def close(self):
        self.pause();self.export();self.root.destroy()

def main():
    root=tk.Tk();MemoryLab(root);root.mainloop()
if __name__=='__main__':main()
