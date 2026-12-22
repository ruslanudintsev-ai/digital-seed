"""Interactive frozen probe laboratory for unseen contexts."""
import tkinter as tk
from tkinter import ttk
from pathlib import Path
import time,json
import numpy as np
from .generalization import *

class GeneralizationLab:
    def __init__(self,root,export_root=None):
        self.root=root;self.export_root=export_root or Path(__file__).resolve().parents[1]/'.lab-runs'
        self.net=None;self.timer=None;self.records=[];self.index=0;self.mode=tk.StringVar(value='meta');self.stress=tk.StringVar(value='clean')
        self.identity=tk.StringVar(value='A');self.context=tk.StringVar(value='Оба признака');self.actual=None;self.last=None
        root.title('Digital Seed · Обобщение');root.geometry('1000x690');root.minsize(820,570)
        body=ttk.Frame(root,padding=12);body.pack(fill='both',expand=True)
        ttk.Label(body,text='Знакомый сигнал в новой ситуации',font=('Segoe UI',20,'bold')).pack(anchor='w')
        ttk.Label(body,text='Обучение: только один контекстный признак. Проба: оба или ни одного. Никаких меток при обучении.',wraplength=960).pack(anchor='w',pady=5)
        bar=ttk.Frame(body);bar.pack(fill='x')
        cb=ttk.Combobox(bar,textvariable=self.mode,values=MODES,state='readonly',width=15);cb.pack(side='left');cb.bind('<<ComboboxSelected>>',lambda _:self.reset())
        for title,fn in [('1 сигнал',lambda:self.begin(1)),('Обучить A/B',lambda:self.begin(max(0,96-self.index))),('Новый C',lambda:self.begin(144-self.index) if self.index>=96 else self.note.configure(text='Сначала обучите A/B.')),('Пауза',self.pause),('Сброс',self.reset),('Сохранить',self.export)]:
            ttk.Button(bar,text=title,command=fn).pack(side='left',padx=3)
        pbar=ttk.Frame(body);pbar.pack(fill='x',pady=8)
        for label,var,values in [('Сигнал',self.identity,('A','B','C')),('Новый контекст',self.context,('Оба признака','Ни одного')),('Помеха',self.stress,NOISE)]:
            ttk.Label(pbar,text=label).pack(side='left',padx=4);ttk.Combobox(pbar,textvariable=var,values=values,state='readonly',width=16).pack(side='left')
        ttk.Button(pbar,text='Проверить',command=self.probe).pack(side='left',padx=8)
        self.note=ttk.Label(body,wraplength=960);self.note.pack(anchor='w',pady=5)
        self.canvas=tk.Canvas(body,bg='#101c2d',highlightthickness=0);self.canvas.pack(fill='both',expand=True);self.canvas.bind('<Configure>',lambda _:self.draw())
        self.reset();root.protocol('WM_DELETE_WINDOW',self.close)
    def pause(self):
        if self.timer:self.root.after_cancel(self.timer);self.timer=None
    def reset(self):
        self.pause()
        if self.net and self.records:self.export()
        self.active_mode=self.mode.get();self.net=InvariantEncoder(20270110,self.active_mode,True,.1)
        tr,ref,self.tests,_,_=environment(20270110);self.samples=tr[0]+tr[1];self.index=0;self.records=[];self.last=None;self.actual=None;self.input=None
        self.note.configure(text='Выберите режим, обучите A/B, затем новый C и проверьте неизученные сочетания.')
        self.draw()
    def begin(self,n):
        self.pause();self.remaining=min(max(0,n),len(self.samples)-self.index);self.tick()
    def tick(self):
        self.timer=None
        if self.remaining<=0:return
        try:
            x=self.samples[self.index][-1];a=self.net.train(x);self.last=a;self.input=x;self.actual=None
            self.index+=1;self.remaining-=1;self.records.append(dict(type='train',input=x.tolist(),response=a.tolist(),state=self.net.state()))
            self.note.configure(text=f'Обучение: {self.index}/144. Сеть видит лишь входные токи.');self.draw()
            if self.remaining:self.timer=self.root.after(20,self.tick)
        except (ValueError,ArithmeticError) as e:self.note.configure(text=f'Защитная остановка: {e}')
    def probe(self):
        self.pause();k='ABC'.index(self.identity.get());ctx=2 if self.context.get()=='Оба признака' else 3
        x=next(x for c,j,s,x in self.tests if c==k and j==ctx and s==self.stress.get())
        try:
            a,n=self.net.response(x);self.input=x;self.last=a;self.actual=n
            self.records.append(dict(type='probe',input=x.tolist(),spikes=n.spikes,state=self.net.state()))
            self.note.configure(text=f'Проба {self.identity.get()}: {a.astype(int).tolist()}. Веса не изменились.');self.draw()
        except (ValueError,ArithmeticError) as e:self.note.configure(text=f'Проба остановлена: {e}')
    def draw(self):
        c=self.canvas;c.delete('all');w=max(740,c.winfo_width());h=max(340,c.winfo_height())
        c.create_text(w*.25,28,text='Сенсорный сигнал',fill='white',font=('Segoe UI',16,'bold'))
        c.create_text(w*.74,28,text='Реальные выходные импульсы',fill='white',font=('Segoe UI',16,'bold'))
        if self.input is None:return
        top=68;dy=(h-100)/8
        for i,v in enumerate(self.input):
            y=top+i*dy;c.create_text(25,y,text=str(i+1),fill='white');c.create_rectangle(45,y-9,45+(w*.4-45)*v,y+9,fill='#7da9fa',outline='')
        x0=w*.51;x1=w-20
        for j,v in enumerate(self.last):
            y=top+j*(h-100)/6;c.create_text(x0,y,text=f'{j+1}: {int(v)}',fill='white',anchor='w')
            if self.actual:
                c.create_line(x0+60,y,x1,y,fill='#34465b')
                for t in self.actual.spikes[D+j]:
                    xx=x0+60+(x1-x0-60)*t/40;c.create_line(xx,y-10,xx,y+10,fill='#56d8ad',width=3)
            elif v:c.create_rectangle(x0+60,y-8,x0+60+(x1-x0-60)*v/max(1,self.last.max()),y+8,fill='#56d8ad',outline='')
        c.create_text(w*.75,h-15,text='0–40 мс в режиме пробы; каждый штрих — спайк',fill='#a9c6dc')
    def export(self):
        if not self.records:return
        self.export_root.mkdir(parents=True,exist_ok=True)
        p=self.export_root/f'generalization-explore-{time.time_ns()}.json';p.write_text(json.dumps(dict(mode=self.active_mode,records=self.records),ensure_ascii=False),encoding='utf8');self.note.configure(text=f'Сохранено: {p.name}')
    def close(self):
        self.pause();self.export();self.root.destroy()
def main():
    root=tk.Tk();GeneralizationLab(root);root.mainloop()
if __name__=='__main__':main()
