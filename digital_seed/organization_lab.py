"""Exploratory GUI with real spike counts, learned weights, no preassigned groups."""
import tkinter as tk
from tkinter import ttk
from pathlib import Path
import time,json
import numpy as np
from .self_organization import Encoder,environment,M,D

class OrganizationLab:
    def __init__(self,root,export_root=None):
        self.root=root;self.export_root=export_root or Path(__file__).resolve().parents[1]/'.lab-runs'
        self.mode=tk.StringVar(value='meta');self.timer=None;self.records=[];self.samples=[];self.net=None;self.index=0
        root.title('Digital Seed · Самоорганизация');root.geometry('1030x700');root.minsize(850,580)
        body=ttk.Frame(root,padding=12);body.pack(fill='both',expand=True)
        ttk.Label(body,text='Как нейроны учатся различать сигналы',font=('Segoe UI',20,'bold')).pack(anchor='w')
        ttk.Label(body,text='Случайные начальные связи. Обучение без меток; A/B/C используются только для проверки.',wraplength=960).pack(anchor='w',pady=5)
        bar=ttk.Frame(body);bar.pack(fill='x')
        box=ttk.Combobox(bar,textvariable=self.mode,values=('fixed','hebb','competition','homeostasis','meta'),state='readonly',width=16);box.pack(side='left');box.bind('<<ComboboxSelected>>',lambda _:self.reset())
        for title,fn in [('1 сигнал',lambda:self.begin(1)),('Обучить A/B',lambda:self.begin(max(0,64-self.index))),('Новый опыт C',lambda:self.begin(max(0,96-self.index)) if self.index>=64 else self.note.configure(text='Сначала пройдите A/B.')),('Пауза',self.pause),('Проверка A',lambda:self.probe(0)),('B',lambda:self.probe(1)),('C',lambda:self.probe(2)),('Сброс',self.reset),('Сохранить',self.export)]:
            ttk.Button(bar,text=title,command=fn).pack(side='left',padx=2)
        self.note=ttk.Label(body,wraplength=960);self.note.pack(anchor='w',pady=8)
        self.canvas=tk.Canvas(body,bg='#101d2d',highlightthickness=0);self.canvas.pack(fill='both',expand=True);self.canvas.bind('<Configure>',lambda _:self.draw())
        self.reset();root.protocol('WM_DELETE_WINDOW',self.close)
    def pause(self):
        if self.timer:self.root.after_cancel(self.timer);self.timer=None
    def reset(self):
        self.pause()
        if self.net and self.records:self.export()
        self.active_mode=self.mode.get();self.net=Encoder(20270103,self.active_mode,True,.1)
        self.stream,self.tests,self.prototypes=environment(20270103);self.samples=self.stream[0]+self.stream[1]
        self.index=0;self.records=[];self.actual=None;self.last=None
        self.note.configure(text='Вначале группы нейронов не назначены. Начните предъявлять сигналы.')
        self.draw()
    def begin(self,n):
        self.pause();self.remaining=min(n,len(self.samples)-self.index)
        self.tick()
    def tick(self):
        self.timer=None
        if self.remaining<=0:return
        try:
            _,x=self.samples[self.index];a=self.net.train(x)
            self.index+=1;self.remaining-=1;self.records.append(dict(type='train',x=x.tolist(),response=a.tolist(),state=self.net.state()))
            self.last=a;self.actual=None;self.note.configure(text=f'Предъявлено {self.index}/96 сигналов. Текущая реакция: {a.astype(int).tolist()}.');self.draw()
            if self.remaining:self.timer=self.root.after(40,self.tick)
        except (ValueError,ArithmeticError) as e:self.note.configure(text=f'Защитная остановка: {e}')
    def probe(self,k):
        self.pause()
        try:
            _,x=next((label,x) for label,x in self.tests if label==k)
            a,n=self.net.response(x);self.last=a;self.actual=n
            self.records.append(dict(type='probe',x=x.tolist(),spikes=n.spikes,state=self.net.state()))
            self.note.configure(text=f'Проба {chr(65+k)}: {a.astype(int).tolist()} импульсов. Обучение отключено.');self.draw()
        except (ValueError,ArithmeticError) as e:self.note.configure(text=f'Проба остановлена: {e}')
    def draw(self):
        if not self.net:return
        c=self.canvas;c.delete('all');w=max(800,c.winfo_width());h=max(390,c.winfo_height());s=min(42,(h-100)/M)
        x0=64;y0=70
        c.create_text(x0+4*s,22,text='Сила сенсорных связей (пА)',fill='white',font=('Segoe UI',14,'bold'))
        for i in range(D):c.create_text(x0+(i+.5)*s,y0-13,text=str(i+1),fill='#c6d4e4')
        for j in range(M):
            c.create_text(x0-20,y0+(j+.5)*s,text=str(j+1),fill='#c6d4e4')
            for i in range(D):
                v=float(self.net.w[j,i]*1250);g=int(40+min(v/500,1)*150);col=f'#20{g:02x}{int(g*.85):02x}'
                c.create_rectangle(x0+i*s,y0+j*s,x0+(i+1)*s-1,y0+(j+1)*s-1,fill=col,outline='')
                c.create_text(x0+(i+.5)*s,y0+(j+.5)*s,text=str(round(v)),fill='white')
        c.create_text(x0+4*s,y0+M*s+18,text='Строки — выходы, столбцы — сенсорные входы',fill='#a9c0d8')
        rx=x0+D*s+60;right=w-20;span=right-rx-30
        c.create_text((rx+right)/2,22,text='Импульсы выходных нейронов',fill='white',font=('Segoe UI',14,'bold'))
        if self.last is None:return
        for j,v in enumerate(self.last):
            yy=y0+(j+.5)*s;c.create_text(rx,yy,text=f'{j+1} · {int(v)}',fill='white',anchor='w')
            if self.actual:
                c.create_line(rx+55,yy,right,yy,fill='#34465b')
                for t in self.actual.spikes[D+j]:
                    xx=rx+55+(right-rx-55)*t/40;c.create_line(xx,yy-10,xx,yy+10,fill='#55e2bf',width=3)
            else:
                c.create_rectangle(rx+55,yy-8,rx+55+max(v,0)/max(1,self.last.max())*max(0,right-rx-55),yy+8,fill='#55e2bf',outline='')
        if self.actual:c.create_text((rx+right)/2,y0+M*s+18,text='0–40 мс · каждый штрих — вычисленный спайк',fill='#a9c0d8')
    def export(self):
        if not self.records:return
        self.export_root.mkdir(parents=True,exist_ok=True)
        p=self.export_root/f'organization-explore-{time.time_ns()}.json';p.write_text(json.dumps(dict(mode=self.active_mode,records=self.records),ensure_ascii=False),encoding='utf8')
        self.note.configure(text=f'Сохранено: {p.name}')
    def close(self):
        self.pause();self.export();self.root.destroy()
def main():
    root=tk.Tk();OrganizationLab(root);root.mainloop()
if __name__=='__main__':main()
