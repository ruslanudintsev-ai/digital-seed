"""Exploratory two-neuron view using the same DS-E002 Network; no official state."""
import tkinter as tk
from tkinter import ttk
from collections import deque
from pathlib import Path
import json,time
from .synapse import Network,Edge

class SynapseLab:
    def __init__(self,root,export_root=None):
        self.root=root;self.export_root=export_root or Path(__file__).resolve().parents[1]/'.lab-runs';self.running=False;self.left=0;self.background=False
        self.kind=tk.StringVar(value='Возбуждение');self.weight=tk.StringVar(value='100');self.delay=tk.StringVar(value='5');self.tau=tk.StringVar(value='5');self.science=tk.BooleanVar(value=False)
        root.title('Digital Seed · Два нейрона');root.geometry('1000x680');root.minsize(740,540)
        b=ttk.Frame(root,padding=14);b.pack(fill='both',expand=True)
        ttk.Label(b,text='Как нейроны передают сигнал',font=('Segoe UI',20,'bold')).pack(anchor='w')
        ttk.Label(b,text='A получает сигнал → передаёт его через синапс → B реагирует. Это вычисления, не анимация мозга.').pack(anchor='w',pady=6)
        bar=ttk.Frame(b);bar.pack(fill='x');cb=ttk.Combobox(bar,state='readonly',textvariable=self.kind,values=['Возбуждение','Торможение','Без связи'],width=16);cb.pack(side='left');cb.bind('<<ComboboxSelected>>',lambda _:self.reset())
        ttk.Button(bar,text='Подать импульс A',command=self.pulse).pack(side='left',padx=4);ttk.Button(bar,text='Постоянный сигнал A',command=self.constant).pack(side='left',padx=4);ttk.Button(bar,text='Стоп',command=self.pause).pack(side='left',padx=4);ttk.Button(bar,text='Сброс',command=self.reset).pack(side='left',padx=4)
        ttk.Button(b,text='Пример: A вызывает импульс B',command=self.strong_example).pack(anchor='w',pady=3)
        self.bg_var=tk.BooleanVar(value=False)
        ttk.Checkbutton(b,text='Фоновый ток B (190 пА): увидеть торможение частоты',variable=self.bg_var,command=self.toggle_background).pack(anchor='w',pady=4)
        ttk.Checkbutton(b,text='Научный режим',variable=self.science,command=self.toggle_science).pack(anchor='w')
        self.params=ttk.Frame(b)
        for label,var in [('Вес, пА',self.weight),('Задержка, мс',self.delay),('Затухание τ, мс',self.tau)]:
            ttk.Label(self.params,text=label).pack(side='left');ttk.Entry(self.params,textvariable=var,width=7).pack(side='left',padx=4)
        ttk.Button(self.params,text='Применить и сбросить',command=self.reset).pack(side='left');ttk.Button(self.params,text='Сохранить опыт',command=self.export).pack(side='left')
        self.note=ttk.Label(b,wraplength=850);self.note.pack(anchor='w',pady=5)
        self.canvas=tk.Canvas(b,bg='#101c2c',highlightthickness=0);self.canvas.pack(fill='both',expand=True);self.canvas.bind('<Configure>',lambda _:self.draw())
        self.net=None;self.timer=None;self.reset();self.timer=root.after(30,self.tick);root.protocol('WM_DELETE_WINDOW',self.close)
    def strong_example(self):
        self.kind.set('Возбуждение');self.weight.set('500');self.delay.set('5');self.tau.set('20');self.background=False;self.bg_var.set(False);self.reset();self.pulse()
    def toggle_background(self):self.background=self.bg_var.get()
    def toggle_science(self):
        if self.science.get():self.params.pack(before=self.note,fill='x',pady=4)
        else:self.params.pack_forget()
        self.draw()
    def export(self):
        if not self.net or not self.net.inputs:return
        self.export_root.mkdir(parents=True,exist_ok=True);path=self.export_root/f'synapse-explore-{time.time_ns()}.json';path.write_text(json.dumps({'mode':'exploratory',**self.net.snapshot()},ensure_ascii=False),encoding='utf8');self.note.configure(text=f'Опыт сохранён: {path.name}')
    def close(self):
        self.pause()
        try:self.export()
        except OSError as e:self.note.configure(text=str(e));return
        if self.timer:self.root.after_cancel(self.timer)
        self.root.destroy()
    def reset(self):
        self.pause()
        try:
            w=abs(float(self.weight.get()))*(1 if self.kind.get()=='Возбуждение' else -1 if self.kind.get()=='Торможение' else 0)
            new=Network(2,[Edge(0,1,w,float(self.delay.get()),float(self.tau.get()))])
            self.export();self.net=new;self.left=0;self.note.configure(text='Нажмите «Подать импульс A». Нейрон B не обязан выдать импульс: даже слабая связь меняет его напряжение.');self.draw()
        except (ValueError,OSError) as e:self.note.configure(text=str(e))
    def pulse(self):self.left=round(12/self.net.dt);self.running=True
    def constant(self):self.left=-1;self.running=True
    def pause(self):self.running=False
    def tick(self):
        if self.running:
            try:
                for _ in range(round(1/self.net.dt)):
                    self.net.step([400 if self.left!=0 else 0,190 if self.background else 0]);self.left=max(0,self.left-1) if self.left>0 else self.left
                if self.net.time>=5000:self.pause();self.note.configure(text='Остановка на 5 с модельного времени; сохраните опыт или сбросьте.')
                self.draw()
            except (ArithmeticError,ValueError) as e:self.pause();self.note.configure(text=str(e))
        self.timer=self.root.after(30,self.tick)
    def draw(self):
        if not self.net:return
        c=self.canvas;c.delete('all');w=max(c.winfo_width(),500);h=max(c.winfo_height(),300);x1=.23*w;x2=.77*w;y=90;r=39;net=self.net;now=net.time;edge=net.edges[0];curr=net.currents[0];color='#50d9b2' if edge.weight_pa>0 else '#fb8393' if edge.weight_pa<0 else '#526174'
        c.create_line(x1+r,y,x2-r,y,fill=color,width=4,arrow='last' if edge.weight_pa else 'none',dash=() if edge.weight_pa else (5,5));c.create_text(w/2,y-20,text=f'{"возбуждение" if edge.weight_pa>0 else "торможение" if edge.weight_pa<0 else "нет связи"} · {edge.delay_ms:g} мс',fill=color,font=('Segoe UI',11))
        # In-flight dots are computed from the real queued events, timed in simulated ms.
        for arrival,idx,sent in net.pending:
            frac=max(0,min(1,(now-sent)/(arrival-sent)));x=x1+r+(x2-x1-2*r)*frac;c.create_oval(x-5,y-5,x+5,y+5,fill='#ffcc66',outline='')
        for i,x in enumerate((x1,x2)):
            v=net.cells[i].y[0];recent=net.spikes[i] and now-net.spikes[i][-1]<=3
            c.create_oval(x-r,y-r,x+r,y+r,fill='#ffcc66' if recent else '#253b54',outline=color if i==1 else '#78a7fa',width=3);c.create_text(x,y,text='A' if i==0 else 'B',fill='#101c2c' if recent else '#e9f4ff',font=('Segoe UI',22,'bold'));c.create_text(x,y+r+18,text=f'{v:.2f} мВ · импульсов {len(net.spikes[i])}',fill='#e4f2ff')
        c.create_text(w/2,y+65,text=f'Передано событий: {len(net.events)}  ·  ток связи: {curr:+.2f} пА  ·  {now:.1f} мс',fill='#e4f2ff')
        if net.pending:status='Импульс A находится в пути; B ждёт доставку.'
        elif abs(curr)>.1:status='Синаптический ток '+('возбуждает B.' if curr>0 else 'гиперполяризует B.')+' Постепенно затухает.'
        elif net.events:status='Связь передала сигнал, ток почти затух.'
        else:status='Пока нет доставленного сигнала.'
        c.create_text(w/2,y+88,text=status,fill='#afc5d9',width=w-20,font=('Segoe UI',10))
        top=205;bottom=h-35;start=max(0,now-100);end=max(start+100,now);xx=lambda t:35+(w-65)*(t-start)/(end-start)
        points=[p for p in net.rows if p['t_ms']>=start];lo=min(-100,min(v for p in points for v in p['voltage_mv']));hi=max(-40,max(v for p in points for v in p['voltage_mv']));yy=lambda v:bottom-(bottom-top)*(v-lo)/(hi-lo)
        c.create_line(35,top,35,bottom,fill='#526174');c.create_line(35,bottom,w-30,bottom,fill='#526174')
        for v in (lo,-80,-65,-50):
            c.create_line(35,yy(v),w-30,yy(v),fill='#273b50');c.create_text(28,yy(v),text=f'{v:.0f}',anchor='e',fill='#afc5d9')
        for i,col in enumerate(('#78a7fa','#50d9b2')):
            coords=[q for p in points[::max(1,len(points)//1200)] for q in (xx(p['t_ms']),yy(p['voltage_mv'][i]))]
            if len(coords)>=4:c.create_line(*coords,fill=col,width=2)
            for t in net.spikes[i]:
                if start<=t<=end:c.create_line(xx(t),top+i*10,xx(t),top+i*10+8,fill=col,width=2)
        c.create_text(w/2,h-15,text='Синий A · зелёный B · последние 100 мс · напряжение (мВ)',fill='#afc5d9')
        if self.science.get():c.create_text(w/2,top-12,text=f'dt={net.dt:g} мс | w={edge.weight_pa:g} пА | τ={edge.tau_ms:g} мс | pending={len(net.pending)}',fill='#afc5d9')

def main():
    root=tk.Tk();SynapseLab(root);root.mainloop()
if __name__=='__main__':main()
