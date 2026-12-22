"""Small fixed ring exploratory view. The scheduler is the official Network."""
import tkinter as tk
from tkinter import ttk
from math import sin,cos,pi,hypot
from pathlib import Path
import json,time
from .synapse import Network,Edge

class RingLab:
    def __init__(self,root,export_root=None):
        self.root=root;self.export_root=export_root or Path(__file__).resolve().parents[1]/'.lab-runs';self.net=None;self.running=False;self.left=0;self.timer=None
        self.size=tk.StringVar(value='6');self.kind=tk.StringVar(value='Замкнутое');self.weight=tk.StringVar(value='500');self.delay=tk.StringVar(value='5');self.inhibition=tk.StringVar(value='50');self.science=tk.BooleanVar(value=False)
        root.title('Digital Seed · Кольцо нейронов');root.geometry('970x690');root.minsize(740,540)
        body=ttk.Frame(root,padding=15);body.pack(fill='both',expand=True);ttk.Label(body,text='Возвращается ли сигнал?',font=('Segoe UI',20,'bold')).pack(anchor='w');ttk.Label(body,text='Подайте один короткий сигнал. Дальше нейроны взаимодействуют без внешней помощи.').pack(anchor='w',pady=5)
        bar=ttk.Frame(body);bar.pack(fill='x')
        for title,var,values in [('Нейронов',self.size,['3','6']),('Связь',self.kind,['Замкнутое','Разомкнутое','Тормозное']),('Вес, пА',self.weight,['100','300','500']),('Задержка, мс',self.delay,['2','5','10']),('Доп. торможение',self.inhibition,['0','50','100','200','300'])]:
            ttk.Label(bar,text=title).pack(side='left',padx=(5,2));cb=ttk.Combobox(bar,textvariable=var,values=values,state='readonly',width=11 if title=='Связь' else 4);cb.pack(side='left');cb.bind('<<ComboboxSelected>>',lambda _:self.reset())
        controls=ttk.Frame(body);controls.pack(fill='x',pady=7)
        ttk.Button(controls,text='Подать один сигнал',command=self.pulse).pack(side='left');ttk.Button(controls,text='Пауза',command=self.pause).pack(side='left',padx=4);ttk.Button(controls,text='Продолжить',command=self.resume).pack(side='left');ttk.Button(controls,text='Сброс',command=self.reset).pack(side='left',padx=4);ttk.Button(controls,text='Сохранить',command=self.export).pack(side='left');ttk.Checkbutton(controls,text='Научный режим',variable=self.science,command=self.draw).pack(side='right')
        self.note=ttk.Label(body,wraplength=880);self.note.pack(anchor='w');self.canvas=tk.Canvas(body,bg='#101c2c',highlightthickness=0);self.canvas.pack(fill='both',expand=True);self.canvas.bind('<Configure>',lambda _:self.draw());self.reset();self.timer=root.after(30,self.tick);root.protocol('WM_DELETE_WINDOW',self.close)
    def pause(self):self.running=False
    def resume(self):
        if self.net.time<1000 and not self.stopped:self.running=True
    def pulse(self):
        if self.net.time!=0:
            self.reset()
            if self.net.time!=0:return
        self.left=round(12/self.net.dt);self.running=True
    def export(self):
        if not self.net or not self.net.inputs:return
        self.export_root.mkdir(parents=True,exist_ok=True);p=self.export_root/f'ring-explore-{time.time_ns()}.json';p.write_text(json.dumps({'mode':'exploratory','stop_reason':self.stopped,**self.net.snapshot()},ensure_ascii=False),encoding='utf8');self.note.configure(text=f'Сохранено: {p.name}')
    def reset(self):
        self.pause()
        try:self.export()
        except OSError as e:self.note.configure(text=str(e));return
        n=int(self.size.get());w=float(self.weight.get());d=float(self.delay.get());edges=[Edge(i,i+1,w,d,20) for i in range(n-1)]
        if self.kind.get()!='Разомкнутое':edges.append(Edge(n-1,0,-w if self.kind.get()=='Тормозное' else w,d,20))
        inhibition=float(self.inhibition.get())
        if n>=3 and inhibition and self.kind.get()=='Замкнутое':
            edges.extend(Edge(i,(i+2)%n,-inhibition,d,10) for i in range(n))
        self.net=Network(n,edges,.05,recurrent=True);self.left=0;self.stopped='';self.note.configure(text='Покой. Нажмите «Подать один сигнал».');self.draw()
    def close(self):
        self.pause()
        try:self.export()
        except OSError as e:self.note.configure(text=str(e));return
        if self.timer:self.root.after_cancel(self.timer)
        self.root.destroy()
    def tick(self):
        if self.running:
            try:
                for _ in range(min(round(1/self.net.dt),max(0,round((1000-self.net.time)/self.net.dt)))):
                    self.net.step([400 if self.left else 0]+[0]*(self.net.n-1));self.left=max(0,self.left-1)
                if self.net.time>=1000-1e-8:self.pause();self.note.configure(text='1000 мс: окончание наблюдения.')
                elif self.left:self.note.configure(text='Внешний сигнал подаётся только A.')
                else:self.note.configure(text='Внешний сигнал отключён. Наблюдаем только взаимодействие нейронов.')
            except (ValueError,ArithmeticError) as e:self.pause();self.stopped=str(e);self.note.configure(text='Остановка по ограничителю: '+self.stopped+'; это исход опыта, не скрываем.')
            self.draw()
        self.timer=self.root.after(30,self.tick)
    def draw(self):
        if not self.net:return
        c=self.canvas;c.delete('all');w=max(c.winfo_width(),600);h=max(c.winfo_height(),340);net=self.net;n=net.n;rad=min(w*.32,(h-110)*.38);center=(w/2,(h-70)/2);p=[(center[0]+rad*cos(-pi/2+2*pi*i/n),center[1]+rad*sin(-pi/2+2*pi*i/n)) for i in range(n)];r=26;now=net.time
        def line(e):
            a,b=p[e.source],p[e.target];dx,dy=b[0]-a[0],b[1]-a[1];l=hypot(dx,dy);return (a[0]+r*dx/l,a[1]+r*dy/l,b[0]-r*dx/l,b[1]-r*dy/l)
        for j,e in enumerate(net.edges):
            x,y,u,v=line(e);col='#50d9b2' if e.weight_pa>0 else '#fb8393';c.create_line(x,y,u,v,fill=col,width=3,arrow='last');
            if self.science.get():c.create_text((x+u)/2,(y+v)/2+12,text=f'{net.currents[j]:+.1f} пА',fill='#dce8f7')
        for arr,idx,sent in net.pending:
            x,y,u,v=line(net.edges[idx]);f=max(0,min(1,(now-sent)/(arr-sent)));x,y=x+(u-x)*f,y+(v-y)*f;c.create_oval(x-5,y-5,x+5,y+5,fill='#ffcc66',outline='')
        for i,(x,y) in enumerate(p):
            recent=net.spikes[i] and now-net.spikes[i][-1]<=3;c.create_oval(x-r,y-r,x+r,y+r,fill='#ffcc66' if recent else '#243b55',outline='#78a7fa',width=2);c.create_text(x,y,text=chr(65+i),fill='#101c2c' if recent else 'white',font=('Segoe UI',18,'bold'));c.create_text(x,y+r+13,text=f'{net.cells[i].y[0]:.1f} мВ · {len(net.spikes[i])}',fill='#dce8f7',font=('Segoe UI',9))
        c.create_text(w/2,h-46,text=f'Время {now:.1f} мс · спайков {sum(map(len,net.spikes))} · доставлено {len(net.events)} · в пути {len(net.pending)}',fill='#dce8f7',font=('Segoe UI',12));c.create_text(w/2,h-20,text='Золотые точки — события в пути. Зелёный — возбуждение, красный — торможение.',fill='#afc5d9')

def main():
    root=tk.Tk();RingLab(root);root.mainloop()
if __name__=='__main__':main()
