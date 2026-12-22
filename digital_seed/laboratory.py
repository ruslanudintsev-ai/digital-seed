"""Tk desktop laboratory; traces reflect actual Cell.step results."""
import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from collections import deque
from .neuron import SPECS, DRIVE_LIMITS
from .lab_session import LabSession

ROOT=Path(__file__).resolve().parents[1]/".lab-runs"
PRESET={"lif":250., "izh_rs":10., "izh_ib":10., "hh":10.}


class Lab:
    def __init__(self, root, export_root=ROOT):
        self.root=root
        self.export_root=export_root
        self.kind=tk.StringVar(value="lif")
        self.mode=tk.StringVar(value="Простой")
        self.running=False
        self.hold=0.0
        self.remaining=0
        self.session=LabSession("lif")
        self.trace=deque(maxlen=18001)
        self.trace.append(self.session.samples[0])
        self.vars={}
        root.title("Digital Seed · Нейронная лаборатория")
        root.geometry("1100x780")
        root.minsize(880,630)
        root.configure(bg="#101c2c")
        style=ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame",background="#101c2c")
        style.configure("TLabel",background="#101c2c",foreground="#dfe9f4",font=("Segoe UI",10))
        style.configure("Title.TLabel",font=("Segoe UI Semibold",21),foreground="#f0f6fa")
        style.configure("Small.TLabel",font=("Segoe UI",9),foreground="#9eafc3")
        style.configure("TButton",font=("Segoe UI",10),padding=7)
        style.configure("TCheckbutton",background="#101c2c",foreground="#dfe9f4")
        body=ttk.Frame(root,padding=18);body.pack(fill="both",expand=True)
        ttk.Label(body,text="Digital Seed | Нейронная лаборатория",style="Title.TLabel").pack(anchor="w")
        ttk.Label(body,text="Исследовательский режим · отдельный от DS-E001 · реальные вычисления",style="Small.TLabel").pack(anchor="w",pady=(1,12))
        top=ttk.Frame(body);top.pack(fill="x",pady=(0,8))
        ttk.Label(top,text="Модель").pack(side="left")
        self.model=ttk.Combobox(top,state="readonly",values=[v.title for v in SPECS.values()],width=26)
        self.model.current(0);self.model.pack(side="left",padx=8)
        self.model.bind("<<ComboboxSelected>>",lambda _: self.switch())
        mode=ttk.Combobox(top,state="readonly",values=["Простой","Научный"],textvariable=self.mode,width=10)
        mode.pack(side="left",padx=4)
        mode.bind("<<ComboboxSelected>>",lambda _: self.refresh())
        self.runbutton=ttk.Button(top,text="Запустить",command=self.toggle);self.runbutton.pack(side="left",padx=4)
        ttk.Button(top,text="Шаг +1 мс",command=self.step_once).pack(side="left",padx=4)
        ttk.Button(top,text="Сброс",command=self.reset).pack(side="left",padx=4)
        ttk.Button(top,text="Экспорт",command=self.export).pack(side="right")
        links=ttk.Frame(body);links.pack(anchor="w",pady=2)
        ttk.Button(links,text="Два нейрона · связи",command=self.open_synapses).pack(side="left")
        ttk.Button(links,text="Кольцо нейронов",command=self.open_ring).pack(side="left",padx=5)
        ttk.Button(links,text="Пластичность",command=self.open_plastic).pack(side="left",padx=5)
        ttk.Button(links,text="Память",command=self.open_memory).pack(side="left",padx=5)
        ttk.Button(links,text="Самоорганизация",command=self.open_organization).pack(side="left",padx=5)
        ttk.Button(links,text="Обобщение",command=self.open_generalization).pack(side="left",padx=5)
        self.status=ttk.Label(body,style="Small.TLabel");self.status.pack(anchor="w")
        main=ttk.Frame(body);main.pack(fill="both",expand=True,pady=8)
        left=ttk.Frame(main,width=280);left.pack(side="left",fill="y",padx=(0,15))
        left.pack_propagate(False)
        ttk.Label(left,text="Сигналы",font=("Segoe UI Semibold",13)).pack(anchor="w")
        self.unit=ttk.Label(left,style="Small.TLabel");self.unit.pack(anchor="w",pady=(2,8))
        fields=ttk.Frame(left);fields.pack(fill="x")
        self.amplitude=tk.StringVar(value="250")
        self.duration=tk.StringVar(value="30")
        for i,(label,var) in enumerate([("Амплитуда",self.amplitude),("Импульс, мс",self.duration)]):
            ttk.Label(fields,text=label).grid(row=i,column=0,sticky="w")
            ttk.Entry(fields,textvariable=var,width=12).grid(row=i,column=1,padx=6,pady=3,sticky="ew")
        controls=ttk.Frame(left);controls.pack(fill="x",pady=6)
        ttk.Button(controls,text="+ Возбуждение",command=lambda:self.pulse(1)).pack(fill="x",pady=2)
        ttk.Button(controls,text="− Гиперполяризация",command=lambda:self.pulse(-1)).pack(fill="x",pady=2)
        ttk.Button(controls,text="Постоянный ток",command=self.constant).pack(fill="x",pady=2)
        ttk.Button(controls,text="Отключить ток",command=self.zero).pack(fill="x",pady=2)
        self.advanced=ttk.Frame(left)
        ttk.Label(self.advanced,text="Параметры модели",font=("Segoe UI Semibold",13)).pack(anchor="w",pady=(10,4))
        self.param_frame=ttk.Frame(self.advanced);self.param_frame.pack(fill="x")
        ttk.Button(self.advanced,text="Применить параметры",command=self.apply_params).pack(fill="x",pady=4)
        self.detail=ttk.Label(self.advanced,wraplength=255,style="Small.TLabel")
        self.detail.pack(anchor="w",pady=4)
        self.explainer=ttk.Label(left,wraplength=250,style="Small.TLabel")
        self.explainer.pack(anchor="w",pady=12)
        self.canvas=tk.Canvas(main,bg="#142338",highlightthickness=0)
        self.canvas.pack(side="right",fill="both",expand=True)
        self.canvas.bind("<Configure>",lambda _: self.draw())
        self.note=ttk.Label(body,style="Small.TLabel",wraplength=1000)
        self.note.pack(anchor="w")
        self.build_params()
        self.refresh()
        root.after(30,self.tick)
        root.protocol("WM_DELETE_WINDOW",self.close)

    def open_generalization(self):
        from .generalization_lab import GeneralizationLab
        GeneralizationLab(tk.Toplevel(self.root), self.export_root)

    def open_organization(self):
        from .organization_lab import OrganizationLab
        OrganizationLab(tk.Toplevel(self.root), self.export_root)

    def open_memory(self):
        from .memory_lab import MemoryLab
        MemoryLab(tk.Toplevel(self.root), self.export_root)

    def open_plastic(self):
        from .plastic_lab import PlasticLab
        PlasticLab(tk.Toplevel(self.root), self.export_root)

    def open_ring(self):
        from .ring_lab import RingLab
        RingLab(tk.Toplevel(self.root), self.export_root)

    def open_synapses(self):
        from .synapse_lab import SynapseLab
        SynapseLab(tk.Toplevel(self.root), self.export_root)

    def build_params(self):
        for child in self.param_frame.winfo_children():child.destroy()
        self.vars={}
        for i,(name,value) in enumerate(self.session.cell.params.items()):
            v=tk.StringVar(value=str(value));self.vars[name]=v
            ttk.Label(self.param_frame,text=name).grid(row=i,column=0,sticky="w",pady=2)
            ttk.Entry(self.param_frame,textvariable=v,width=12).grid(row=i,column=1,padx=6,sticky="ew")
        self.unit.configure(text="Единица тока: "+self.session.cell.spec.current_unit)
        self.detail.configure(text="dt = "+str(self.session.cell.dt)+" мс · LIF exact; IZH/HH RK4. Параметры не учатся автоматически.")

    def pause(self):
        self.running=False
        self.runbutton.configure(text="Запустить")

    def preserve(self):
        if self.session.actions:
            self.session.export(self.export_root)

    def close(self):
        self.pause()
        try:self.preserve()
        except OSError as e:
            self.note.configure(text=str(e));return
        self.root.destroy()

    def switch(self):
        self.pause()
        try:self.preserve()
        except OSError as e:
            self.note.configure(text=str(e));return
        kind=list(SPECS)[self.model.current()]
        self.kind.set(kind)
        self.session=LabSession(kind)
        self.amplitude.set(str(PRESET[kind]))
        self.hold=0.;self.remaining=0;self.trace.clear();self.trace.append(self.session.samples[0])
        self.build_params();self.refresh()

    def reset(self):
        self.pause()
        try:self.preserve()
        except OSError as e:
            self.note.configure(text=str(e));return
        self.session=LabSession(self.kind.get(),self.session.cell.params)
        self.hold=0.;self.remaining=0;self.trace.clear();self.trace.append(self.session.samples[0]);self.refresh()

    def toggle(self):
        self.running=not self.running
        self.runbutton.configure(text="Пауза" if self.running else "Запустить")

    def read_drive(self):
        value=float(self.amplitude.get())
        if not 0<=value<=DRIVE_LIMITS[self.kind.get()]:
            raise ValueError("Амплитуда вне допустимого диапазона")
        return value

    def pulse(self,sign):
        try:
            i=self.read_drive()*sign;dt=float(self.duration.get())
            if not 0<dt<=1000:raise ValueError("Длительность: 0 < t ≤ 1000 мс")
            n=max(1,round(dt/self.session.cell.dt))
            self.hold=i;self.remaining=n;self.note.configure(text=f"Импульс {i:g}, длительность {n*self.session.cell.dt:g} мс")
            if not self.running:self.toggle()
        except (ValueError,OverflowError) as e:self.note.configure(text=str(e))

    def constant(self):
        try:
            self.hold=self.read_drive();self.remaining=-1
            if not self.running:self.toggle()
        except (ValueError,OverflowError) as e:self.note.configure(text=str(e))

    def zero(self):
        self.hold=0.;self.remaining=0

    def apply_params(self):
        self.pause()
        try:
            self.session.configure({k:float(v.get()) for k,v in self.vars.items()})
            self.note.configure(text="Параметры записаны в журнал в текущий момент.")
            self.refresh()
        except (ValueError,OverflowError) as e:self.note.configure(text=str(e))

    def advance(self,n):
        take=min(n,self.remaining) if self.remaining>0 else n
        self.trace.extend(self.session.drive(self.hold,take))
        if self.remaining>0:
            self.remaining-=take
            if self.remaining==0:self.hold=0.
        if take<n:self.trace.extend(self.session.drive(0.,n-take))

    def step_once(self):
        self.pause()
        try:
            self.advance(round(1/self.session.cell.dt));self.refresh()
        except (ValueError,ArithmeticError,OverflowError) as e:self.note.configure(text=str(e))

    def tick(self):
        if self.running:
            try:
                self.advance(round(2/self.session.cell.dt));self.refresh()
            except (ValueError,ArithmeticError,OverflowError) as e:
                self.pause();self.note.configure(text=str(e))
        self.root.after(30,self.tick)

    def export(self):
        try:
            path=self.session.export(self.export_root)
            self.note.configure(text="Исследовательский журнал сохранён: "+path.name)
        except OSError as e:self.note.configure(text=str(e))

    def refresh(self):
        s=self.session.cell.sample(self.hold)
        extra=("  ·  m/h/n: "+" / ".join(f"{s[k]:.3f}" for k in ("m","h","n"))) if "m" in s else (f"  ·  u: {s['u']:.3f}" if "u" in s else f"  ·  рефрактерность {s['refractory_ms']:.2f} мс")
        simple=self.mode.get()=="Простой"
        if simple:
            self.advanced.pack_forget()
            self.explainer.configure(text="1. Нажми «+ Возбуждение», чтобы подать ток.\n2. Смотри на изменение напряжения клетки.\n3. Золотой свет отмечает реально рассчитанный импульс.\n\nСвязей с другими клетками пока нет.")
            self.status.configure(text=f"Прошло {s['t_ms']:.1f} мс · напряжение {s['voltage_mv']:.1f} мВ · импульсов {s['spike_count']}")
        else:
            if not self.advanced.winfo_manager():self.advanced.pack(fill="x",before=self.explainer)
            self.explainer.configure(text="")
            self.status.configure(text=f"t = {s['t_ms']:.2f} мс   ·   V = {s['voltage_mv']:.2f} мВ   ·   Импульсы: {s['spike_count']}"+extra)
        self.draw()

    def draw(self):
        c=self.canvas;c.delete("all")
        width=c.winfo_width();height=c.winfo_height()
        if width<100 or height<100:return
        if self.mode.get()=="Простой":
            self.draw_simple(width,height);return
        last=self.trace[-1]["t_ms"];lo=max(0.,last-180);hi=max(180.,last)
        points=[p for p in self.trace if p["t_ms"]>=lo]
        if not points:return
        x0,x1=70,width-20
        x=lambda t:x0+(t-lo)/(hi-lo)*(x1-x0)
        def chart(top,bottom,keys,labels,colors,unit,limits=None,spikes=False):
            vals=[p[k] for p in points for k in keys]
            amin,amax=limits if limits else (min(vals+[0]),max(vals+[0]))
            if amax-amin<.01:amax=amin+.01
            y=lambda a:bottom-(a-amin)/(amax-amin)*(bottom-top)
            for j in range(5):
                value=amin+(amax-amin)*j/4
                ty=y(value);c.create_line(x0,ty,x1,ty,fill="#2b3b50")
                c.create_text(x0-8,ty,text=f"{value:.2g}",fill="#a5b8cb",anchor="e",font=("Segoe UI",9))
            c.create_text(x0,top-12,text=unit,anchor="sw",fill="#dfe9f4",font=("Segoe UI",11))
            for k,col in zip(keys,colors):
                stride=max(1,len(points)//1800)
                sampled=points[::stride]
                if sampled[-1] is not points[-1]:sampled.append(points[-1])
                line=[coord for p in sampled for coord in (x(p["t_ms"]),y(p[k]))]
                if len(line)>=4:c.create_line(*line,fill=col,width=1.6)
            if spikes:
                for p in points:
                    for t in p["spikes_ms"]:
                        if lo<=t<=hi:c.create_line(x(t),top,x(t),top+12,fill="#ffcc66",width=1.5)
            for j,(l,col) in enumerate(zip(labels,colors)):
                c.create_text(x1-85*j,top-12,text=l,anchor="se",fill=col,font=("Segoe UI",9))
        top=32;h=(height-100)/(4 if "m" in points[0] else 3)
        vals=[p["voltage_mv"] for p in points];vmin=min(-90.,min(vals));vmax=max(40.,max(vals))
        chart(top,top+h,["voltage_mv"],["V"],["#50d9b2"],"Мембранный потенциал · мВ",(vmin,vmax),True)
        top+=h+25
        chart(top,top+h*.7,["input"],["I"],["#f8c66c"],"Входной ток · "+self.session.cell.spec.current_unit)
        top+=h*.7+26
        if "m" in points[0]:
            chart(top,top+h*.72,["m","h","n"],["m","h","n"],["#56d8b4","#f3b66a","#78a7fa"],"Воротные переменные HH",(0,1))
            top+=h*.72+26
            chart(top,top+h*.72,["I_Na","I_K","I_L"],["Na","K","leak"],["#56d8b4","#f3b66a","#78a7fa"],"Ионные токи HH · µA/cm²")
        elif "u" in points[0]:chart(top,top+h*.72,["u"],["u"],["#78a7fa"],"Восстановление Izhikevich")
        else:chart(top,top+h*.72,["refractory_ms"],["ref"],["#78a7fa"],"Рефрактерность · мс",(0,max(2.,self.session.cell.params["refractory"])))
        c.create_text(x0,height-15,text=f"{lo:.0f} мс",fill="#a5b8cb",anchor="w")
        c.create_text(x1,height-15,text=f"{hi:.0f} мс",fill="#a5b8cb",anchor="e")


    def draw_simple(self,w,h):
        c=self.canvas
        current=self.trace[-1];t=current["t_ms"];v=current["voltage_mv"]
        last_spike=next((x for r in reversed(self.trace) for x in reversed(r["spikes_ms"])),None)
        recent=last_spike is not None and 0<=t-last_spike<=20
        signal=current["input"]
        cx,cy=w*.47,h*.35
        r=min(w*.115,h*.16)
        wire="#78a7fa" if signal>0 else "#e799b0" if signal<0 else "#51667c"
        # Schematic only: arrows are illustrative, not additional simulated cells/synapses.
        for dy in (-40,0,40):
            c.create_line(28,cy+dy,cx-r,cy,fill=wire,width=3,smooth=True,arrow="last")
        c.create_text(30,cy-70,text="Входной ток",anchor="w",fill="#b7c9df",font=("Segoe UI",12))
        c.create_text(30,cy+62,text=f"{signal:g} {self.session.cell.spec.current_unit}",anchor="w",fill=wire,font=("Segoe UI",12))
        intensity=max(0,min(1,(v+80)/100))
        red=int(28+25*intensity);green=int(69+115*intensity);blue=int(83+65*intensity)
        fill=f"#{red:02x}{green:02x}{blue:02x}"
        c.create_oval(cx-r,cy-r,cx+r,cy+r,fill=fill,outline="#ffcc66" if recent else "#50d9b2",width=5 if recent else 2)
        c.create_text(cx,cy-11,text="Нейрон",fill="#fff",font=("Segoe UI Semibold",15))
        c.create_text(cx,cy+16,text=f"{v:.1f} мВ",fill="#fff",font=("Segoe UI",14))
        end=w-35;c.create_line(cx+r,cy,end,cy,width=4,fill="#51667c",arrow="last")
        if recent:
            frac=min(1,(t-last_spike)/20);px=cx+r+frac*(end-cx-r)
            c.create_oval(px-8,cy-8,px+8,cy+8,fill="#ffcc66",outline="")
        c.create_text(end,cy-43,text="Выходной импульс",fill="#b7c9df",anchor="e",font=("Segoe UI",12))
        c.create_text(end,cy+47,text=str(current["spike_count"])+" всего",fill="#ffcc66" if recent else "#b7c9df",anchor="e",font=("Segoe UI",12))
        text="Нейрон в покое; входной ток отключён."
        if signal>0:text="Положительный ток воздействует на мембрану."
        elif signal<0:text="Отрицательный ток гиперполяризует клетку."
        if recent:text="Нейрон недавно сгенерировал импульс. Это реальное событие расчёта."
        elif "refractory_ms" in current and current["refractory_ms"]>0:text="Клетка восстанавливается после импульса."
        elif signal==0 and abs(v-self.session.cell.params.get("rest",-65))>=2:text="Ток отключён; внутреннее состояние ещё меняется."
        c.create_text(w/2,h*.08,text=text,fill="#edf6fa",width=w-35,font=("Segoe UI",13))
        c.create_text(w/2,h*.59,text="Схема одной клетки · движение метки замедлено для наблюдения",fill="#a5b8cb",font=("Segoe UI",10))
        top=h*.69;bottom=h-26;lo=max(0,t-120);hi=max(120,t)
        points=[p for p in self.trace if p["t_ms"]>=lo]
        vals=[p["voltage_mv"] for p in points];low=min(-85,min(vals));high=max(40,max(vals))
        x=lambda t:30+(t-lo)/(hi-lo)*(w-60);y=lambda v:bottom-(v-low)/(high-low)*(bottom-top)
        c.create_rectangle(30,top,w-30,bottom,outline="#2b3b50")
        c.create_text(30,top-10,text="Напряжение во времени (реальный график)",fill="#dfe9f4",anchor="sw",font=("Segoe UI",11))
        line=[q for p in points[::max(1,len(points)//1500)] for q in (x(p["t_ms"]),y(p["voltage_mv"]))]
        if len(line)>=4:c.create_line(*line,fill="#50d9b2",width=2)
        for p in points:
            for spike in p["spikes_ms"]:
                if lo<=spike<=hi:c.create_line(x(spike),top,x(spike),top+10,fill="#ffcc66",width=2)


def main():
    root=tk.Tk();Lab(root);root.mainloop()


if __name__=="__main__":main()
