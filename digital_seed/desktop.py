"""Local desktop interface. The user, not another AI, provides demonstrations."""
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
import argparse
import copy
from .session import load, save, rebuild, apply, digest


class Chat:
    def __init__(self, root, path):
        self.root, self.path = root, path
        self.state = load(path)
        rebuild(self.state)
        root.title("Digital Seed")
        root.geometry("700x720")
        root.minsize(440, 480)
        root.configure(bg="#f4f7f5")
        style = ttk.Style(root)
        style.theme_use("clam")
        style.configure("TFrame", background="#f4f7f5")
        style.configure("TLabel", background="#f4f7f5", foreground="#203732", font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI Semibold", 20))
        style.configure("TButton", font=("Segoe UI", 10), padding=8)
        style.configure("Accent.TButton", background="#17765a", foreground="white")
        body = ttk.Frame(root, padding=18)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Digital Seed", style="Title.TLabel").pack(anchor="w")
        self.status = ttk.Label(body)
        self.status.pack(anchor="w", pady=(4, 12))
        history_frame = ttk.Frame(body)
        history_frame.pack(fill="both", expand=True)
        self.history = tk.Text(history_frame, wrap="word", font=("Segoe UI", 12),
                               bg="white", fg="#203732", relief="flat", padx=14, pady=12,
                               state="disabled", cursor="arrow")
        self.history.pack(side="left", fill="both", expand=True)
        scrollbar = ttk.Scrollbar(history_frame, command=self.history.yview)
        scrollbar.pack(side="right", fill="y")
        self.history.configure(yscrollcommand=scrollbar.set)
        self.history.tag_configure("user", foreground="#234c88", spacing1=10, spacing3=5)
        self.history.tag_configure("seed", foreground="#17765a", spacing3=8)
        self.history.tag_configure("event", foreground="#687976", font=("Segoe UI", 10), spacing3=8)
        ttk.Label(body, text="Сообщение или пример правильного ответа").pack(anchor="w", pady=(12, 4))
        self.entry = ttk.Entry(body, font=("Segoe UI", 12))
        self.entry.pack(fill="x", ipady=5)
        self.entry.bind("<Return>", lambda _: self.submit(False))
        controls = ttk.Frame(body)
        controls.pack(fill="x", pady=(8, 2))
        ttk.Button(controls, text="Отправить", style="Accent.TButton",
                   command=lambda: self.submit(False)).pack(side="left", padx=(0, 8))
        self.teach = ttk.Button(controls, text="Научить ответу", command=lambda: self.submit(True))
        self.teach.pack(side="left", padx=(0, 8))
        self.approve = ttk.Button(controls, text="Ответ верный", command=self.confirm)
        self.approve.pack(side="left")
        self.hint = ttk.Label(body, text="", wraplength=620)
        self.hint.pack(anchor="w", pady=(8, 0))
        self.refresh()
        self.entry.focus_set()

    def refresh(self):
        learner, pending = rebuild(self.state)
        self.history.configure(state="normal")
        self.history.delete("1.0", "end")
        for e in self.state["events"]:
            if e["kind"] == "observation":
                self.history.insert("end", "Ты: "+e["text"]+"\n", "user")
                shown = e["prediction"] if e["prediction"] is not None else "[нет ответа]"
                self.history.insert("end", "Digital Seed: "+shown+"\n", "seed")
            else:
                self.history.insert("end", "Обучение: "+e["answer"]+"\n", "event")
        self.history.configure(state="disabled")
        self.history.see("end")
        self.status.configure(text=f"События: {len(self.state['events'])}   ·   Память: {len(learner.memory)}   ·   Локально")
        self.teach.configure(state="normal" if pending is not None else "disabled")
        last = self.state["events"][-1] if self.state["events"] else {}
        self.approve.configure(state="normal" if pending is not None and last.get("prediction") is not None else "disabled")
        self.hint.configure(text="Обычные сообщения не учат готовым ответам. Для демонстрации нажми «Научить ответу»." if pending is not None else "Напиши сообщение и посмотри, что он ответит.")

    def perform(self, **action):
        # Detect another writer rather than overwriting recent experience.
        current = load(self.path)
        if digest(current) != digest(self.state):
            self.state = current
            self.refresh()
            raise ValueError("Журнал обновился. Повтори действие.")
        candidate = copy.deepcopy(self.state)
        apply(candidate, **action)
        save(self.path, candidate)
        self.state = candidate
        self.refresh()

    def submit(self, teaching):
        text = self.entry.get()
        if not text:
            return
        try:
            self.perform(**({"feedback": text} if teaching else {"observation": text}))
        except (ValueError, OSError) as exc:
            self.hint.configure(text=str(exc))
            return
        self.entry.delete(0, "end")
        self.entry.focus_set()

    def confirm(self):
        last = self.state["events"][-1] if self.state["events"] else {}
        if last.get("kind") != "observation" or last.get("prediction") is None:
            return
        try:
            self.perform(feedback=last["prediction"])
        except (ValueError, OSError) as exc:
            self.hint.configure(text=str(exc))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, default=Path(".seed-state/session.json"))
    args = parser.parse_args()
    root = tk.Tk()
    try:
        chat = Chat(root, args.state)
    except (ValueError, OSError) as exc:
        messagebox.showerror("Digital Seed", str(exc))
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
