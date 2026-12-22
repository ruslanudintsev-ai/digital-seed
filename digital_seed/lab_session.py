"""Exploratory in-memory traces and a replayable event stream. Never official runs."""
from datetime import datetime, timezone
from pathlib import Path
import json
from uuid import uuid4
from .neuron import Cell

MAX_STEPS = 300_000


class LabSession:
    def __init__(self, kind, params=None, dt=None):
        self.cell=Cell(kind,params,dt)
        self.initial=dict(self.cell.params)
        self.actions=[]
        self.samples=[self.cell.sample()]
        self.run_id="explore-"+uuid4().hex
        self.created=datetime.now(timezone.utc).isoformat()

    def drive(self,current,steps):
        if type(steps) is not int or not 1<=steps<=10000:
            raise ValueError("Invalid step count")
        if len(self.samples)+steps>MAX_STEPS:
            raise ValueError("Lab run limit reached; export and reset")
        rows=[]
        for _ in range(steps):
            try:
                row=self.cell.step(current)
            except (ValueError, ArithmeticError, OverflowError):
                if rows:
                    self.actions.append({"kind":"drive","current":float(current),"steps":len(rows)})
                raise
            self.samples.append(row)
            rows.append(row)
        self.actions.append({"kind":"drive","current":float(current),"steps":steps})
        return rows

    def configure(self,params):
        self.cell.set_params(params)
        self.actions.append({"kind":"parameters","params":dict(params)})

    def snapshot(self):
        return {"mode":"exploratory","schema":1,"run_id":self.run_id,
                "created_utc":self.created,"model":self.cell.kind,"input_unit":self.cell.spec.current_unit,
                "dt_ms":self.cell.dt,"initial_parameters":self.initial,
                "actions":self.actions,"samples":self.samples}

    def export(self,root:Path):
        root=Path(root)
        root.mkdir(parents=True,exist_ok=True)
        path=root/(self.run_id+"-"+uuid4().hex[:8]+".json")
        with path.open("x",encoding="utf-8") as out:
            json.dump(self.snapshot(),out,ensure_ascii=False,allow_nan=False,separators=(",",":"))
        return path


def replay(data):
    if data.get("mode")!="exploratory" or data.get("schema")!=1:
        raise ValueError("Only exploratory manifests accepted")
    run=LabSession(data["model"],data["initial_parameters"],data["dt_ms"])
    for action in data["actions"]:
        if action["kind"]=="drive":
            run.drive(action["current"],action["steps"])
        elif action["kind"]=="parameters":
            run.configure(action["params"])
        else:
            raise ValueError("Unknown command")
    return run
