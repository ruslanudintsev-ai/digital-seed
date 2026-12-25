"""Fixed learners. No generator or evaluator metadata enters these interfaces."""
import copy
import hashlib
import importlib.util
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
HIST = ROOT / "experiments/DS-ADAPTIVE-REPRESENTATION/model.py"
HIST_SHA = "dbde3d9a847312223c2969d896d620ce3ec2543639a0b1b5a734d5250a92479f"
if hashlib.sha256(HIST.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != HIST_SHA:
    raise RuntimeError("historical source changed")
spec = importlib.util.spec_from_file_location("historical_r6", HIST)
historical = importlib.util.module_from_spec(spec)
spec.loader.exec_module(historical)


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)


class Ridge:
    def __init__(self):
        self.n = 0
        self.sx = np.zeros(32)
        self.sy = 0.
        self.xx = np.zeros((32, 32))
        self.xy = np.zeros(32)
        self.weight = None
        self.bias = 0.

    def prepare(self):
        if self.weight is None and self.n:
            g = self.xx - np.outer(self.sx, self.sx) / self.n
            h = self.xy - self.sx * (self.sy / self.n)
            self.weight = np.linalg.solve(g + np.eye(32), h)
            self.bias = self.sy / self.n - self.sx @ self.weight / self.n

    def predict(self, b):
        self.prepare()
        return 1 if not self.n or b @ self.weight + self.bias >= 0 else -1

    def observe(self, a, b, y):
        self.n += 1
        self.sx += b
        self.sy += y
        self.xx += np.outer(b, b)
        self.xy += b * y
        self.weight = None


class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(32, 64, num_layers=1, batch_first=True)
        self.out = nn.Linear(64, 1)

    def forward(self, x):
        _, h = self.gru(x)
        return self.out(h[-1]).squeeze(-1)


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(32, 32)
        self.position = nn.Parameter(torch.empty(2, 32))
        nn.init.normal_(self.position, std=.02)
        self.encoder = nn.TransformerEncoderLayer(
            d_model=32, nhead=4, dim_feedforward=64, dropout=0,
            activation="gelu", batch_first=True, norm_first=False)
        self.out = nn.Linear(32, 1)
        self.register_buffer("mask", torch.triu(torch.full((2, 2), float("-inf")), diagonal=1))

    def forward(self, x):
        h = self.encoder(self.input(x) + self.position, src_mask=self.mask)
        return self.out(h[:, 1]).squeeze(-1)


class Neural:
    def __init__(self, method, seed):
        tag = 80 if method == "gru" else 81
        init = int(np.random.SeedSequence([seed, tag]).generate_state(1)[0])
        torch.manual_seed(init)
        self.net = GRU() if method == "gru" else Transformer()
        self.opt = torch.optim.Adam(self.net.parameters(), lr=.001, betas=(.9, .999),
                                    eps=1e-8, weight_decay=0)
        self.updates = 0

    @staticmethod
    def tensor(a, b):
        return torch.from_numpy(np.stack((a, b)).astype(np.float32)).unsqueeze(0)

    def predict(self, a, b):
        with torch.no_grad():
            return 1 if self.net(self.tensor(a, b)).item() >= 0 else -1

    def observe(self, a, b, y):
        self.opt.zero_grad(set_to_none=True)
        logit = self.net(self.tensor(a, b))
        loss = nn.functional.binary_cross_entropy_with_logits(logit, torch.tensor([(y+1)/2]))
        loss.backward()
        nn.utils.clip_grad_norm_(self.net.parameters(), 1.)
        self.opt.step()
        self.updates += 1

    def state(self):
        return {"net": self.net.state_dict(), "opt": self.opt.state_dict(), "updates": self.updates}

    def load(self, state):
        if set(state) != {"net", "opt", "updates"}:
            raise ValueError("incomplete neural state")
        self.net.load_state_dict(state["net"], strict=True)
        opt = state["opt"]
        if set(opt) != {"state", "param_groups"} or len(opt["param_groups"]) != 1:
            raise ValueError("incomplete optimizer")
        ids = opt["param_groups"][0]["params"]
        if len(ids) != len(list(self.net.parameters())):
            raise ValueError("optimizer parameter count")
        if state["updates"] and set(opt["state"]) != set(ids):
            raise ValueError("missing optimizer slots")
        for idx, param in zip(ids, self.net.parameters()):
            if state["updates"]:
                slot = opt["state"][idx]
                if set(slot) != {"step", "exp_avg", "exp_avg_sq"} or any(
                    slot[k].shape != param.shape for k in ("exp_avg", "exp_avg_sq")
                ):
                    raise ValueError("incomplete optimizer slot")
        self.opt.load_state_dict(opt)
        self.updates = state["updates"]


METHODS = ("r6", "ridge", "gru", "transformer")


class Models:
    def __init__(self, seed):
        self.models = {}
        for m in METHODS:
            torch.manual_seed(seed)
            self.models[m] = (historical.Learner("r6", seed) if m == "r6" else
                              Ridge() if m == "ridge" else Neural(m, seed))

    def predict(self, m, a, b):
        obj = self.models[m]
        return obj.predict(b) if m in ("r6", "ridge") else obj.predict(a, b)

    def observe(self, m, a, b, y):
        self.models[m].observe(a, b, y)

    def frozen(self):
        return copy.deepcopy(self)

    def batch(self, m, frames, zero_first=False):
        obj = self.models[m]
        a, b = frames[:, 0], frames[:, 1]
        if m == "r6":
            if not obj.n:
                return np.ones(len(b), dtype=np.int8)
            obj.predict(b[0])  # populate cache on frozen copy only
            return np.where(b @ obj.weight + obj.bias >= 0, 1, -1).astype(np.int8)
        if m == "ridge":
            obj.prepare()
            return (np.ones(len(b), dtype=np.int8) if not obj.n else
                    np.where(b @ obj.weight + obj.bias >= 0, 1, -1).astype(np.int8))
        x = frames.astype(np.float32, copy=True)
        if zero_first:
            x[:, 0] = 0
        with torch.no_grad():
            logits = obj.net(torch.from_numpy(x)).numpy()
        return np.where(logits >= 0, 1, -1).astype(np.int8)

    def state(self):
        out = {}
        for m, obj in self.models.items():
            if isinstance(obj, Neural):
                out[m] = obj.state()
            elif m == "r6":
                out[m] = {k: (v.bit_generator.state if k == "rng" else v)
                          for k, v in vars(obj).items()}
            else:
                out[m] = vars(obj).copy()
        return out

    def load(self, state):
        if set(state) != set(METHODS):
            raise ValueError("missing method")
        for m, obj in self.models.items():
            s = state[m]
            if isinstance(obj, Neural):
                obj.load(s)
            else:
                expected = set(vars(obj))
                if m == "r6" and "bias" in s:
                    expected.add("bias")
                if set(s) != expected:
                    raise ValueError("incomplete linear state")
                if m == "r6":
                    if s["method"] != "r6" or s["xx"].shape != (32, 32) or s["x"].shape != (512, 32):
                        raise ValueError("invalid R6")
                    obj.rng.bit_generator.state = s["rng"]
                for k, v in s.items():
                    if k != "rng":
                        setattr(obj, k, v)

