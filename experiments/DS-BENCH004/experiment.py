"""Isolated CPU comparison. E024 is loaded from an immutable Git object."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
import types

HERE = Path(__file__).resolve().parent
E024_COMMIT = '0b477c0105ebbf11ab8d2bb7d9c1a17a06483ec2'
E024_SHA = 'e84e46e73341b6b8ee1c9c54fd206b8edaf1274fc8ef79433152210d1a1a92f0'
SEEDS = tuple(range(440100, 440108))
DEV = (440001, 440002)
METHODS = ('mixture', 'flat', 'mlp', 'gru', 'transformer')
CHECKS = (16, 32, 64, 128, 256)
CONFIG = {'width': 32, 'lr': 0.003, 'steps': 2, 'batch': 16}


def load_e024():
    raw = subprocess.check_output(['git', 'show', E024_COMMIT + ':experiments/DS-E024/experiment.py'])
    raw = raw.replace(b'\r\n', b'\n')
    if hashlib.sha256(raw).hexdigest() != E024_SHA:
        raise RuntimeError('E024 source hash mismatch')
    mod = types.ModuleType('frozen_e024')
    mod.__file__ = str(HERE / 'frozen_e024.py')
    exec(compile(raw, '<frozen E024>', 'exec'), mod.__dict__)
    return mod


def bits(k):
    return [(k >> i) & 1 for i in range(6)]


def score(predict, keys, truth):
    ps = predict(keys)
    loss = acc = 0.0
    for k, row in zip(keys, ps):
        for p, y in zip(row, truth[k]):
            p = min(1 - 1e-7, max(1e-7, float(p)))
            loss -= math.log2(p if y else 1-p)
            acc += (p >= .5) == bool(y)
    bykey = dict(zip(keys, ps))
    states = sorted({k & 15 for k in keys})
    regret = success = 0.0
    for s in states:
        actions = [s | (a << 4) for a in range(4)]
        best = max(bykey[k][0] for k in actions)
        chosen = [k for k in actions if abs(bykey[k][0] - best) <= 1e-12]
        achieved = statistics.mean(truth[k][0] for k in chosen)
        success += achieved
        regret += max(truth[k][0] for k in actions) - achieved
    return {'loss_bits': loss / (3*len(keys)), 'accuracy': acc / (3*len(keys)),
            'goal_regret': regret / len(states), 'goal_success': success / len(states)}


def timed(fn):
    c, w = time.process_time(), time.perf_counter()
    result = fn()
    return result, (time.process_time()-c, time.perf_counter()-w)


def addtime(total, t):
    total[0] += t[0]
    total[1] += t[1]


class Statistical:
    def __init__(self, name, e):
        self.name = name
        self.models = [e.Tables(e.PAIRS) if name == 'mixture' else e.Flat() for _ in range(3)]

    def update(self, batch, mode, history, rng):
        for k, ys in batch:
            for m, y in zip(self.models, ys):
                m.update(k, y)

    def predict(self, keys):
        return [[m.predict(k) for m in self.models] for k in keys]

    def size(self):
        return {'parameters': 0, 'state_bytes': len(json.dumps([m.__dict__ for m in self.models]).encode()),
                'optimizer_bytes': 0, 'replay_bytes': 0}


def torch_setup():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return torch


def neural_class(torch):
    nn = torch.nn

    class Network(nn.Module):
        def __init__(self, kind, width):
            super().__init__()
            self.kind = kind
            if kind == 'mlp':
                self.net = nn.Sequential(nn.Linear(6, width), nn.Tanh(), nn.Linear(width, width),
                                         nn.Tanh(), nn.Linear(width, 3))
            elif kind == 'gru':
                self.rnn = nn.GRU(7, width, batch_first=True)
                self.head = nn.Linear(width, 3)
            else:
                self.embed = nn.Linear(1, width)
                self.pos = nn.Parameter(torch.randn(1, 6, width) * .02)
                layer = nn.TransformerEncoderLayer(width, 4, width*2, dropout=0., batch_first=True)
                self.enc = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
                self.head = nn.Linear(width, 3)
            self.register_buffer('positions', torch.eye(6))

        def forward(self, x):
            if self.kind == 'mlp':
                return self.net(x)
            if self.kind == 'gru':
                pos = self.positions.expand(len(x), -1, -1)
                _, h = self.rnn(torch.cat((x.unsqueeze(-1), pos), dim=-1))
                return self.head(h[-1])
            return self.head(self.enc(self.embed(x.unsqueeze(-1)) + self.pos).mean(1))
    return Network


class Neural:
    def __init__(self, name, torch, seed, config):
        self.t = torch
        self.config = config
        torch.manual_seed(seed)
        self.net = neural_class(torch)(name, config['width'])
        self.opt = torch.optim.Adam(self.net.parameters(), lr=config['lr'])
        self.steps = 0
        self.replay_bytes = 0

    def update(self, batch, mode, history, rng):
        for step in range(self.config['steps']):
            selected = (rng.choices(history, k=len(batch)) if mode == 'rehearsal' and step % 2 and history else batch)
            x = self.t.tensor([bits(k) for k, _ in selected], dtype=self.t.float32)
            y = self.t.tensor([v for _, v in selected], dtype=self.t.float32)
            self.opt.zero_grad(set_to_none=True)
            loss = self.t.nn.functional.binary_cross_entropy_with_logits(self.net(x), y)
            loss.backward()
            self.opt.step()
            self.steps += 1
        if mode == 'rehearsal':
            self.replay_bytes = len(history) * 9  # logical packed bit values stored as bytes

    def predict(self, keys):
        with self.t.no_grad():
            x = self.t.tensor([bits(k) for k in keys], dtype=self.t.float32)
            return self.net(x).sigmoid().tolist()

    def size(self):
        nb = lambda x: x.numel() * x.element_size()
        return {'parameters': sum(p.numel() for p in self.net.parameters()),
                'state_bytes': sum(nb(v) for v in self.net.state_dict().values()),
                'optimizer_bytes': sum(nb(v) for st in self.opt.state.values() for v in st.values()
                                       if self.t.is_tensor(v)), 'replay_bytes': self.replay_bytes}


def trajectory(name, e, torch, seed, config, mode, continual=False):
    held, parents, funcs, truth, stream, fixed = e.world(seed)
    train = [s for s in range(16) if s not in held]
    random.Random(seed + 77).shuffle(train)
    a, b = train[:6], train[6:]
    heldkeys = [k for k in range(64) if (k & 15) in held]
    akeys = [k for k in range(64) if (k & 15) in a]
    bkeys = [k for k in range(64) if (k & 15) in b]
    if continual:
        rng = random.Random(seed + 88)
        stream = [(k, truth[k]) for group in (a, b, a) for _ in range(128)
                  for k in [rng.choice(group) | (rng.randrange(4) << 4)]]
    make = lambda: Statistical(name, e) if name in ('mixture', 'flat') else Neural(name, torch, seed, config)
    model, init = timed(make)
    rng = random.Random(seed + 99)
    history = []
    train_time, infer_time = [0., 0.], [0., 0.]
    snapshots = {}
    checkpoints = (128, 256, 384) if continual else CHECKS
    for offset in range(0, len(stream), config['batch']):
        batch = stream[offset:offset+config['batch']]
        _, elapsed = timed(lambda: model.update(batch, mode, history, rng))
        addtime(train_time, elapsed)
        history.extend(batch)
        n = len(history)
        if n in checkpoints:
            groups = {'A': akeys, 'B': bkeys, 'held': heldkeys} if continual else {'held': heldkeys}
            scores = {}
            for group, keys in groups.items():
                val, elapsed = timed(lambda: score(model.predict, keys, truth))
                addtime(infer_time, elapsed)
                scores[group] = val
            snapshots[str(n)] = {'scores': scores, 'train_cpu_wall': train_time.copy(),
                                'infer_cpu_wall': infer_time.copy()}
    size = model.size()
    # Replay stores six input bits and three outcomes in this logical representation.
    if mode == 'rehearsal' and name not in ('mixture', 'flat'):
        size['replay_bytes'] = len(history) * 9
    hit = next((int(n) for n, s in snapshots.items()
                if s['scores']['held']['loss_bits'] <= .5 and s['scores']['held']['accuracy'] >= .8), None)
    return {'snapshots': snapshots, 'size': size, 'init_cpu_wall': init,
            'observations': len(history), 'optimizer_steps': getattr(model, 'steps', 0),
            'statistical_updates': len(history)*3*(15 if name == 'mixture' else 1) if name in ('mixture','flat') else 0,
            'training_example_presentations': getattr(model, 'steps', 0)*config['batch'] if name not in ('mixture','flat') else len(history),
            'first_held_quality_n': hit,
            'first_held_quality_train_cpu_wall': snapshots[str(hit)]['train_cpu_wall'] if hit else None}


def worker(name, dev=False):
    e = load_e024()
    torch = None
    if name not in ('mixture', 'flat'):
        torch = torch_setup()
    baseline = e.peak_rss()
    if dev:
        out = {}
        for width, lr, steps in ((32, .003, 2), (32, .003, 8), (64, .005, 8)):
            cfg = dict(CONFIG, width=width, lr=lr, steps=steps)
            rows = [trajectory(name, e, torch, s, cfg, 'equal_update') for s in DEV]
            out[f'{width}:{lr}:{steps}'] = statistics.mean(r['snapshots']['256']['scores']['held']['loss_bits'] for r in rows)
        return {'dev': out, 'runtime_baseline_rss': baseline, 'peak_rss': e.peak_rss()}
    config = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))[name]
    results = []
    for seed in SEEDS:
        if time.process_time() > 280 or e.peak_rss() > baseline + 1024**3:
            raise RuntimeError('Worker resource cap exceeded')
        modes = {}
        for mode in ('equal_update', 'rehearsal') if name not in ('mixture','flat') else ('native',):
            primary = trajectory(name, e, torch, seed, config, mode)
            cont = trajectory(name, e, torch, seed, config, mode, True)
            # Independent fresh B control uses exactly the B block, with no prior A.
            held, _, _, truth, _, _ = e.world(seed)
            train = [s for s in range(16) if s not in held]
            random.Random(seed + 77).shuffle(train)
            a, b = train[:6], train[6:]
            rng = random.Random(seed + 88)
            seq = [(k, truth[k]) for group in (a,b,a) for _ in range(128)
                   for k in [rng.choice(group) | (rng.randrange(4) << 4)]]
            fresh = Statistical(name, e) if name in ('mixture','flat') else Neural(name, torch, seed, config)
            hist = []
            rr = random.Random(seed + 99)
            for i in range(128, 256, config['batch']):
                batch = seq[i:i+config['batch']]
                fresh.update(batch, mode, hist, rr)
                hist.extend(batch)
            bkeys = [k for k in range(64) if (k & 15) in b]
            modes[mode] = {'primary': primary, 'continual': cont,
                           'fresh_B': score(fresh.predict, bkeys, truth)}
        results.append({'seed': seed, 'modes': modes})
    return {'worlds': results, 'runtime_baseline_rss': baseline, 'peak_rss': e.peak_rss(),
            'process_cpu_seconds': time.process_time()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--worker', choices=METHODS)
    ap.add_argument('--dev', action='store_true')
    ap.add_argument('--run', action='store_true')
    args = ap.parse_args()
    if args.worker:
        print(json.dumps(worker(args.worker, args.dev), allow_nan=False))
        return
    if not (args.dev or args.run):
        ap.error('Choose --dev or --run')
    dest = HERE / ('dev.json' if args.dev else 'results.json')
    if dest.exists():
        raise SystemExit('Refusing to overwrite results')
    if args.run:
        # Require the exact executable and configuration committed before testing.
        manifest = json.loads((HERE / 'prereg.json').read_text(encoding='utf-8'))
        for filename, digest in manifest['sha256'].items():
            if hashlib.sha256((HERE / filename).read_bytes().replace(b'\r\n', b'\n')).hexdigest() != digest:
                raise SystemExit('Preregistration hash mismatch: ' + filename)
            committed = subprocess.check_output(['git','show', manifest['commit'] + ':experiments/DS-BENCH004/' + filename])
            if hashlib.sha256(committed.replace(b'\r\n', b'\n')).hexdigest() != digest:
                raise SystemExit('Executable differs from preregistered Git object')
    start = time.perf_counter()
    out = {'energy': 'NOT_MEASURED', 'methods': {}, 'status': 'RUNNING'}
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    try:
        cpu_used = 0.0
        for name in (('mlp','gru','transformer') if args.dev else METHODS):
            if cpu_used + time.process_time() > 290:
                raise RuntimeError('Total CPU budget nearly exhausted')
            command = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker', name]
            if args.dev:
                command.append('--dev')
            proc = subprocess.run(command, capture_output=True, text=True, env=env,
                                  timeout=max(1, 300-(time.perf_counter()-start)), check=True)
            out['methods'][name] = json.loads(proc.stdout)
            cpu_used += out['methods'][name].get('process_cpu_seconds', 0.0)
            if not args.dev and cpu_used + time.process_time() > 300:
                raise RuntimeError('Total CPU budget exceeded')
        out['worker_cpu_seconds'] = cpu_used
        out['status'] = 'COMPLETE'
    except Exception as exc:
        out['status'] = 'STOPPED'
        out['error'] = str(exc) + (getattr(exc, 'stderr', '') or '')
        raise
    finally:
        out['wall_seconds'] = time.perf_counter()-start
        dest.write_text(json.dumps(out, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(out['status'], out['wall_seconds'])


if __name__ == '__main__':
    main()
