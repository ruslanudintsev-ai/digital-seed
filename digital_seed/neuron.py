"""Single-cell equations and numerical stepping shared by all clients."""
from dataclasses import dataclass
from math import exp, expm1, isfinite, log


@dataclass(frozen=True)
class Spec:
    title: str
    current_unit: str
    dt: float
    params: dict
    ranges: dict


SPECS = {
    "lif": Spec("LIF", "pA", 0.05,
                {"rest": -65., "reset": -65., "threshold": -50., "tau": 20., "R": 100., "refractory": 2.},
                {"rest": (-90, -45), "reset": (-90, -45), "threshold": (-70, -25),
                 "tau": (2, 100), "R": (10, 1000), "refractory": (0.1, 10)}),
    "izh_rs": Spec("Izhikevich · RS", "model units", 0.05,
                   {"a": .02, "b": .2, "c": -65., "d": 8.},
                   {"a": (.005, .2), "b": (.05, .4), "c": (-80, -40), "d": (0, 20)}),
    "izh_ib": Spec("Izhikevich · IB", "model units", 0.05,
                   {"a": .02, "b": .2, "c": -55., "d": 4.},
                   {"a": (.005, .2), "b": (.05, .4), "c": (-80, -40), "d": (0, 20)}),
    "hh": Spec("Hodgkin–Huxley", "µA/cm²", 0.01,
               {"C": 1., "gNa": 120., "gK": 36., "gL": .3, "ENa": 50., "EK": -77., "EL": -54.387},
               {"C": (.3, 3), "gNa": (60, 180), "gK": (15, 60), "gL": (.1, 1),
                "ENa": (30, 70), "EK": (-100, -60), "EL": (-70, -40)})
}
RESEARCH_MAX_DT = {"lif": .1, "izh_rs": .2, "izh_ib": .2, "hh": .02}
DRIVE_LIMITS = {"lif": 2000., "izh_rs": 40., "izh_ib": 40., "hh": 50.}


def validate(kind, params):
    spec = SPECS[kind]
    if set(params) != set(spec.params):
        raise ValueError("Unexpected parameters")
    for k, v in params.items():
        lo, hi = spec.ranges[k]
        if type(v) not in (int, float) or not isfinite(v) or not lo <= v <= hi:
            raise ValueError(f"{k}: permitted range {lo} … {hi}")
    if kind == "lif" and max(params["rest"], params["reset"]) >= params["threshold"]:
        raise ValueError("LIF rest/reset must be below threshold")
    return dict(params)


def hh_rates(v):
    def ratio(x, scale):
        return scale if abs(x) < 1e-7 else x / -expm1(-x / scale)
    return ((0.1 * ratio(v + 40., 10.), 4. * exp(-(v + 65.) / 18.)),
            (0.07 * exp(-(v + 65.) / 20.), 1. / (1. + exp(-(v + 35.) / 10.))),
            (0.01 * ratio(v + 55., 10.), 0.125 * exp(-(v + 65.) / 80.)))


def hh_currents(y, p):
    v, m, h, n = y
    return (p["gNa"] * m**3 * h * (v - p["ENa"]),
            p["gK"] * n**4 * (v - p["EK"]),
            p["gL"] * (v - p["EL"]))


def hh_rhs(y, current, p):
    v, m, h, n = y
    ina, ik, il = hh_currents(y, p)
    rates = hh_rates(v)
    return ((current - ina - ik - il) / p["C"],
            *(a * (1-x) - b*x for x, (a, b) in zip((m,h,n), rates)))


def izh_rhs(y, current, p):
    v, u = y
    return (.04*v*v + 5*v + 140 - u + current, p["a"]*(p["b"]*v-u))


def rk4(rhs, y, current, p, dt):
    def plus(a, b, h):
        return tuple(x + h*z for x, z in zip(a,b))
    k1 = rhs(y, current, p)
    k2 = rhs(plus(y,k1,dt/2),current,p)
    k3 = rhs(plus(y,k2,dt/2),current,p)
    k4 = rhs(plus(y,k3,dt),current,p)
    return tuple(x + dt*(a+2*b+2*c+d)/6 for x,a,b,c,d in zip(y,k1,k2,k3,k4))


def initial_state(kind, p):
    if kind == "lif":
        return (p["rest"], 0.)
    if kind.startswith("izh"):
        return (-65., p["b"]*-65.)
    v = -65.
    return (v, *(a/(a+b) for a,b in hh_rates(v)))


class Cell:
    """Piecewise-constant input; no learned behavior, no network."""
    def __init__(self, kind, params=None, dt=None):
        self.kind, self.spec = kind, SPECS[kind]
        self.params = validate(kind, self.spec.params if params is None else params)
        self.dt = self.spec.dt if dt is None else float(dt)
        if not isfinite(self.dt) or not .0001 <= self.dt <= RESEARCH_MAX_DT[kind]:
            raise ValueError("Unsupported dt; must be positive and no greater than research maximum step")
        self.y = initial_state(kind, self.params)
        self.time = 0.
        self.spikes = 0

    def set_params(self, params):
        self.params = validate(self.kind, params)

    def _lif(self, current, dt):
        p = self.params
        v, refr = self.y
        time = 0.
        events = []
        while time < dt - 1e-12:
            left = dt-time
            if refr > 0:
                used = min(refr,left)
                refr -= used
                time += used
                v = p["reset"]
                continue
            equilibrium = p["rest"] + .001*p["R"]*current
            crossing = None
            if v >= p["threshold"]:
                crossing = 0.
            elif equilibrium > p["threshold"]:
                crossing = p["tau"]*log((equilibrium-v)/(equilibrium-p["threshold"]))
            if crossing is not None and crossing <= left:
                time += crossing
                events.append(time)
                v, refr = p["reset"], p["refractory"]
            else:
                v = equilibrium + (v-equilibrium)*exp(-left/p["tau"])
                time = dt
        return (v,max(0.,refr)), events

    def _izh(self, current, dt):
        p = self.params
        y = self.y
        # A bracketed native reset event within one step, then integrate remainder.
        if y[0] >= 30:
            raise ArithmeticError("IZH invalid pre-step state; reset event not processed")
        mid = rk4(izh_rhs,y,current,p,dt/2)
        end = rk4(izh_rhs,y,current,p,dt)
        if mid[0] >=30 > end[0]:
            raise ArithmeticError("IZH ambiguous interior crossing; reduce dt")
        if end[0] >= 30:
            lo, hi = 0., dt
            for _ in range(28):
                mid = (lo+hi)/2
                if rk4(izh_rhs,y,current,p,mid)[0] >= 30:
                    hi = mid
                else:
                    lo = mid
            at = rk4(izh_rhs,y,current,p,hi)
            reset = (p["c"], at[1]+p["d"])
            end = rk4(izh_rhs,reset,current,p,max(0.,dt-hi))
            if end[0] >= 30:
                raise ArithmeticError("Multiple reset events in one step; reduce dt")
            return end,[hi]
        return end,[]

    def _hh(self,current,dt):
        p = self.params
        y = self.y
        end = rk4(hh_rhs,y,current,p,dt)
        events = []
        mid = rk4(hh_rhs,y,current,p,dt/2)
        if y[0] < 0 and mid[0] >= 0 > end[0]:
            raise ArithmeticError("HH ambiguous interior crossing; reduce dt")
        if y[0] < 0 <= end[0]:
            lo,hi=0.,dt
            for _ in range(28):
                mid=(lo+hi)/2
                if rk4(hh_rhs,y,current,p,mid)[0] >= 0:
                    hi=mid
                else:
                    lo=mid
            events.append(hi)
        if not all(-1e-8 <= x <= 1+1e-8 for x in end[1:]):
            raise ArithmeticError("HH gating state outside bounds; stop and reduce dt")
        return end,events

    def step(self,current,dt=None):
        current=float(current)
        step=self.dt if dt is None else float(dt)
        if not isfinite(current) or abs(current)>DRIVE_LIMITS[self.kind]:
            raise ValueError("Input outside exploratory safety range")
        if not isfinite(step) or not 0<step<=self.dt:
            raise ValueError("Step outside allowed range")
        fn=self._lif if self.kind=="lif" else self._hh if self.kind=="hh" else self._izh
        out, offsets=fn(current,step)
        if not all(isfinite(x) for x in out) or abs(out[0])>500:
            raise ArithmeticError("Numerical divergence; state not committed")
        self.y=out
        events=[self.time+x for x in offsets]
        self.time+=step
        self.spikes+=len(events)
        return self.sample(current,events)

    def sample(self,current=0.,events=()):
        result={"t_ms":self.time,"input":current,"voltage_mv":self.y[0],
                "spikes_ms":list(events),"spike_count":self.spikes}
        if self.kind=="lif":
            result["refractory_ms"]=self.y[1]
        elif self.kind.startswith("izh"):
            result["u"]=self.y[1]
        else:
            result.update(dict(zip(("m","h","n"),self.y[1:])))
            result.update(dict(zip(("I_Na","I_K","I_L"),hh_currents(self.y,self.params))))
        return result
