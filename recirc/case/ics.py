"""Case study B: a substation control gateway (DNP3 / IEC 61850 / IEC 62443).

One event stream per master--outstation association. A tick is one second.
The outstation controls four switching devices in two bays: breaker CB0 and
disconnector DS1 feed bay 0, breaker CB2 and disconnector DS3 feed bay 1.
The gateway forwards a prefix of the association only when it complies, so a
SELECT is held until its OPERATE, and an OPERATE is held until its
authentication and second-operator approval complete.
"""

import random

from recirc.common import Word
from recirc.analysis import quotient_dfa
from recirc.case.dsl import DEAD, CaseStudy, Policy, Requirement, derive, window

DEVICES = 4
BAY = (0, 0, 1, 1)
BREAKER = (True, False, True, False)


def alphabet() -> tuple[str, ...]:
    return (
        tuple(f"{c}{k}" for c in ("sel", "op", "dop") for k in range(DEVICES))
        + ("chal", "rep", "agg", "appr", "ovr", "test0", "test1", "live0",
           "live1", "loc", "rem", "estop", "reset", "tls", "read", "tick")
    )


def _kind(symbol: str) -> tuple[str, int | None]:
    base = symbol.rstrip("0123456789")
    return base, int(symbol[len(base):]) if base != symbol else None


def _control(a: str) -> bool:
    return _kind(a)[0] in ("sel", "op", "dop")


def _actuate(a: str) -> bool:
    return _kind(a)[0] in ("op", "dop")


def sbo(sigma, slots: int):
    # Select-before-operate: an OPERATE must name the selected device and
    # arrive within `slots` messages or ticks of its SELECT.
    def step(s, a):
        kind, k = _kind(a)
        if kind == "dop":
            return DEAD
        if kind == "sel":
            return (k, 0)
        if kind == "op":
            return "idle" if s != "idle" and s[0] == k else DEAD
        if s == "idle":
            return s
        return (s[0], s[1] + 1) if s[1] < slots else "idle"
    return derive("Sbo", sigma, "idle", step, lambda s: s == "idle")


def direct(sigma):
    # Direct-operate control model: no SELECT/OPERATE pairs.
    return derive("Direct", sigma, 0,
                  lambda s, a: DEAD if _kind(a)[0] in ("sel", "op") else s,
                  lambda s: True)


def sa(sigma, reply: int):
    # DNP3 SAv5: each critical request is challenged and answered, with
    # `reply` seconds allowed per message. Aggressive mode may be used once a
    # challenge--reply has established the session key.
    def step(s, a):
        if s in ("n", "k"):
            if _control(a):
                return ("w1", s == "k", 0)
            if a == "agg" and s == "k":
                return "g"
            return DEAD if a in ("agg", "chal", "rep") else s
        if s == "g":
            return "k" if _control(a) else DEAD
        phase, keyed, c = s
        if a == "tick":
            return (phase, keyed, c + 1) if c < reply else DEAD
        if phase == "w1" and a == "chal":
            return ("w2", keyed, 0)
        if phase == "w2" and a == "rep":
            return "k"
        return DEAD
    return derive("Sa", sigma, "n", step, lambda s: s in ("n", "k"))


def tls(sigma):
    # IEC 62351-3: the association runs inside TLS from its first message.
    return derive("Tls", sigma, "i",
                  lambda s, a: s if s == "t" else ("t" if a == "tls" else DEAD),
                  lambda s: s == "t")


def dual(sigma, seconds: int):
    # Dual approval: an actuation is held until a second operator approves
    # within `seconds`. Only time, authentication, and polling interleave.
    def step(s, a):
        if s == "a":
            return 0 if _actuate(a) else s
        if a == "appr":
            return "a"
        if a == "tick":
            return s + 1 if s < seconds else DEAD
        return s if a in ("chal", "rep", "read") else DEAD
    return derive("Dual", sigma, "a", step, lambda s: s == "a")


def override(sigma, seconds: int):
    # Supervisor override: controls only within `seconds` of an override.
    def step(s, a):
        if a == "ovr":
            return 0
        if a == "tick" and s != "c":
            return s + 1 if s < seconds else "c"
        return DEAD if s == "c" and _control(a) else s
    return derive("Ovr", sigma, "c", step, lambda s: True)


def test_mode(sigma):
    # IEC 61850-7-4 Beh = test: no remote control of a bay under test.
    def step(s, a):
        kind, k = _kind(a)
        if kind == "test":
            return s | {k}
        if kind == "live":
            return s - {k}
        if _control(a) and BAY[k] in s:
            return DEAD
        return s
    return derive("Test", sigma, frozenset(), step, lambda s: True)


def locrem(sigma):
    # IEC 61850 switching authority: remote control only in remote mode.
    def step(s, a):
        if a in ("loc", "rem"):
            return a
        return DEAD if s == "loc" and _control(a) else s
    return derive("LocRem", sigma, "rem", step, lambda s: True)


def estop(sigma):
    # ISO 13850: no control between an emergency stop and its reset.
    def step(s, a):
        if a == "estop":
            return "e"
        if a == "reset":
            return "n"
        return DEAD if s == "e" and _control(a) else s
    return derive("Estop", sigma, "n", step, lambda s: True)


def interlock(sigma):
    # IEC 61850 CILO bay interlocking: a disconnector is operated only with
    # its breaker open, and at least one bay remains fully closed.
    def step(s, a):
        kind, k = _kind(a)
        if kind not in ("op", "dop"):
            return s
        if not BREAKER[k] and s[k - 1]:
            return DEAD
        v = list(s)
        v[k] = not v[k]
        if not ((v[0] and v[1]) or (v[2] and v[3])):
            return DEAD
        return tuple(v)
    return derive("Interlock", sigma, (True,) * DEVICES, step, lambda s: True)


def poll(sigma, seconds: int):
    # Link supervision: an integrity poll at least every `seconds` seconds.
    def step(s, a):
        if a == "read":
            return 0
        if a == "tick":
            return s + 1 if s < seconds else DEAD
        return s
    return derive("Poll", sigma, 0, step, lambda s: True)


def build(scale: int = 1) -> CaseStudy:
    sigma = alphabet()
    controls = {a for a in sigma if _control(a)}
    requirements = (
        Requirement("Sbo", sbo(sigma, 10 * scale), "protocol+timer",
                    "IEEE 1815 (DNP3) select-before-operate",
                    f"matching OPERATE within {10 * scale} slots of SELECT"),
        Requirement("Direct", direct(sigma), "safety",
                    "IEEE 1815 (DNP3) direct operate",
                    "controls use DIRECT OPERATE only"),
        Requirement("Sa", sa(sigma, 4 * scale), "protocol+timer",
                    "IEEE 1815-2012 clause 7, IEC 62351-5 (SAv5)",
                    f"challenge and reply, {4 * scale} s each, aggressive after key"),
        Requirement("Tls", tls(sigma), "protocol",
                    "IEC 62351-3 TLS profile",
                    "the association starts with a TLS handshake"),
        Requirement("Dual", dual(sigma, 10 * scale), "authorization-wait",
                    "IEC 62443-3-3 SR 2.1 RE 4 dual approval",
                    f"actuation held until approval within {10 * scale} s"),
        Requirement("Ovr", override(sigma, 15 * scale), "safety+timer",
                    "IEC 62443-3-3 SR 2.1 RE 3 supervisor override",
                    f"controls within {15 * scale} s of an override"),
        Requirement("Test", test_mode(sigma), "safety",
                    "IEC 61850-7-4 Mod/Beh test mode",
                    "no remote control of a bay under test"),
        Requirement("LocRem", locrem(sigma), "safety",
                    "IEC 61850-7-4 switching authority (Loc)",
                    "remote control only in remote mode"),
        Requirement("Estop", estop(sigma), "safety",
                    "ISO 13850 emergency stop",
                    "no control between e-stop and reset"),
        Requirement("Interlock", interlock(sigma), "safety",
                    "IEC 61850-7-4 CILO interlocking",
                    "disconnector only with breaker open, at least one bay closed"),
        Requirement("Rate", window("Rate", sigma, controls, 6, 3),
                    "safety+window",
                    "IEC 62443-3-3 SR 7.1 denial-of-service protection",
                    "at most 3 control requests in 6 s"),
        Requirement("Poll", poll(sigma, 20 * scale), "safety+timer",
                    "IEEE 1815 link supervision / integrity poll",
                    f"an integrity poll every {20 * scale} s"),
    )
    requirements = tuple(
        Requirement(r.name, quotient_dfa(r.dfa, r.name), r.kind, r.source, r.summary)
        for r in requirements
    )
    guard = "Estop & Test & LocRem & Interlock"
    policies = (
        Policy("sbo-sa", f"Sbo & Sa & Rate & {guard}",
               "DNP3 SBO with SAv5", "conjunction baseline"),
        Policy("sec-either", f"Sbo & (Sa | Tls) & {guard}",
               "IEC 62351-5 or IEC 62351-3", "secure authentication or TLS"),
        Policy("ctl-either", f"(Sbo | Direct) & Sa & {guard}",
               "outstation control model", "SBO or direct operate, authenticated"),
        Policy("sl4", f"Sbo & Sa & Dual & Rate & {guard}",
               "IEC 62443-3-3 SL 4", "adds dual approval"),
        Policy("override", f"((Sbo & Sa & Dual) | Ovr) & {guard}",
               "IEC 62443-3-3 SR 2.1 RE 3/RE 4", "dual approval or supervisor override"),
        Policy("override-auth", f"((Sbo & Dual) | Ovr) & (Sa | Tls) & Rate & {guard}",
               "override replaces approval, not authentication", "two alternatives"),
        Policy("legacy", "(Sbo | Direct) & Estop & Interlock",
               "unauthenticated DNP3", "either control model, safety only"),
        Policy("any-sec",
               f"(Sbo | Direct) & (Sa | Tls) & (Dual | Ovr) & Rate & Poll & {guard}",
               "most permissive secured profile", "three independent alternatives"),
    )
    return CaseStudy(
        key="ics",
        title="Substation control gateway",
        sigma=sigma,
        requirements=requirements,
        policies=policies,
        workload=workload,
        sweep=lambda s: build(scale=s),
        sweep_label="timer scale",
        sweep_values=(1, 2, 3, 4),
        sweep_policy="sec-either",
        growth=(
            ("Sbo", "Sbo"),
            ("|Direct", "Sbo | Direct"),
            ("+Sa", "(Sbo | Direct) & Sa"),
            ("|Tls", "(Sbo | Direct) & (Sa | Tls)"),
            ("+Dual", "(Sbo | Direct) & (Sa | Tls) & Dual"),
            ("|Ovr", "(Sbo | Direct) & (Sa | Tls) & (Dual | Ovr)"),
            ("+Estop", "(Sbo | Direct) & (Sa | Tls) & (Dual | Ovr) & Estop"),
            ("+Test", "(Sbo | Direct) & (Sa | Tls) & (Dual | Ovr) & Estop & Test"),
            ("+LocRem", "(Sbo | Direct) & (Sa | Tls) & (Dual | Ovr) & Estop & Test & LocRem"),
            ("+Interlock", "(Sbo | Direct) & (Sa | Tls) & (Dual | Ovr) & Estop & Test"
                           " & LocRem & Interlock"),
            ("+Rate", "(Sbo | Direct) & (Sa | Tls) & (Dual | Ovr) & Estop & Test & LocRem"
                      " & Interlock & Rate"),
            ("+Poll", "(Sbo | Direct) & (Sa | Tls) & (Dual | Ovr) & Estop & Test & LocRem"
                      " & Interlock & Rate & Poll"),
        ),
    )


class _Plant:
    def __init__(self) -> None:
        self.closed = [True] * DEVICES

    def safe_moves(self) -> list[int]:
        moves = []
        for k in range(DEVICES):
            if not BREAKER[k] and self.closed[k - 1]:
                continue
            v = list(self.closed)
            v[k] = not v[k]
            if (v[0] and v[1]) or (v[2] and v[3]):
                moves.append(k)
        return moves


KINDS = {
    # kind: (security, control model, authorization), weight
    "sa-sbo-dual": (("sa", "sbo", "dual"), 30),
    "tls-sbo-dual": (("tls", "sbo", "dual"), 15),
    "sa-direct-dual": (("sa", "direct", "dual"), 12),
    "sa-sbo-ovr": (("sa", "sbo", "ovr"), 10),
    "tls-direct-ovr": (("tls", "direct", "ovr"), 8),
    "plain-sbo": (("none", "sbo", "none"), 13),
    "plain-direct": (("none", "direct", "none"), 12),
}
ANOMALIES = (
    "wrong-point", "select-timeout", "no-reply", "late-approval", "burst",
    "poll-gap", "interlock", "test-control", "local-control", "estop-control",
)


class _Association:
    """Generate an association that complies with its kind's procedures."""

    def __init__(self, rng: random.Random, kind: str, anomaly: str | None) -> None:
        self.rng, self.anomaly = rng, anomaly
        self.security, self.model, self.auth = KINDS[kind][0]
        self.events: list[str] = ["tls"] if self.security == "tls" else []
        self.plant = _Plant()
        self.keyed = False
        self.clock = 0
        self.last_poll = 0
        self.requests: list[int] = []
        self.busy = False

    def once(self, name: str) -> bool:
        if self.anomaly == name:
            self.anomaly = None
            return True
        return False

    def tick(self, n: int = 1) -> None:
        for _ in range(n):
            if (self.clock - self.last_poll >= 15 and self.anomaly != "poll-gap"
                    and not self.busy):
                self.events.append("read")
                self.last_poll = self.clock
            self.events.append("tick")
            self.clock += 1

    def request(self, name: str) -> None:
        self.requests.append(self.clock)
        if self.security != "sa":
            self.events.append(name)
            return
        if self.keyed and self.rng.random() < 0.4:
            self.events.extend(["agg", name])
            return
        self.events.append(name)
        self.tick(self.rng.randint(0, 1))
        self.events.append("chal")
        self.tick(6 if self.once("no-reply") else self.rng.randint(0, 1))
        self.events.append("rep")
        self.keyed = True

    def control(self) -> None:
        r = self.rng
        moves = self.plant.safe_moves()
        unsafe = [k for k in range(DEVICES) if k not in moves]
        k = r.choice(unsafe) if unsafe and self.once("interlock") else r.choice(moves)
        need = 2 if self.model == "sbo" else 1
        self.requests = [t for t in self.requests if t > self.clock - 6]
        if len(self.requests) + need > 3:
            self.tick(6)
            self.requests = []
        if self.clock - self.last_poll >= 8:
            self.events.append("read")
            self.last_poll = self.clock
        self.busy = True
        if self.model == "sbo":
            self.request(f"sel{k}")
            self.tick(12 if self.once("select-timeout") else r.randint(0, 2))
            self.request(f"op{(k + 1) % DEVICES}" if self.once("wrong-point") else f"op{k}")
        else:
            self.request(f"dop{k}")
        self.plant.closed[k] = not self.plant.closed[k]
        if self.auth == "dual":
            self.tick(12 if self.once("late-approval") else r.randint(0, 4))
            self.events.append("appr")
        self.busy = False

    def episode(self, start: str, stop: str) -> None:
        self.events.append(start)
        self.tick(self.rng.randint(1, 4))
        name = {"test0": "test-control", "loc": "local-control", "estop": "estop-control"}[start]
        if self.once(name):
            bay = 0 if start == "test0" else self.rng.randrange(2)
            self.events.append(f"dop{2 * bay}" if self.model == "direct" else f"sel{2 * bay}")
        self.events.append(stop)

    def run(self) -> list[str]:
        r = self.rng
        for _ in range(r.randint(4, 12)):
            x = r.random()
            if x < 0.3:
                self.events.append("read")
                self.last_poll = self.clock
                self.tick(r.randint(1, 6))
            elif x < 0.8:
                if self.auth == "ovr":
                    self.events.append("ovr")
                    self.tick(r.randint(0, 2))
                self.control()
                self.tick(r.randint(1, 5))
                if self.auth == "ovr":
                    self.tick(15)
            elif x < 0.87:
                self.episode("test0", "live0")
            elif x < 0.93:
                self.episode("loc", "rem")
            else:
                self.episode("estop", "reset")
            if self.once("burst"):
                self.events.extend(["read"] + (["dop1"] if self.model == "direct" else ["sel1"]) * 4)
            if self.anomaly == "poll-gap":
                self.anomaly = None
                self.tick(25)
        return self.events


def _association(rng: random.Random) -> tuple[str, list[str]]:
    kinds = list(KINDS)
    kind = rng.choices(kinds, weights=[KINDS[k][1] for k in kinds])[0]
    anomaly = rng.choice(ANOMALIES) if rng.random() < 0.15 else None
    return kind, _Association(rng, kind, anomaly).run()
def workload(seed: int, count: int) -> list[tuple[str, Word]]:
    """Independent associations, each enforced from a fresh state."""
    rng = random.Random(seed)
    sessions = [_association(rng) for _ in range(count)]
    return [(kind, tuple(events)) for kind, events in sessions]
