"""Case study A: EHR access with break-glass (HIPAA, 42 CFR Part 2, XACML).

One event stream per clinical workstation session where a tick is one minute.
The enforcer forwards a session prefix to the record store and the disclosure
interface only when it complies, so a disclosure waits for patient consent,
and a session that violates a safeguard is withheld from then on.
"""

import random

from recirc.common import Word
from recirc.analysis import quotient_dfa
from recirc.case.dsl import DEAD, CaseStudy, Policy, Requirement, derive, window


def alphabet(patients: int) -> tuple[str, ...]:
    per = ("assign", "read", "write", "export", "consent", "revoke")
    return ("login", "fail", "mfa", "logout", "emerg", "justify", "review", "stepup", "debug", "tick") + tuple(f"{e}{i}" for i in range(patients) for e in per)


def _kind(symbol: str) -> tuple[str, int | None]:
    base = symbol.rstrip("0123456789")
    return base, int(symbol[len(base):]) if base != symbol else None


def _is_access(symbol: str) -> bool:
    return _kind(symbol)[0] in ("read", "write", "export")


def _min(dfa):
    return quotient_dfa(dfa, dfa.name)


def pwd(sigma):
    # AAL1: every access happens inside a password session.
    def step(s, a):
        if a == "login":
            return "in"
        if a == "logout":
            return "out"
        return DEAD if s == "out" and _is_access(a) else s
    return derive("Pwd", sigma, "out", step, lambda s: True)


def mfa(sigma, window_min: int):
    # AAL2: a password login is completed by a second factor within
    # window_min minutes, before any other action else lapse.
    def step(s, a):
        if s == "out":
            if a == "login":
                return ("pw", 0)
            return DEAD if _is_access(a) else s
        if s == "in":
            return "out" if a == "logout" else s
        c = s[1]
        if a == "mfa":
            return "in"
        if a == "tick":
            return ("pw", c + 1) if c < window_min else "out"
        if a in ("logout", "fail"):
            return "out"
        return DEAD
    return derive("Mfa", sigma, "out", step, lambda s: s in ("out", "in"))


def lockout(sigma, failures: int, minutes: int):
    # Throttling: after `failures` consecutive failed attempts the account is
    # locked for `minutes` minutes. Logging in while locked is a violation.
    def step(s, a):
        kind, v = s
        if kind == "f":
            if a == "fail":
                return ("f", v + 1) if v + 1 < failures else ("l", 0)
            return ("f", 0) if a == "login" else s
        if a == "tick":
            return ("l", v + 1) if v + 1 < minutes else ("f", 0)
        return DEAD if a == "login" else s
    return derive("Lockout", sigma, ("f", 0), step, lambda s: True)


def inactivity(name, sigma, minutes: int):
    # Session termination after `minutes` idle minutes: any access after the
    # timeout and before the next login is a violation.
    def step(s, a):
        if a == "login":
            return 0
        if a == "logout":
            return "none"
        if s == "none":
            return s
        if s == "expired":
            return DEAD if _is_access(a) else s
        if a == "tick":
            return s + 1 if s + 1 < minutes else "expired"
        return 0
    return derive(name, sigma, "none", step, lambda s: True)


def treat(sigma, patients: int):
    # Care-team relationship: reading or writing a patient's record requires
    # an assignment to that patient in the current session.
    def step(s, a):
        if a == "logout":
            return frozenset()
        kind, i = _kind(a)
        if kind == "assign":
            return s | {i}
        if kind in ("read", "write") and i not in s:
            return DEAD
        return s
    return derive("Treat", sigma, frozenset(), step, lambda s: True)


def consent(sigma, patients: int):
    # 42 CFR Part 2: a disclosure is held until the patient's consent is on
    # file, and revocation withdraws it.
    def step(s, a):
        kind, i = _kind(a)
        if i is None:
            return s
        v = list(s)
        if kind == "consent":
            v[i] = "c"
        elif kind == "revoke" and v[i] == "c":
            v[i] = "n"
        elif kind == "export" and v[i] == "n":
            v[i] = "p"
        return tuple(v)
    return derive("Consent", sigma, ("n",) * patients, step,
                  lambda s: "p" not in s)


def minnec(sigma, limit: int):
    # Minimum necessary: at most `limit` disclosures per session.
    def step(s, a):
        if a == "logout":
            return 0
        if _kind(a)[0] == "export":
            return s + 1 if s < limit else DEAD
        return s
    return derive("MinNec", sigma, 0, step, lambda s: True)


def glass(sigma, reason_min: int, accesses: int):
    # Break-glass: an emergency must be justified within reason_min minutes
    # before any access. It is then scoped to the first patient accessed,
    # allows at most `accesses` accesses, and ends at logout.
    def step(s, a):
        if a == "logout":
            return "o"
        if s == "o":
            if a == "emerg":
                return ("w", 0)
            return DEAD if _is_access(a) else s
        if s[0] == "w":
            if a == "justify":
                return ("g", None, 0)
            if a == "tick":
                return ("w", s[1] + 1) if s[1] < reason_min else "o"
            return DEAD
        _, scope, used = s
        if _is_access(a):
            i = _kind(a)[1]
            if (scope is not None and i != scope) or used == accesses:
                return DEAD
            return ("g", i, used + 1)
        return s
    return derive("Glass", sigma, "o", step,
                  lambda s: s == "o" or s[0] == "g")


def review(sigma):
    # Post-hoc review: a new emergency may not be declared while the previous
    # one awaits review by the privacy officer.
    def step(s, a):
        if a == "emerg":
            return DEAD if s == "u" else "u"
        return "r" if a == "review" else s
    return derive("Review", sigma, "r", step, lambda s: True)


def stepup(sigma, minutes: int):
    # Step-up authentication: a disclosure needs a fresh second factor from
    # the last `minutes` minutes.
    def step(s, a):
        if a == "stepup":
            return 0
        if a == "logout":
            return "stale"
        if a == "tick":
            return s + 1 if s != "stale" and s + 1 < minutes else "stale"
        if _kind(a)[0] == "export" and s == "stale":
            return DEAD
        return s
    return derive("StepUp", sigma, "stale", step, lambda s: True)


def debug(sigma):
    # Debug or diagnostic mode was enabled on the production system.
    return derive("Debug", sigma, 0, lambda s, a: 1 if a == "debug" else s,
                  lambda s: s == 1)


def build(patients: int = 3, scale: int = 1) -> CaseStudy:
    """`scale` multiplies every timer and counter. Scale 1 is the default."""
    sigma = alphabet(patients)
    accesses = {a for a in sigma if _is_access(a)}
    requirements = (
        Requirement("Pwd", pwd(sigma), "safety",
                    "45 CFR 164.312(d), NIST SP 800-63B AAL1",
                    "access only in a password session"),
        Requirement("Mfa", mfa(sigma, 5 * scale), "protocol+timer",
                    "45 CFR 164.312(d), NIST SP 800-63B AAL2, HHS NPRM 2025",
                    f"second factor within {5 * scale} min of login, nothing in between"),
        Requirement("Lockout", lockout(sigma, 5, 15 * scale), "safety+timer",
                    "NIST SP 800-63B throttling, NIST SP 800-53 AC-7",
                    f"5 failures lock the account for {15 * scale} min"),
        Requirement("Idle", inactivity("Idle", sigma, 15 * scale), "safety+timer",
                    "45 CFR 164.312(a)(2)(iii) automatic logoff",
                    f"no access after {15 * scale} idle min until the next login"),
        Requirement("Reauth", inactivity("Reauth", sigma, 60 * scale), "safety+timer",
                    "NIST SP 800-63B-4 AAL2 reauthentication (1 h inactivity)",
                    f"no access after {60 * scale} idle min until the next login"),
        Requirement("Treat", treat(sigma, patients), "safety",
                    "45 CFR 164.506(c), RBAC care team",
                    "clinical access only to assigned patients"),
        Requirement("Consent", consent(sigma, patients), "authorization-wait",
                    "42 CFR 2.31 consent for disclosure",
                    "each disclosure held until that patient's consent"),
        Requirement("MinNec", minnec(sigma, 4 * scale), "safety+counter",
                    "45 CFR 164.502(b), 164.514(d) minimum necessary",
                    f"at most {4 * scale} disclosures per session"),
        Requirement("Glass", glass(sigma, 3 * scale, 8 * scale), "protocol+timer",
                    "45 CFR 164.312(a)(2)(ii), break-glass (Ferreira 2006, Brucker 2009)",
                    f"justified within {3 * scale} min, one patient, {8 * scale} accesses"),
        Requirement("Review", review(sigma), "safety",
                    "45 CFR 164.308(a)(1)(ii)(D) activity review",
                    "no new emergency before the last one is reviewed"),
        Requirement("Snoop", window("Snoop", sigma, accesses, 4, 5,
                                    reset={"logout"}),
                    "safety+window",
                    "45 CFR 164.308(a)(1)(ii)(D), access-pattern monitoring",
                    "at most 5 accesses in any 4 consecutive min"),
        Requirement("StepUp", stepup(sigma, 5 * scale), "safety+timer",
                    "NIST SP 800-63B reauthentication for sensitive operations",
                    f"disclosure within {5 * scale} min of a step-up factor"),
        Requirement("Debug", debug(sigma), "co-safety",
                    "NIST SP 800-53 CM-7 least functionality",
                    "debug mode was enabled on the production system"),
    )
    requirements = tuple(
        Requirement(r.name, _min(r.dfa), r.kind, r.source, r.summary)
        for r in requirements
    )
    normal = "(Mfa & Lockout & Idle & Treat)"
    emergency = "(Glass & Review)"
    deny = "Consent & MinNec & Snoop & ~Debug"
    policies = (
        Policy("conj",
               "Pwd & Mfa & Lockout & Idle & Reauth & Treat & Consent & MinNec"
               " & Snoop & StepUp & ~Debug",
               "all safeguards as one conjunction", "parallel composition"),
        Policy("intro", "(Mfa | Glass) & ~Debug",
               "Section 1 example", "authenticated or emergency, never debug"),
        Policy("deny-ovr", f"({normal} | {emergency}) & {deny}",
               "XACML 3.0 deny-overrides", "any deny rule wins"),
        Policy("permit-ovr", f"{normal} | {emergency}",
               "XACML 3.0 permit-overrides", "any permit rule wins"),
        Policy("permit-unl-deny", deny,
               "XACML 3.0 permit-unless-deny", "permit when no deny rule applies"),
        Policy("first-app", f"~Debug & ({emergency} | (Consent & MinNec & Snoop & {normal}))",
               "XACML 3.0 first-applicable", "debug, glass, deny rules, normal in order"),
        Policy("only-one", f"(({normal} & ~{emergency}) | ({emergency} & ~{normal})) & {deny}",
               "XACML 3.0 only-one-applicable", "break-glass only when normal fails"),
        Policy("legacy",
               "(Pwd | Mfa) & Idle & Reauth & Treat & Consent & MinNec & ~Debug",
               "HIPAA 2013 text plus NIST reauthentication", "any factor accepted"),
        Policy("nprm",
               "Pwd & Mfa & Idle & Reauth & Treat & Consent & MinNec & ~Debug",
               "HHS NPRM 2025 adds MFA to the legacy rule", "both factor rules kept"),
        Policy("full",
               "((Mfa & Lockout & Idle & Reauth & Treat & StepUp) | Glass & Review)"
               " & Consent & MinNec & Snoop & ~Debug",
               "all requirements, emergency alternative", "12 observed components"),
    )
    return CaseStudy(
        key="ehr",
        title="EHR access with break-glass",
        sigma=sigma,
        requirements=requirements,
        policies=policies,
        workload=lambda seed, count: workload(seed, count, patients),
        sweep=lambda s: build(patients=s, scale=scale),
        sweep_label="patients",
        sweep_values=(1, 2, 3, 4, 5),
        sweep_policy="legacy",
        growth=(
            ("Mfa", "Mfa"),
            ("+Idle", "Mfa & Idle"),
            ("|Glass", "(Mfa & Idle) | Glass"),
            ("+Treat", "(Mfa & Idle & Treat) | Glass"),
            ("+Lockout", "(Mfa & Lockout & Idle & Treat) | Glass"),
            ("+Reauth", "(Mfa & Lockout & Idle & Reauth & Treat) | Glass"),
            ("+StepUp", "(Mfa & Lockout & Idle & Reauth & Treat & StepUp) | Glass"),
            ("+Review", "(Mfa & Lockout & Idle & Reauth & Treat & StepUp) | Glass & Review"),
            ("+Consent", "((Mfa & Lockout & Idle & Reauth & Treat & StepUp) | Glass & Review)"
                         " & Consent"),
            ("+MinNec", "((Mfa & Lockout & Idle & Reauth & Treat & StepUp) | Glass & Review)"
                        " & Consent & MinNec"),
            ("+Snoop", "((Mfa & Lockout & Idle & Reauth & Treat & StepUp) | Glass & Review)"
                       " & Consent & MinNec & Snoop"),
            ("-Debug", "((Mfa & Lockout & Idle & Reauth & Treat & StepUp) | Glass & Review)"
                       " & Consent & MinNec & Snoop & ~Debug"),
        ),
    )


ANOMALIES = (
    "unassigned", "idle", "debug", "locked", "snoop", "no-stepup",
    "unjustified", "scope", "unreviewed", "interrupted", "bulk",
)


class _Session:
    """Generate a session that complies with its kind's workflow."""

    def __init__(self, rng: random.Random, kind: str, anomaly: str | None,
                 patients: int) -> None:
        self.rng, self.kind, self.anomaly = rng, kind, anomaly
        self.patients = patients
        self.patient = rng.randrange(patients)
        self.events: list[str] = []
        self.clock = 0
        self.recent: list[int] = []

    def tick(self, n: int = 1) -> None:
        self.events.extend(["tick"] * n)
        self.clock += n

    def once(self, name: str) -> bool:
        if self.anomaly == name:
            self.anomaly = None
            return True
        return False

    def access(self, action: str, who: int) -> None:
        self.recent = [t for t in self.recent if t > self.clock - 4]
        if len(self.recent) >= 4:
            self.tick(4)
            self.recent = []
        self.events.append(f"{action}{who}")
        self.recent.append(self.clock)
        self.tick(self.rng.choice([0, 1, 1, 2, 3]))

    def work(self, n: int, who: int) -> None:
        for _ in range(n):
            self.access(self.rng.choice(["read", "read", "write"]), who)
            if self.rng.random() < 0.15:
                self.tick(self.rng.randint(4, 9))

    def disclose(self, wait: bool) -> None:
        r, who = self.rng, self.patient
        if not wait:
            self.events.append(f"consent{who}")
        if self.recent:
            self.tick(max(0, 4 - (self.clock - max(self.recent))))
        self.recent = []
        if not self.once("no-stepup"):
            self.events.append("stepup")
        self.tick(r.randint(0, 1))
        count = 6 if self.once("bulk") else r.randint(1, 3)
        for _ in range(count):
            self.events.append(f"export{who}")
            self.recent.append(self.clock)
            self.tick(1)
        if wait:
            self.tick(r.randint(1, 3))
            self.events.append(f"consent{who}")

    def emergency(self) -> None:
        r = self.rng
        self.events.append("emerg")
        self.tick(r.randint(0, 2))
        if not self.once("unjustified"):
            self.events.append("justify")
        self.work(r.randint(1, 7), self.patient)
        if self.once("scope"):
            self.access("read", (self.patient + 1) % self.patients)
        self.events.append("logout")
        if self.once("unreviewed"):
            self.events.append("emerg")
            self.tick(1)
            self.events.append("justify")
            self.access("read", self.patient)
            self.events.append("logout")
        self.events.append("review")

    def run(self) -> list[str]:
        r = self.rng
        if self.kind == "emergency":
            self.emergency()
            return self.events
        if self.once("locked"):
            self.events.extend(["fail"] * 5)
            self.tick(r.randint(1, 10))
        self.events.append("login")
        if self.kind != "legacy":
            self.tick(r.randint(0, 3))
            if self.once("interrupted"):
                self.events.append(f"assign{self.patient}")
            self.events.append("mfa")
        self.events.append(f"assign{self.patient}")
        if self.once("unassigned"):
            self.access("read", (self.patient + 1) % self.patients)
        self.work(r.randint(2, 8), self.patient)
        if self.kind in ("disclose", "disclose-wait"):
            self.disclose(self.kind == "disclose-wait")
            self.work(r.randint(0, 2), self.patient)
        if self.once("idle"):
            self.tick(r.randint(16, 29))
            self.access("read", self.patient)
        if self.once("snoop"):
            for i in range(6):
                self.events.append(f"read{self.patient}")
        if self.once("debug"):
            self.events.append("debug")
            self.access("read", self.patient)
        if self.anomaly is not None and self.kind != "emergency":
            self.anomaly = None
        self.events.append("logout")
        return self.events


def _session(rng: random.Random, patients: int) -> tuple[str, list[str]]:
    kind = rng.choices(
        ["normal", "legacy", "emergency", "disclose", "disclose-wait"],
        weights=[45, 12, 13, 20, 10],
    )[0]
    anomaly = rng.choice(ANOMALIES) if rng.random() < 0.15 else None
    return kind, _Session(rng, kind, anomaly, patients).run()


def workload(seed: int, count: int, patients: int = 3) -> list[tuple[str, Word]]:
    """Independent workstation sessions, each enforced from a fresh state."""
    rng = random.Random(seed)
    sessions = [_session(rng, patients) for _ in range(count)]
    return [(kind, tuple(events)) for kind, events in sessions]
