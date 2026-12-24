"""Case study C: an OAuth 2.0 API gateway across four security profiles.

One event stream per registered client, as seen by the authorization server
and resource server. A tick is one second of a scaled clock (one minute for
code and token lifetimes, see `build`). The gateway forwards a client's
stream only while it complies, so an authorization flow is released once it
completes, and a client that deviates from its profile is withheld.
"""

import random

from recirc.common import Word
from recirc.analysis import quotient_dfa
from recirc.case.dsl import DEAD, CaseStudy, Policy, Requirement, derive, window

SIGMA = (
    "authz", "authz_s", "par", "code", "token", "implicit", "ropc", "cc",
    "devreq", "poll", "devtok", "refresh", "api", "api_dpop", "api_hi",
    "nonce", "stepup", "revoke", "tick",
)
ISSUE = {"token", "implicit", "ropc", "cc", "devtok", "refresh"}
GRANTS = {"authz", "authz_s", "par", "code", "token", "implicit", "ropc", "cc",
          "devreq", "poll", "devtok"}
CALLS = {"api", "api_dpop", "api_hi"}


def code_flow(code_life: int, login: int):
    # RFC 6749 4.1: authorization request, code within `login` ticks, token
    # request within the code lifetime (single use). Calls need a token, and the
    # client is registered for this grant type only (RFC 7591 grant_types).
    def step(s, a):
        if a in ("authz", "authz_s"):
            return ("a", 0) if s[0] in ("i", "t") else DEAD
        if a == "tick":
            if s[0] in ("a", "c"):
                limit = login if s[0] == "a" else code_life
                return (s[0], s[1] + 1) if s[1] < limit else DEAD
            return s
        if a == "par":
            return s if s[0] in ("i", "t") else DEAD
        if s[0] == "a":
            return ("c", 0) if a == "code" else DEAD
        if s[0] == "c":
            return ("t", 0) if a == "token" else DEAD
        if a in GRANTS:
            return DEAD
        if a in CALLS or a == "refresh":
            return s if s[0] == "t" else DEAD
        if a == "revoke":
            return ("i", 0)
        return s
    return derive("Code", SIGMA, ("i", 0), step, lambda s: s[0] in ("i", "t"))


def single_grant(name: str, grant: str, refresh: bool):
    # RFC 6749 4.2-4.4: the client obtains tokens only by `grant`.
    def step(s, a):
        if a == grant:
            return "t"
        if a in GRANTS:
            return DEAD
        if a in CALLS or (a == "refresh" and s == "t"):
            return s if s == "t" else DEAD
        if a == "refresh":
            return DEAD
        if a == "revoke":
            return "i"
        return s
    if not refresh:
        base = step
        step = lambda s, a: DEAD if a == "refresh" else base(s, a)
    return derive(name, SIGMA, "i", step, lambda s: True)


def device_flow(interval: int, expiry: int):
    # RFC 8628: after a device authorization request the client polls no
    # faster than every `interval` ticks until the device code expires.
    def step(s, a):
        if a == "devreq":
            return ("w", 0, interval) if s[0] in ("i", "t") else DEAD
        if s[0] == "w":
            _, age, since = s
            if a == "tick":
                return ("w", age + 1, min(since + 1, interval)) if age < expiry else "i0"
            if a == "poll":
                return ("w", age, 0) if since >= interval else DEAD
            if a == "devtok":
                return ("t",) if since == 0 else DEAD
            return DEAD
        if a in GRANTS:
            return DEAD
        if a in CALLS or a == "refresh":
            return s if s[0] == "t" else DEAD
        if a == "revoke":
            return ("i",)
        return s
    fixed = lambda s, a: step(("i",) if s == "i0" else s, a)
    return derive("Device", SIGMA, ("i",), fixed,
                  lambda s: s == "i0" or s[0] in ("i", "t"))


def pkce():
    # RFC 7636, RFC 9700 2.1.1: every authorization request carries a code
    # challenge.
    return derive("Pkce", SIGMA, 0, lambda s, a: DEAD if a == "authz" else s,
                  lambda s: True)


def par(uri_life: int):
    # RFC 9126: every authorization request uses a request_uri pushed within
    # the last `uri_life` ticks.
    def step(s, a):
        if a == "par":
            return 0
        if a in ("authz", "authz_s"):
            return "n" if s != "n" else DEAD
        if a == "tick" and s != "n":
            return s + 1 if s < uri_life else "n"
        return s
    return derive("Par", SIGMA, "n", step, lambda s: True)


def lifetime(ticks: int):
    # Short-lived access tokens (RFC 9700 2.2): a call after the token
    # expired and before a new token is issued is a violation.
    def step(s, a):
        if a in ISSUE:
            return 0
        if a == "tick" and s != "exp":
            return s + 1 if s + 1 < ticks else "exp"
        if a in CALLS and s == "exp":
            return DEAD
        return s
    return derive("Lifetime", SIGMA, "exp", step, lambda s: True)


def revocation():
    # RFC 7009: after revocation no call or refresh until a new grant.
    def step(s, a):
        if a == "revoke":
            return "r"
        if a in ISSUE - {"refresh"}:
            return "ok"
        if s == "r" and (a in CALLS or a == "refresh"):
            return DEAD
        return s
    return derive("Revoke", SIGMA, "ok", step, lambda s: True)


def sender():
    # RFC 9449 / RFC 8705, FAPI 2.0: every call is sender-constrained.
    return derive("Sender", SIGMA, 0, lambda s, a: DEAD if a == "api" else s,
                  lambda s: True)


def dpop_nonce(ticks: int):
    # RFC 9449 section 8: a DPoP proof carries a server nonce issued within
    # the last `ticks` ticks.
    def step(s, a):
        if a == "nonce":
            return 0
        if a == "tick" and s != "stale":
            return s + 1 if s + 1 < ticks else "stale"
        if a in ("api_dpop", "api_hi") and s == "stale":
            return DEAD
        return s
    return derive("Nonce", SIGMA, "stale", step, lambda s: True)


def step_up(max_age: int):
    # RFC 9470: a high-value call needs an authentication at most `max_age`
    # ticks old. The call is held until the step-up completes.
    def step(s, a):
        if a == "stepup":
            return ("fresh", 0)
        kind, v = s
        if kind == "fresh":
            if a == "tick":
                return ("fresh", v + 1) if v + 1 < max_age else ("stale", 0)
            return s
        if kind == "stale":
            return ("held", 0) if a == "api_hi" else s
        if a == "tick":
            return ("held", v + 1) if v < max_age else DEAD
        return DEAD
    return derive("StepUp", SIGMA, ("stale", 0), step, lambda s: s[0] != "held")


def used(name: str, symbol: str):
    return derive(name, SIGMA, 0, lambda s, a: 1 if a == symbol else s,
                  lambda s: s == 1)


def build(scale: int = 1) -> CaseStudy:
    requirements = (
        Requirement("Code", code_flow(10 * scale, 5 * scale), "protocol+timer",
                    "RFC 6749 4.1, RFC 7591 grant_types",
                    f"code within {5 * scale}, redeemed within {10 * scale}, single use"),
        Requirement("Implicit", single_grant("Implicit", "implicit", False), "protocol",
                    "RFC 6749 4.2", "tokens only from the implicit grant"),
        Requirement("Ropc", single_grant("Ropc", "ropc", True), "protocol",
                    "RFC 6749 4.3", "tokens only from the password grant"),
        Requirement("Client", single_grant("Client", "cc", False), "protocol",
                    "RFC 6749 4.4", "tokens only from client credentials"),
        Requirement("Device", device_flow(5 * scale, 30 * scale), "protocol+timer",
                    "RFC 8628 device authorization grant",
                    f"poll interval {5 * scale}, code expiry {30 * scale}"),
        Requirement("Pkce", pkce(), "safety",
                    "RFC 7636, RFC 9700 2.1.1", "every request has a code challenge"),
        Requirement("Par", par(6 * scale), "safety+timer",
                    "RFC 9126, FAPI 2.0 5.3.2", f"request_uri pushed within {6 * scale}"),
        Requirement("Lifetime", lifetime(15 * scale), "safety+timer",
                    "RFC 9700 2.2, RFC 6749 1.4", f"calls within {15 * scale} of issuance"),
        Requirement("Revoke", revocation(), "safety",
                    "RFC 7009", "no use of a revoked grant"),
        Requirement("Sender", sender(), "safety",
                    "RFC 9449, RFC 8705, FAPI 2.0 5.3.1", "sender-constrained calls only"),
        Requirement("Nonce", dpop_nonce(5 * scale), "safety+timer",
                    "RFC 9449 section 8", f"DPoP nonce at most {5 * scale} old"),
        Requirement("StepUp", step_up(5 * scale), "authorization-wait",
                    "RFC 9470 step-up authentication",
                    f"high-value call held until authentication {5 * scale} fresh"),
        Requirement("Rate", window("Rate", SIGMA, CALLS, 4, 6,
                                   reset={"revoke"}),
                    "safety+window",
                    "RFC 6585 429, API gateway quota",
                    "at most 6 calls in 4 ticks"),
        Requirement("UsedImplicit", used("UsedImplicit", "implicit"), "co-safety",
                    "RFC 9700 2.1.2", "the implicit grant was used"),
        Requirement("UsedRopc", used("UsedRopc", "ropc"), "co-safety",
                    "RFC 9700 2.4", "the password grant was used"),
    )
    requirements = tuple(
        Requirement(r.name, quotient_dfa(r.dfa, r.name), r.kind, r.source, r.summary)
        for r in requirements
    )
    oauth21 = "((Code & Pkce) | Client | Device)"
    fapi = "(Code & Pkce & Par & Sender & Nonce & StepUp)"
    policies = (
        Policy("rfc6749", "(Code | Implicit | Ropc | Client) & Revoke & Lifetime",
               "RFC 6749 (2012)", "any of the four original grants"),
        Policy("bcp9700",
               f"{oauth21} & ~UsedRopc & ~UsedImplicit & Revoke & Lifetime & Rate",
               "RFC 9700 (2025)", "password grant prohibited, implicit grant discouraged"),
        Policy("oauth21", f"{oauth21} & Revoke & Lifetime & Rate",
               "draft-ietf-oauth-v2-1", "deprecated grants removed"),
        Policy("fapi2", f"{fapi} & Revoke & Lifetime & Rate",
               "FAPI 2.0 Security Profile (2025) plus RFC 9470 step-up",
               "PAR, PKCE, DPoP from FAPI 2.0, step-up added"),
        Policy("bcp-exc",
               "((Code & Pkce) | Client | (Implicit & Sender)) & ~UsedRopc"
               " & Revoke & Lifetime",
               "RFC 9700 2.1.2 exception", "implicit only if sender-constrained"),
        Policy("tenant", f"({fapi} | {oauth21}) & Revoke & Lifetime & Rate",
               "multi-tenant gateway", "FAPI clients or OAuth 2.1 clients"),
        Policy("iot", "Device & Revoke & Lifetime & Rate",
               "RFC 8628 profile", "device clients only"),
        Policy("migrate",
               f"({fapi} | ((Code | Implicit | Ropc | Client) & ~UsedRopc)) & Revoke"
               " & Lifetime",
               "legacy clients during migration", "FAPI or legacy without password"),
    )
    return CaseStudy(
        key="oauth",
        title="OAuth 2.0 API gateway",
        sigma=SIGMA,
        requirements=requirements,
        policies=policies,
        workload=workload,
        sweep=lambda s: build(scale=s),
        sweep_label="timer scale",
        sweep_values=(1, 2, 3, 4),
        sweep_policy="bcp9700",
        growth=(
            ("Code", "Code"),
            ("+Pkce", "Code & Pkce"),
            ("|Client", "(Code & Pkce) | Client"),
            ("|Device", "(Code & Pkce) | Client | Device"),
            ("+Revoke", "((Code & Pkce) | Client | Device) & Revoke"),
            ("+Lifetime", "((Code & Pkce) | Client | Device) & Revoke & Lifetime"),
            ("+Rate", "((Code & Pkce) | Client | Device) & Revoke & Lifetime & Rate"),
            ("|+Par", "((Code & Pkce & Par) | (Code & Pkce) | Client | Device) & Revoke"
                      " & Lifetime & Rate"),
            ("+Sender", "((Code & Pkce & Par & Sender) | (Code & Pkce) | Client | Device)"
                        " & Revoke & Lifetime & Rate"),
            ("+Nonce", "((Code & Pkce & Par & Sender & Nonce) | (Code & Pkce) | Client"
                       " | Device) & Revoke & Lifetime & Rate"),
            ("+StepUp", "((Code & Pkce & Par & Sender & Nonce & StepUp) | (Code & Pkce)"
                        " | Client | Device) & Revoke & Lifetime & Rate"),
        ),
    )


ANOMALIES = (
    "code-reuse", "no-pkce", "slow-redeem", "expired", "burst", "after-revoke",
    "stale-nonce", "no-stepup", "fast-poll",
)


class _Client:
    """Generate a stream that complies with its client type's best practice."""

    def __init__(self, rng: random.Random, kind: str, anomaly: str | None) -> None:
        self.rng, self.kind, self.anomaly = rng, kind, anomaly
        self.events: list[str] = []
        self.age = 0          # ticks since the access token was issued
        self.nonce_age = 99   # ticks since the last DPoP nonce
        self.recent: list[int] = []  # ticks at which recent calls happened
        self.clock = 0

    def tick(self, n: int = 1) -> None:
        for _ in range(n):
            self.events.append("tick")
            self.age += 1
            self.nonce_age += 1
            self.clock += 1

    def once(self, name: str) -> bool:
        if self.anomaly == name:
            self.anomaly = None
            return True
        return False

    def grant(self) -> None:
        r = self.rng
        if self.kind in ("fapi", "web"):
            if self.kind == "fapi":
                self.events.append("par")
                self.tick(r.randint(0, 2))
            self.events.append("authz" if self.once("no-pkce") else "authz_s")
            self.tick(r.randint(1, 4))
            self.events.append("code")
            self.tick(r.randint(12, 14) if self.once("slow-redeem") else r.randint(0, 3))
            self.events.append("token")
            if self.once("code-reuse"):
                self.events.append("token")
        elif self.kind == "tv":
            self.events.append("devreq")
            fast = self.once("fast-poll")
            for i in range(r.randint(1, 4)):
                self.tick(r.randint(1, 3) if fast and i == 1 else r.randint(5, 7))
                self.events.append("poll")
            self.events.append("devtok")
        else:
            self.events.append({"spa": "implicit", "cli": "ropc", "service": "cc"}[self.kind])
        self.age = 0

    def call(self) -> None:
        r = self.rng
        if self.age >= 13:
            self.renew()
        dpop = self.kind == "fapi"
        if dpop and self.nonce_age >= 4 and not self.once("stale-nonce"):
            self.events.append("nonce")
            self.nonce_age = 0
        if dpop and r.random() < 0.2:
            self.events.append("api_hi")
            self.tick(r.randint(0, 2))
            if not self.once("no-stepup"):
                self.events.append("stepup")
        else:
            self.events.append("api_dpop" if dpop else "api")
        self.recent = [t for t in self.recent if t > self.clock - 4] + [self.clock]
        if len(self.recent) >= 5:
            self.tick(4)
        self.tick(r.choice([0, 1, 1, 2]))

    def renew(self) -> None:
        if self.kind in ("fapi", "web", "tv", "cli"):
            self.events.append("refresh")
            self.age = 0
        else:
            self.grant()

    def run(self) -> list[str]:
        r = self.rng
        self.grant()
        for _ in range(r.randint(3, 8)):
            for _ in range(r.randint(1, 5)):
                self.call()
            x = r.random()
            if x < 0.4:
                self.tick(r.randint(3, 10))
            elif x < 0.5:
                self.events.append("revoke")
                if self.once("after-revoke"):
                    self.events.append("api_dpop" if self.kind == "fapi" else "api")
                self.grant()
            if self.once("expired"):
                self.tick(20)
                self.events.append("api_dpop" if self.kind == "fapi" else "api")
            if self.once("burst"):
                self.events.extend(["api_dpop" if self.kind == "fapi" else "api"] * 7)
        return self.events


def _client(rng: random.Random) -> tuple[str, list[str]]:
    kind = rng.choices(
        ["fapi", "web", "spa", "cli", "service", "tv"],
        weights=[25, 25, 10, 10, 15, 15],
    )[0]
    anomaly = rng.choice(ANOMALIES) if rng.random() < 0.15 else None
    return kind, _Client(rng, kind, anomaly).run()


def workload(seed: int, count: int) -> list[tuple[str, Word]]:
    """Independent client streams, each enforced from a fresh state."""
    rng = random.Random(seed)
    clients = [_client(rng) for _ in range(count)]
    return [(kind, tuple(events)) for kind, events in clients]
