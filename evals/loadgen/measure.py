"""What every regime shares: the context it measures through, the tiers, the warmup and the goodput search.
The regimes themselves are in evals/regimes/."""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field

from . import workload as W
from .arrivals import DEFAULT_MODEL, Model
from .runner import CONVERSATIONAL, INTERACTIVE, Limits, find_goodput, run_closed, run_open, summarize

TIERS = {"min": {"probe_s": 15.0, "final_s": 30.0}, "full": {"probe_s": 60.0, "final_s": 600.0}}
MAX_STRETCH = 4.0
ARRIVALS: Model | None = None       # the fitted timing model, loaded on first use


def arrivals() -> Model:
    global ARRIVALS
    if ARRIVALS is None:
        ARRIVALS = Model.load(DEFAULT_MODEL)
    return ARRIVALS


@dataclass
class Ctx:
    url: str
    model: str
    corpus: str | None = None          # an evals/traces/ dir; None = synthetic prompts
    workload: str | None = None        # an evals/public/ JSONL file instead of the corpus
    arrivals: str | None = None        # an arrivals.json fitted to the workload's own timing; None = the default model
    split: str = "seen"
    synthetic: bool = False            # every pool generated fresh from the corpus's seen split
    tier: str = "min"
    seed: int = 0
    timeout: float = 600.0
    count_tokens: object = None        # reference tokenizer's encode, to re-count output tokens; None = server usage
    chat_kwargs: dict = field(default_factory=dict)   # the target's chat_template_kwargs
    min_requests: int = 100            # a probe runs until it holds this many
    interactive: Limits = INTERACTIVE  # MLPerf limits
    conversational: Limits = CONVERSATIONAL
    rows: list | None = None           # when a list, every measured row lands here (no text), tagged with its call
    hints: dict = field(default_factory=dict)   # {regime: {"load" | "concurrency": x}}: where the base's search ended
    bands: dict = field(default_factory=dict)   # {regime: run-to-run band %}: the search's resolution
    tol: float | None = None                    # the search's relative resolution for every regime, over the bands
    client_procs: int | None = None             # client processes (default: 4 open loop, 1 closed loop)
    client_cpus: list | None = None             # cores the client runs on (Linux), apart from the server's
    max_model_len: int = 131072                 # the server's longest sequence; agentx drops sessions that cannot fit
    on_rows: object = None             # called with each run_open/run_closed call's rows
    _pools: dict = field(default_factory=dict)
    _calls: int = 0
    _warm: bool = False

    @property
    def probe_s(self) -> float:
        return TIERS[self.tier]["probe_s"]

    @property
    def final_s(self) -> float:
        return TIERS[self.tier]["final_s"]

    def pool(self, cls: str | None = None) -> list[dict]:
        """Corpus records of one class (None = every class) for this split; generated ones with `synthetic`."""
        if self.workload is not None:
            cls = "workload"
        if cls not in self._pools:
            if self.workload is not None:
                self._pools[cls] = W.workload_file(self.workload)
            elif self.corpus is None:
                self._pools[cls] = W.synthetic(100, seed=self.seed, prefix=cls or "mix")
            elif self.synthetic:
                from . import synth
                self._pools[cls] = synth.records(self.corpus, cls, self.seed, self.split)
            else:
                classes = [cls] if cls else W.corpus_classes(self.corpus)
                self._pools[cls] = [r for c in classes for r in W.corpus(self.corpus, c, self.split)]
        return self._pools[cls]

    def arrival_model(self) -> Model:
        return Model.load(self.arrivals) if self.arrivals else arrivals()

    def duration(self, rate: float, final: bool) -> float:
        """Tier length, stretched to hold `min_requests` at `rate` but never past `MAX_STRETCH` x."""
        base = self.final_s if final else self.probe_s
        return min(max(base, self.min_requests / rate), base * MAX_STRETCH)

    def run_open(self, reqs):
        started = time.time()
        return self._keep(run_open(self.url, self.model, reqs, self.timeout, self.count_tokens, self.client_procs or 4,
                                   chat_kwargs=self.chat_kwargs, cpus=self.client_cpus), started)

    def run_closed(self, reqs, c, duration, procs: int | None = None, min_requests: int = 0, max_s: float | None = None):
        started = time.time()
        rows, elapsed = run_closed(self.url, self.model, reqs, c, duration, self.timeout, self.count_tokens,
                                   chat_kwargs=self.chat_kwargs, procs=procs or self.client_procs or 1,
                                   cpus=self.client_cpus, min_requests=min_requests, max_s=max_s)
        return self._keep(rows, started), elapsed

    def _keep(self, rows, started: float):
        """Rows into the sink: `call` numbers the run_open/run_closed call, `call_started_at` is its epoch start."""
        if self.rows is not None:
            self.rows.extend({"call": self._calls, "call_started_at": started, **r.to_dict()} for r in rows)
            self._calls += 1
        if self.on_rows is not None:
            self.on_rows(rows)
        return rows

    def search(self, regime: str, start: float) -> dict:
        """find_goodput's start, growth and tolerance for a regime, from its hint and noise band when known."""
        tol = self.tol or (self.bands.get(regime) or 10.0) / 100
        hint = (self.hints.get(regime) or {}).get("load")
        if not hint:
            return {"start": start, "rel_tol": tol}
        return {"start": hint, "rel_tol": tol, "growth": 1 + 2 * tol, "min_load": hint / 16}

    @classmethod
    def from_target(cls, t, url: str, **kw) -> "Ctx":
        """A Ctx for the target: its model, chat kwargs, corpus and limits; `kw` overrides (tier, split, seed...)."""
        from .runner import Limits
        if t.max_model_len:
            kw.setdefault("max_model_len", t.max_model_len)
        return cls(url, t.model, str(t.corpus_dir) if t.corpus_dir.is_dir() else None, chat_kwargs=t.chat_kwargs,
                   interactive=Limits(t.interactive.ttft_s, t.interactive.tpot_s),
                   conversational=Limits(t.conversational.ttft_s, t.conversational.tpot_s), **kw)


WARM_CONCURRENCY = 256


def warmup(ctx: Ctx, pool: list[dict], n: int = 8):
    """Once per Ctx, the corpus mix closed loop at WARM_CONCURRENCY for a probe's length; then `n` regime records."""
    if not ctx._warm:
        ctx._warm = True
        order = random.Random(f"{ctx.seed}:warmup").sample(ctx.pool(None), len(ctx.pool(None)))
        run_closed(ctx.url, ctx.model, W.Cycle(order, "w"), WARM_CONCURRENCY, ctx.probe_s, ctx.timeout,
                   chat_kwargs=ctx.chat_kwargs, procs=ctx.client_procs or 4, cpus=ctx.client_cpus)
    run_closed(ctx.url, ctx.model, [W.to_request(r, max_tokens=32) for r in pool[:n]], 4, None, ctx.timeout,
               chat_kwargs=ctx.chat_kwargs)


def result(name, objective, value, direction, summary, **extra) -> dict:
    return {"regime": name, "objective": objective, "value": value, "better": direction, "summary": summary,
            "valid": summary["valid"] if summary else False,
            "invalid_reasons": summary["invalid_reasons"] if summary else ["no measurement"], **extra}


def search_and_confirm(measure, search_args: dict) -> tuple[float | None, dict | None, dict]:
    """find_goodput with measure(load, final=False), then confirm with measure(load, final=True), backing off on a miss.
    Returns (confirmed load or None, final summary, the search's bracket and probes)."""
    search = find_goodput(lambda x: measure(x, False), **search_args)
    load, final, step = search["goodput"], None, 1 - search_args.get("rel_tol", 0.1)
    for _ in range(6):
        if load is None:
            break
        final = measure(load, True)
        if final["meets_limits"] or not final["valid"]:
            break
        search["fails_at"] = min(search["fails_at"] or load, load)
        load *= step
    ok = final is not None and final["meets_limits"] and final["valid"]
    if final is None and search["probes"]:
        final = search["probes"][-1]
    return (load if ok else None), final, bracket(search)


def bracket(search: dict) -> dict:
    """Where the search ended: the lowest failing load and why it stopped, beside its probes."""
    return {"fails_at": search["fails_at"], "stopped": search["stopped"], "probes": search["probes"]}


def settle_s(reqs: list, limits: Limits) -> float:
    """How long a request may take at the limits: the TTFT limit + its p90 length x the TPOT limit."""
    n = sorted(r.max_tokens for r in reqs)
    return limits.ttft_s + n[int(0.9 * (len(n) - 1))] * limits.tpot_s if n else 0.0


def goodput_regime(ctx: Ctx, name: str, objective: str, build, limits: Limits, per_unit: float = 1.0,
                   ramp_s: float = 0.0) -> dict:
    """Open-loop goodput: `build(load, duration)` makes the schedule; `per_unit` = requests per unit of load.
    Only requests scheduled in the probe's window are scored; arrivals also run before and after it."""
    start = ctx.min_requests / (ctx.probe_s * per_unit)
    settle = settle_s(build(start, ctx.probe_s), limits)
    lead = ramp_s + settle

    def measure(load, final):
        duration = ctx.duration(load * per_unit, final)
        rows = ctx.run_open(build(load, lead + duration + settle))
        return summarize([r for r in rows if lead <= r.scheduled_s < lead + duration], limits, duration)
    load, final, found = search_and_confirm(measure, ctx.search(name, start))
    return result(name, objective, load, "higher", final, settle_s=settle, **found)


REAL_TRAFFIC = ("real conversation traffic (evals/loadgen/arrivals.json, fitted from BurstGPT's conversation log): sittings "
                "start as a Poisson process at the load's rate, each a run of turns of one conversation (a resumed one "
                "carries its history) with the gap to the next turn drawn from the real gaps by turn, users "
                "mid-conversation from t=0; load rises by raising the sitting rate")
MEASUREMENT = ("TTFT runs from a request's scheduled send to its initial real token; TPOT = (E2E - TTFT) / (n - 1), "
               "tokens recounted with the reference tokenizer. A request is good when it meets both the TTFT and the TPOT "
               "limit; goodput is the highest load at which at least 99% of requests are good. A run is invalid on any "
               "silent drop, truncation or crash, or when the client's own send lag p99 exceeds 10 ms. When the corpus "
               "carries the reference's answer lengths, every request is sent with ignore_eos at a fixed length (the "
               "regime's max_tokens where it names one, else the length of the reference's own answer to the corpus "
               "messages it carries, measured without the shared-prefix regime's system prompt and without the salt) and "
               "special tokens kept in the text; an answer that ends before that length is a truncation. Every request is "
               "salted (\"[k] \" before its conversation's opening message, k numbered within one schedule: one probe, "
               "one level or one final), so no two requests of a schedule share a prefix except the turns of one "
               "conversation and the shared system prompt. Every engine launch gets an unscored warmup ahead of the regimes "
               f"it measures: the corpus mix closed loop at concurrency {WARM_CONCURRENCY} for a probe's length.")
