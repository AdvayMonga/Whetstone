"""A config search's best value against its turns, as an SVG: the best so far as a step line, every measured trial as
a dot, the baseline dashed. Hover a dot for its turn, branch, change and value."""
from __future__ import annotations

from html import escape

W, H, PAD_L, PAD_R, PAD_T, PAD_B = 720, 400, 72, 24, 40, 48
STYLE = """<style>
svg{--surface:#ffffff;--ink:#191919;--ink2:#666666;--grid:#e5e5e5;--series:#257de0;font-family:system-ui,sans-serif}
@media (prefers-color-scheme:dark){svg{--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#333333;--series:#338ced}}
.bg{fill:var(--surface)}.t{fill:var(--ink);font-size:14px}.a{fill:var(--ink2);font-size:11px}
.g{stroke:var(--grid);stroke-width:1}.base{stroke:var(--ink2);stroke-width:1;stroke-dasharray:4 4}
.best{fill:none;stroke:var(--series);stroke-width:2}.trial{fill:var(--surface);stroke:var(--ink2);stroke-width:1.5}
.win{fill:var(--series);stroke:var(--surface);stroke-width:2}
</style>"""


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    step = (hi - lo) / (n - 1) if hi > lo else 1.0
    return [lo + i * step for i in range(n)]


def svg(records: list[dict]) -> str:
    """The graph of one run's `config` records (turn 0 is the baseline)."""
    base = next(r for r in records if r["config"]["turn"] == 0)["result"]
    unit, last = base["unit"], max(r["config"]["turn"] for r in records)
    pts = [(r["config"]["turn"], r["result"]["value"], r) for r in records if r["result"].get("value") is not None]
    vals = [v for _, v, _ in pts]
    lo, hi = min(vals), max(vals)
    lo, hi = lo - (hi - lo or abs(lo) or 1) * 0.1, hi + (hi - lo or abs(hi) or 1) * 0.1
    x = lambda t: PAD_L + (W - PAD_L - PAD_R) * (t / max(last, 1))
    y = lambda v: PAD_T + (H - PAD_T - PAD_B) * (1 - (v - lo) / (hi - lo))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img">', STYLE,
           f'<rect class="bg" width="{W}" height="{H}"/>',
           f'<text class="t" x="{PAD_L}" y="22">Best {escape(unit)} by turn ({escape(base["objective"]["metric"])}, '
           f'{"higher" if base["objective"]["metric"] in ("goodput", "curve") else "lower"} is better)</text>']
    for v in _ticks(lo, hi):
        out += [f'<line class="g" x1="{PAD_L}" x2="{W - PAD_R}" y1="{y(v):.1f}" y2="{y(v):.1f}"/>',
                f'<text class="a" x="{PAD_L - 8}" y="{y(v) + 4:.1f}" text-anchor="end">{v:.3g}</text>']
    for t in sorted({round(t) for t in _ticks(0, last, min(last + 1, 6))}):
        out.append(f'<text class="a" x="{x(t):.1f}" y="{H - PAD_B + 18}" text-anchor="middle">{t}</text>')
    out += [f'<text class="a" x="{(PAD_L + W - PAD_R) / 2}" y="{H - 8}" text-anchor="middle">turn</text>',
            f'<line class="base" x1="{PAD_L}" x2="{W - PAD_R}" y1="{y(base["value"]):.1f}" y2="{y(base["value"]):.1f}"/>',
            f'<text class="a" x="{W - PAD_R}" y="{y(base["value"]) - 6:.1f}" text-anchor="end">baseline</text>']
    steps, cur = [], base["value"]
    for t, v, r in pts:
        if r["result"].get("best"):
            steps += [(t, cur), (t, v)]
            cur = v
    steps = [(0, base["value"]), *steps, (last, cur)]
    out.append('<path class="best" d="' + " ".join(f'{"M" if i == 0 else "L"}{x(t):.1f},{y(v):.1f}'
                                                    for i, (t, v) in enumerate(steps)) + '"/>')
    for t, v, r in pts:
        res, c = r["result"], r["config"]
        tip = (f"turn {t}: {v:.4g} ({res.get('gain_pct') or 0:+.1f}%)\nbranch "
               f"{', '.join(f'{k}={b}' for k, b in c['branch']) or 'main'}\n"
               f"{c.get('group') or ('baseline' if t == 0 else 'branch seed')}: {res.get('hypothesis') or ''}")
        out.append(f'<circle class="{"win" if res.get("best") else "trial"}" cx="{x(t):.1f}" cy="{y(v):.1f}" r="5">'
                   f'<title>{escape(tip)}</title></circle>')
    return "\n".join([*out, "</svg>"]) + "\n"


def main(argv: list[str] | None = None) -> int:
    """lab configs graph [--run RUN] [--out FILE.svg]: the store's ledger pulled, the run's graph written."""
    import argparse
    from pathlib import Path

    from whetstone.records import sync
    from whetstone.records import ledger
    from whetstone.records.remote import open_remote
    ap = argparse.ArgumentParser(prog="lab configs graph", description=__doc__.split("\n")[0])
    ap.add_argument("--run", help="default: the newest config search")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    sync.pull_ledger(ledger.ROOT, open_remote())
    recs = list(ledger.records(kind="config"))
    run = a.run or max((r["run"] for r in recs), default=None)
    recs = [r for r in recs if r["run"] == run]
    if not recs:
        print(f"no config search {run or ''} in the ledger")
        return 1
    out = a.out or ledger.ROOT.parent / "runs" / "configs" / f"{run}.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg(recs))
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
