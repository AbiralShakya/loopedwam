"""Aggregate the LoopAgent graph value-iteration sweep into the money plot.

Reads every `results_graph/*.json` (the looped controller cells written by `graph_train.py`) and,
if present, every `results_compare/*.json` (matched-FLOP NON-LOOPED baselines + any extra looped
runs). Then it emits three things:

  (1) an ASCII "money plot" to stdout: success-vs-T per tier, looped vs non-looped, with a params
      column and the adaptive-halt Pareto row -- pure stdlib, always runs;
  (2) if matplotlib imports, PNGs under results_compare/: the success-vs-T curves with error bars,
      and the success-vs-mean-compute Pareto (adaptive halt vs fixed depths vs non-looped) -- the
      whole matplotlib section is guarded so the module still runs end-to-end without it;
  (3) a clean standalone SVG (no deps) of the headline success-vs-T curve, written to
      results_compare/money_plot.svg and also returned by `build_svg()`.

The thesis this plot is meant to *show*: a weight-shared contraction-stable loop turns inference-time
LATENT depth T into success (the curve rises and saturates), the saturation point marches right with
difficulty (depth ~ goal distance), and the ACT halt head matches deep-T accuracy at a fraction of the
mean depth -- beating a matched-compute non-looped net that has K x the params and NO test-time knob.

Schemas consumed
----------------
Each looped cell (graph_train.py) is::

    {"config": {...full Config..., "tier": "hard", "seed": 0,
                "intermediate": 1, "contraction": 1, ...},
     "params": int,
     "curve":   {"1": acc, "2": acc, "4": acc, "8": acc, "12": acc},   # keys are str or int
     "h_norm":  {"1": ..., ...},
     "per_dist":{"3": acc, "4": acc, "5": acc},
     "adaptive":{"acc": float, "mean_depth": float},
     "train_sec": float}

`results_compare/*.json` may hold either the same looped shape OR a NON-LOOPED baseline. A baseline is
recognised by ANY of: top-level "looped": false; "kind"/"arch"/"model" in
{"nonlooped","non-looped","unshared","deep","baseline","mlp"}; or config.contraction missing with an
explicit "depth"/"n_layers" field. A non-looped entry typically reports a single accuracy (its fixed,
non-scalable compute) as `curve` (one key) and/or top-level `acc`/`success`; we read whatever is there.
Everything is defensive: missing cells, missing keys, str-vs-int T keys, and a torch-less / matplotlib-
less box are all tolerated.

Run::

    python -m loopagent.plot                 # ASCII + SVG (+ PNGs if matplotlib present)
    python -m loopagent.plot --root .        # point at a different results dir parent
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from typing import Dict, List, Optional, Tuple

# Canonical depth sweep used everywhere downstream (graph_train.py).
SWEEP: List[int] = [1, 2, 4, 8, 12]
TIER_ORDER = ["easy", "med", "hard"]
CHANCE_NOTE = "chance ~ 1/out_degree"


# --------------------------------------------------------------------------------------------------
# Loading / normalisation
# --------------------------------------------------------------------------------------------------
def _load_dir(path: str) -> List[Tuple[str, dict]]:
    """Load every *.json in `path` as (basename, parsed). Skips unreadable / non-dict files."""
    out: List[Tuple[str, dict]] = []
    if not os.path.isdir(path):
        return out
    for fp in sorted(glob.glob(os.path.join(path, "*.json"))):
        try:
            with open(fp) as f:
                obj = json.load(f)
        except (OSError, ValueError):
            continue
        if isinstance(obj, dict):
            out.append((os.path.basename(fp), obj))
    return out


def _as_int_keyed(d: Optional[dict]) -> Dict[int, float]:
    """Coerce a {T(str|int): val} mapping to {int: float}, dropping junk. Returns {} on None."""
    res: Dict[int, float] = {}
    if not isinstance(d, dict):
        return res
    for k, v in d.items():
        try:
            res[int(k)] = float(v)
        except (TypeError, ValueError):
            continue
    return res


def _tier_of(rec: dict) -> str:
    cfg = rec.get("config") or {}
    return str(cfg.get("tier", rec.get("tier", "?")))


def _seed_of(rec: dict) -> Optional[int]:
    cfg = rec.get("config") or {}
    s = cfg.get("seed", rec.get("seed"))
    try:
        return int(s)
    except (TypeError, ValueError):
        return None


_BASELINE_KINDS = {"nonlooped", "non-looped", "non_looped", "unshared",
                   "deep", "baseline", "mlp", "ff", "feedforward"}


def _is_nonlooped(rec: dict) -> bool:
    """Heuristically decide whether a record is a NON-LOOPED (matched-FLOP) baseline."""
    if rec.get("looped") is False:
        return True
    for key in ("kind", "arch", "model", "type"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip().lower() in _BASELINE_KINDS:
            return True
    cfg = rec.get("config") or {}
    # graph_train writes via asdict(cfg), so model/depth/contraction are NESTED under config.
    mdl = cfg.get("model")
    if isinstance(mdl, str) and mdl.strip().lower() in _BASELINE_KINDS:   # "unshared" -> baseline
        return True
    if isinstance(mdl, str) and mdl.strip().lower() != "looped" and cfg.get("depth"):
        return True
    return False


def _ablation_label(rec: dict) -> Optional[str]:
    """Name the ablation if config flags it (terminal-only / contraction-off); else None."""
    cfg = rec.get("config") or {}
    if "intermediate" in cfg and not cfg.get("intermediate", 1):
        return "terminal_only"
    if "contraction" in cfg and not cfg.get("contraction", 1):
        return "no_contraction"
    return None


class Record:
    """Normalised view of one result file (looped cell or non-looped baseline)."""

    __slots__ = ("name", "raw", "tier", "seed", "nonlooped", "ablation",
                 "curve", "params", "adaptive", "per_dist")

    def __init__(self, name: str, raw: dict):
        self.name = name
        self.raw = raw
        self.tier = _tier_of(raw)
        self.seed = _seed_of(raw)
        self.nonlooped = _is_nonlooped(raw)
        self.ablation = _ablation_label(raw)
        self.curve = _as_int_keyed(raw.get("curve"))
        self.params = raw.get("params")
        self.adaptive = raw.get("adaptive") if isinstance(raw.get("adaptive"), dict) else None
        self.per_dist = _as_int_keyed(raw.get("per_dist"))

    # A non-looped baseline reports one fixed-compute accuracy; recover it from whatever it set.
    def fixed_acc(self) -> Optional[float]:
        for key in ("acc", "success", "accuracy"):
            v = self.raw.get(key)
            if isinstance(v, (int, float)):
                return float(v)
        if self.curve:                       # single-point curve -> take the deepest entry
            return self.curve[max(self.curve)]
        return None

    # The non-looped net's "compute" in loop-equivalent units: its layer count (so it lands on the
    # same x-axis as the looped Pareto). Falls back to 1 if unknown.
    def fixed_compute(self) -> float:
        cfg = self.raw.get("config") or {}
        for key in ("depth", "n_layers", "layers", "compute"):
            v = self.raw.get(key, cfg.get(key))
            if isinstance(v, (int, float)) and v > 0:
                return float(v)
        return float("nan")


def load_records(root: str = ".") -> Tuple[List[Record], List[Record]]:
    """Return (looped_records, nonlooped_records) from results_graph + results_compare under `root`."""
    looped: List[Record] = []
    nonlooped: List[Record] = []
    seen = set()
    for sub in ("results_graph", "results_compare"):
        for name, raw in _load_dir(os.path.join(root, sub)):
            tag = f"{sub}/{name}"
            if tag in seen:
                continue
            seen.add(tag)
            rec = Record(tag, raw)
            (nonlooped if rec.nonlooped else looped).append(rec)
    return looped, nonlooped


# --------------------------------------------------------------------------------------------------
# Aggregation helpers
# --------------------------------------------------------------------------------------------------
def mean_std(xs: List[float]) -> Tuple[float, float]:
    xs = [x for x in xs if isinstance(x, (int, float)) and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return float("nan"), float("nan")
    m = sum(xs) / len(xs)
    sd = (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5
    return m, sd


def tier_curve_stats(records: List[Record], tier: str,
                     include_ablations: bool = False) -> Dict[int, Tuple[float, float, int]]:
    """For one tier: per-T (mean, std, n) over the seeds of the MAIN looped config."""
    rows = [r for r in records if r.tier == tier and (include_ablations or r.ablation is None)]
    stats: Dict[int, Tuple[float, float, int]] = {}
    for T in SWEEP:
        vals = [r.curve[T] for r in rows if T in r.curve]
        if vals:
            m, sd = mean_std(vals)
            stats[T] = (m, sd, len(vals))
    return stats


def present_tiers(records: List[Record]) -> List[str]:
    have = {r.tier for r in records}
    ordered = [t for t in TIER_ORDER if t in have]
    extra = sorted(have - set(TIER_ORDER) - {"?"})
    return ordered + extra + (["?"] if "?" in have else [])


def representative(records: List[Record], tier: str) -> Optional[Record]:
    """Pick the lowest-seed main (non-ablation) record for a tier, for per-dist / adaptive rows."""
    cands = [r for r in records if r.tier == tier and r.ablation is None]
    if not cands:
        cands = [r for r in records if r.tier == tier]
    if not cands:
        return None
    return min(cands, key=lambda r: (r.seed if r.seed is not None else 1 << 30))


# --------------------------------------------------------------------------------------------------
# (1) ASCII money plot
# --------------------------------------------------------------------------------------------------
def _fmt(v: Optional[float], width: int = 5) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return f"{'--':>{width}}"
    return f"{v:>{width}.2f}"


def _params_str(p) -> str:
    if not isinstance(p, (int, float)):
        return "   ?"
    p = int(p)
    if p >= 1_000_000:
        return f"{p / 1e6:.2f}M"
    if p >= 1_000:
        return f"{p / 1e3:.1f}k"
    return str(p)


def _sparkline(vals: List[Optional[float]]) -> str:
    bars = " .:-=+*#%@"
    out = []
    for v in vals:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            out.append(" ")
        else:
            idx = max(0, min(len(bars) - 1, int(round(v * (len(bars) - 1)))))
            out.append(bars[idx])
    return "".join(out)


def ascii_report(looped: List[Record], nonlooped: List[Record]) -> str:
    L: List[str] = []
    bar = "=" * 74
    L.append(bar)
    L.append("LOOPAGENT MONEY PLOT  -  success vs LATENT depth T  (graph value-iteration)")
    L.append("scaling INFERENCE compute in latent space (loop depth), constant output tokens")
    L.append(bar)

    if not looped and not nonlooped:
        L.append("  (no result files found in results_graph/ or results_compare/)")
        L.append(bar)
        return "\n".join(L)

    header = f"  {'tier / config':24s} " + " ".join(f"T={T:<2d}" for T in SWEEP) + "  spark   params"
    L.append(header)
    L.append("  " + "-" * (len(header) - 2))

    # -- MAIN looped curves: per tier, mean +/- std over seeds --
    L.append("  LOOPED (weight-shared, contractive)  -- mean over seeds --")
    for tier in present_tiers(looped):
        stats = tier_curve_stats(looped, tier)
        if not stats:
            continue
        vals = [stats[T][0] if T in stats else None for T in SWEEP]
        rep = representative(looped, tier)
        prm = _params_str(rep.params) if rep else "   ?"
        nseed = max((stats[T][2] for T in stats), default=0)
        tag = f"{tier} (n={nseed})"
        L.append(f"  {tag:24s} " + " ".join(_fmt(v) for v in vals) +
                 f"  {_sparkline(vals)}  {prm:>6s}")
        # std row only when we actually have >1 seed somewhere (3 dp: seed variance is small)
        if any(stats[T][2] > 1 for T in stats):
            sds = [f"+/-{stats[T][1]:.3f}" if T in stats else "  --  " for T in SWEEP]
            L.append(f"  {'  +/- std':24s} " + " ".join(f"{s:>6s}" for s in sds))

    # -- Ablations (if any) --
    abls = [r for r in looped if r.ablation is not None]
    if abls:
        L.append("")
        L.append("  ABLATIONS (Parcae / supervision off)")
        for r in sorted(abls, key=lambda r: (r.tier, r.ablation or "")):
            vals = [r.curve.get(T) for T in SWEEP]
            tag = f"{r.tier}:{r.ablation}"
            L.append(f"  {tag:24s} " + " ".join(_fmt(v) for v in vals) +
                     f"  {_sparkline(vals)}  {_params_str(r.params):>6s}")
        L.append("    no_contraction = A_bar=1 (Parcae off -> expect divergence at high T);")
        L.append("    terminal_only  = no intermediate fixed-point supervision.")

    # -- NON-LOOPED baselines: flat line (no test-time knob), K x params --
    L.append("")
    L.append("  NON-LOOPED baseline (matched-FLOP unshared deep net; NO test-time scaling)")
    if nonlooped:
        for r in sorted(nonlooped, key=lambda r: (r.tier, r.seed if r.seed is not None else 0)):
            acc = r.fixed_acc()
            # a baseline has one fixed accuracy -> draw it flat across the T columns for comparison
            vals = [acc for _ in SWEEP]
            tag = f"{r.tier} (fixed)"
            L.append(f"  {tag:24s} " + " ".join(_fmt(v) for v in vals) +
                     f"  {_sparkline(vals)}  {_params_str(r.params):>6s}")
        L.append("    flat across T by construction: no latent-depth knob. Compare its params column")
        L.append("    (~K x) and its single accuracy against the looped curve's saturated success.")
    else:
        L.append("    (none found -- drop matched-FLOP baselines in results_compare/ to populate this)")

    # -- ADAPTIVE HALT Pareto: match deep-T accuracy at lower MEAN depth --
    L.append("")
    L.append("  ADAPTIVE HALT (Pareto: deep-T success at a fraction of the mean depth)")
    any_ad = False
    for tier in present_tiers(looped):
        rep = representative(looped, tier)
        if rep is None or not rep.adaptive:
            continue
        any_ad = True
        a = rep.adaptive
        deep = rep.curve.get(max(SWEEP)) if rep.curve else None
        acc = a.get("acc")
        md = a.get("mean_depth")
        L.append(f"  {tier:24s} adaptive acc={_fmt(acc).strip()} @ mean_depth="
                 f"{md:.1f}" + (f"   (vs fixed T={max(SWEEP)} acc={_fmt(deep).strip()})"
                                if deep is not None else ""))
    if not any_ad:
        L.append("    (no adaptive field present in any cell)")

    # -- per-distance accuracy of the hardest tier: depth ~ goal distance --
    hard_rep = representative(looped, "hard") or (representative(looped, present_tiers(looped)[-1])
                                                  if present_tiers(looped) else None)
    if hard_rep and hard_rep.per_dist:
        L.append("")
        L.append(f"  PER-DISTANCE accuracy ({hard_rep.tier}, deepest T)  -- farther goal => needs more depth")
        cells = "  ".join(f"d={d}:{_fmt(hard_rep.per_dist[d]).strip()}"
                          for d in sorted(hard_rep.per_dist))
        L.append("    " + cells)

    L.append(bar)
    L.append(f"  read: {CHANCE_NOTE}.  rising curve => latent depth buys success;")
    L.append("        saturation marches right with difficulty (depth ~ goal distance).")
    L.append(bar)
    return "\n".join(L)


# --------------------------------------------------------------------------------------------------
# (3) Standalone SVG of the headline success-vs-T curve  (pure stdlib)
# --------------------------------------------------------------------------------------------------
def build_svg(looped: List[Record], nonlooped: List[Record],
              width: int = 720, height: int = 460) -> str:
    """Hand-rolled SVG (no matplotlib): success-vs-T per tier + a flat non-looped reference line."""
    pad_l, pad_r, pad_t, pad_b = 64, 150, 48, 56
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    xs = SWEEP
    xmin, xmax = min(xs), max(xs)

    def sx(T: int) -> float:
        if xmax == xmin:
            return pad_l + plot_w / 2
        return pad_l + (T - xmin) / (xmax - xmin) * plot_w

    def sy(v: float) -> float:
        return pad_t + (1.0 - v) * plot_h

    colors = ["#2c7fb8", "#f03b20", "#31a354", "#756bb1", "#d95f0e"]
    e = []  # svg elements
    e.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
             f'font-family="ui-sans-serif,system-ui,Helvetica,Arial,sans-serif">')
    e.append(f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>')
    e.append(f'<text x="{pad_l}" y="26" font-size="17" font-weight="700" fill="#111">'
             f'LoopAgent: success vs latent depth T</text>')
    e.append(f'<text x="{pad_l}" y="42" font-size="11" fill="#666">'
             f'weight-shared contractive loop; constant output tokens; {CHANCE_NOTE}</text>')

    # grid + y axis (0..1)
    for g in range(0, 11, 2):
        v = g / 10.0
        y = sy(v)
        e.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
                 f'stroke="#eee" stroke-width="1"/>')
        e.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" font-size="11" fill="#888" '
                 f'text-anchor="end">{v:.1f}</text>')
    # x axis ticks
    for T in xs:
        x = sx(T)
        e.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + plot_h}" '
                 f'stroke="#f5f5f5" stroke-width="1"/>')
        e.append(f'<text x="{x:.1f}" y="{pad_t + plot_h + 18:.1f}" font-size="11" fill="#888" '
                 f'text-anchor="middle">{T}</text>')
    e.append(f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" '
             f'y2="{pad_t + plot_h}" stroke="#bbb" stroke-width="1.5"/>')
    e.append(f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
             f'stroke="#bbb" stroke-width="1.5"/>')
    e.append(f'<text x="{pad_l + plot_w / 2:.1f}" y="{height - 14}" font-size="12" fill="#444" '
             f'text-anchor="middle">latent depth T (loop iterations)</text>')
    e.append(f'<text x="16" y="{pad_t + plot_h / 2:.1f}" font-size="12" fill="#444" '
             f'text-anchor="middle" transform="rotate(-90 16 {pad_t + plot_h / 2:.1f})">'
             f'success</text>')

    legend = []
    ci = 0
    for tier in present_tiers(looped):
        stats = tier_curve_stats(looped, tier)
        pts = [(T, stats[T]) for T in SWEEP if T in stats]
        if not pts:
            continue
        color = colors[ci % len(colors)]
        ci += 1
        poly = " ".join(f"{sx(T):.1f},{sy(m):.1f}" for T, (m, _sd, _n) in pts)
        e.append(f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for T, (m, sd, n) in pts:
            x, y = sx(T), sy(m)
            if n > 1 and sd > 0:  # error bar
                e.append(f'<line x1="{x:.1f}" y1="{sy(max(0, m - sd)):.1f}" x2="{x:.1f}" '
                         f'y2="{sy(min(1, m + sd)):.1f}" stroke="{color}" stroke-width="1.4"/>')
            e.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{color}"/>')
        legend.append((f"looped: {tier}", color, "line"))

    # adaptive-halt markers (star-ish) per tier
    for tier in present_tiers(looped):
        rep = representative(looped, tier)
        if rep and rep.adaptive and isinstance(rep.adaptive.get("mean_depth"), (int, float)) \
                and isinstance(rep.adaptive.get("acc"), (int, float)):
            md = rep.adaptive["mean_depth"]
            acc = rep.adaptive["acc"]
            md_c = min(max(md, xmin), xmax)
            x, y = sx(md_c), sy(acc)
            e.append(f'<path d="M{x:.1f},{y - 6:.1f} l1.8,3.7 l4,0.6 l-3,2.8 l0.8,4 '
                     f'l-3.6,-1.9 l-3.6,1.9 l0.8,-4 l-3,-2.8 l4,-0.6 z" '
                     f'fill="#111" stroke="#fff" stroke-width="0.6"/>')

    # non-looped baselines as flat dashed reference lines (one fixed accuracy each)
    for r in nonlooped:
        acc = r.fixed_acc()
        if acc is None:
            continue
        y = sy(acc)
        e.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" y2="{y:.1f}" '
                 f'stroke="#999" stroke-width="2" stroke-dasharray="6 4"/>')
        legend.append((f"non-looped {r.tier} ({_params_str(r.params)})", "#999", "dash"))

    # legend
    lx = pad_l + plot_w + 16
    ly = pad_t + 4
    for label, color, kind in legend[:12]:
        if kind == "dash":
            e.append(f'<line x1="{lx}" y1="{ly - 4:.1f}" x2="{lx + 22}" y2="{ly - 4:.1f}" '
                     f'stroke="{color}" stroke-width="2" stroke-dasharray="6 4"/>')
        else:
            e.append(f'<line x1="{lx}" y1="{ly - 4:.1f}" x2="{lx + 22}" y2="{ly - 4:.1f}" '
                     f'stroke="{color}" stroke-width="2.5"/>')
            e.append(f'<circle cx="{lx + 11}" cy="{ly - 4:.1f}" r="3" fill="{color}"/>')
        e.append(f'<text x="{lx + 28}" y="{ly:.1f}" font-size="11" fill="#333">{label}</text>')
        ly += 19
    if any(representative(looped, t) and representative(looped, t).adaptive for t in present_tiers(looped)):
        e.append(f'<path d="M{lx + 11:.1f},{ly - 10:.1f} l1.8,3.7 l4,0.6 l-3,2.8 l0.8,4 '
                 f'l-3.6,-1.9 l-3.6,1.9 l0.8,-4 l-3,-2.8 l4,-0.6 z" fill="#111"/>')
        e.append(f'<text x="{lx + 28}" y="{ly:.1f}" font-size="11" fill="#333">adaptive halt</text>')

    e.append('</svg>')
    return "\n".join(e)


# --------------------------------------------------------------------------------------------------
# (2) matplotlib PNGs  (fully guarded)
# --------------------------------------------------------------------------------------------------
def save_pngs(looped: List[Record], nonlooped: List[Record], out_dir: str) -> List[str]:
    """Save success-vs-T (error bars) and success-vs-mean-compute Pareto PNGs. No-op w/o matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - environment-dependent
        print(f"  [matplotlib unavailable: {exc}; skipping PNGs]")
        return []

    os.makedirs(out_dir, exist_ok=True)
    written: List[str] = []
    colors = ["#2c7fb8", "#f03b20", "#31a354", "#756bb1", "#d95f0e"]

    # ---- Figure A: success vs T, per tier, with error bars ----
    figA, axA = plt.subplots(figsize=(7.2, 4.6))
    for i, tier in enumerate(present_tiers(looped)):
        stats = tier_curve_stats(looped, tier)
        pts = [(T, stats[T]) for T in SWEEP if T in stats]
        if not pts:
            continue
        Ts = [T for T, _ in pts]
        ms = [s[0] for _, s in pts]
        sds = [s[1] for _, s in pts]
        axA.errorbar(Ts, ms, yerr=sds, marker="o", capsize=3, lw=2.2,
                     color=colors[i % len(colors)], label=f"looped: {tier}")
    for r in nonlooped:
        acc = r.fixed_acc()
        if acc is not None:
            axA.axhline(acc, ls="--", lw=1.8, color="#888",
                        label=f"non-looped {r.tier} ({_params_str(r.params)})")
    axA.set_xlabel("latent depth T (loop iterations)")
    axA.set_ylabel("success")
    axA.set_title("LoopAgent: success vs latent depth T")
    axA.set_ylim(0, 1.02)
    axA.set_xticks(SWEEP)
    axA.grid(alpha=0.25)
    axA.legend(fontsize=8, loc="lower right")
    figA.tight_layout()
    pa = os.path.join(out_dir, "success_vs_T.png")
    figA.savefig(pa, dpi=150)
    plt.close(figA)
    written.append(pa)

    # ---- Figure B: success vs MEAN compute -- adaptive halt vs fixed depths vs non-looped ----
    figB, axB = plt.subplots(figsize=(7.2, 4.6))
    for i, tier in enumerate(present_tiers(looped)):
        stats = tier_curve_stats(looped, tier)
        pts = [(T, stats[T][0]) for T in SWEEP if T in stats]
        color = colors[i % len(colors)]
        if pts:  # fixed-depth frontier: compute == T
            axB.plot([T for T, _ in pts], [m for _, m in pts], marker="o", lw=2,
                     color=color, alpha=0.85, label=f"fixed depth: {tier}")
        rep = representative(looped, tier)
        if rep and rep.adaptive and isinstance(rep.adaptive.get("mean_depth"), (int, float)) \
                and isinstance(rep.adaptive.get("acc"), (int, float)):
            axB.scatter([rep.adaptive["mean_depth"]], [rep.adaptive["acc"]], marker="*",
                        s=260, color=color, edgecolor="k", zorder=5,
                        label=f"adaptive halt: {tier}")
    for r in nonlooped:
        acc = r.fixed_acc()
        comp = r.fixed_compute()
        if acc is None:
            continue
        if comp == comp:  # not NaN -> place at its compute
            axB.scatter([comp], [acc], marker="X", s=130, color="#444", zorder=4,
                        label=f"non-looped {r.tier}")
        else:
            axB.axhline(acc, ls="--", lw=1.6, color="#888",
                        label=f"non-looped {r.tier} ({_params_str(r.params)})")
    axB.set_xlabel("mean compute (loop iterations / layers)")
    axB.set_ylabel("success")
    axB.set_title("Pareto: adaptive halt matches deep-T success at lower mean compute")
    axB.set_ylim(0, 1.02)
    axB.grid(alpha=0.25)
    axB.legend(fontsize=8, loc="lower right")
    figB.tight_layout()
    pb = os.path.join(out_dir, "pareto_success_vs_compute.png")
    figB.savefig(pb, dpi=150)
    plt.close(figB)
    written.append(pb)
    return written


# --------------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------------
def run(root: str = ".") -> dict:
    """Full pipeline. Returns a small dict of what was produced (handy for tests/automation)."""
    looped, nonlooped = load_records(root)

    report = ascii_report(looped, nonlooped)
    print(report)

    out_dir = os.path.join(root, "results_compare")
    os.makedirs(out_dir, exist_ok=True)

    # (3) SVG -- always, pure stdlib
    svg = build_svg(looped, nonlooped)
    svg_path = os.path.join(out_dir, "money_plot.svg")
    try:
        with open(svg_path, "w") as f:
            f.write(svg)
        print(f"\n  wrote SVG  -> {svg_path}")
    except OSError as exc:
        print(f"\n  [could not write SVG: {exc}]")
        svg_path = None

    # (2) PNGs -- guarded
    pngs = save_pngs(looped, nonlooped, out_dir)
    for p in pngs:
        print(f"  wrote PNG  -> {p}")

    return {"n_looped": len(looped), "n_nonlooped": len(nonlooped),
            "svg": svg_path, "pngs": pngs}


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default=".",
                   help="parent dir containing results_graph/ and results_compare/ (default: .)")
    args = p.parse_args()
    run(args.root)


if __name__ == "__main__":
    main()
