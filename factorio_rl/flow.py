"""The flow reference: what machine counts could make if every item moved perfectly.

ONE module, so that the executor's per-item ``flow_eta`` (``RawObs.flow_eta``) and LOGI-EVAL's ``factory_eta``
(``scripts/logi_eval.py``) are measured against the same ideal and cannot drift apart.  Everything comes from the spec's
tables (``MacroSpec.kind_in`` / ``kind_out`` / ``kind_rate`` / ``lab_speed`` / ``tech_packs`` / ``tech_time``, which
``GameData`` fills); nothing of ``MacroCodec`` (masks, caps, hand-craft planner) is used or copied.

The model is a linear program.  A kind ``k`` runs ``x_k`` cycles per second, ``0 <= x_k <= count_k * kind_rate_k``; one cycle
takes ``kind_in[k]`` items and makes ``kind_out[k]`` items; no item may be consumed faster than it is made plus the free supply
(stock drawn down, hand-crafted output, mined output: things the machines did not make).  There is no stock cap and no service
period of the daemon, no fuel and no electricity.  Three questions are asked of it:

* :func:`ideal_rates`: the most of ONE item the counts could make, each item on its own ("machine mix against use": it
  ignores that research takes packs in fixed ratios, so the sum over packs cannot all be reached at once);
* :func:`research_rate`: the most research units per second of a technology mix, packs in the technologies' ratios, labs
  as the other limit (the factory-level reference of LOGI-EVAL);
* :func:`rocket_part_rate`: the most rocket parts per second (the final product once research is done).

Research-speed bonuses of the labs are in the model (:func:`lab_bonus_of`, the same additive rule as ``FactorySim``: lab speed
times ``1 + sum of the modifiers of the finished technologies``).  Not in the model, so a measurement can still exceed it: supply
that is not in the free-supply argument (clearing yields) and items that the game's production statistics count and the machines
did not make.
"""
from __future__ import annotations

import numpy as np
import torch

from .spec import MINE_TARGETS, MacroCodec, MacroSpec


def lp_max(c: np.ndarray, M: np.ndarray, b: np.ndarray, u: np.ndarray, tol: float = 1e-9, max_iter: int = 100_000):
    """max c.x  s.t.  M x <= b, 0 <= x <= u, with b >= 0 (so x = 0 is feasible).  Tableau simplex with Bland's rule (the
    right-hand sides are often zero, so the problem is degenerate and the cheaper pivot rules can cycle).
    Returns ``(optimum, x)``."""
    c, M, b, u = (np.asarray(a, np.float64) for a in (c, M, b, u))
    if (b < -tol).any():
        raise ValueError("lp_max needs b >= 0")
    m, n = M.shape
    T = np.zeros((m + n + 1, n + m + n + 1))
    T[:m, :n] = M
    T[:m, n:n + m] = np.eye(m)
    T[:m, -1] = b
    T[m:m + n, :n] = np.eye(n)
    T[m:m + n, n + m:n + m + n] = np.eye(n)
    T[m:m + n, -1] = u
    T[-1, :n] = -c
    basis = list(range(n, n + m + n))
    for _ in range(max_iter):
        cand = np.nonzero(T[-1, :-1] < -tol)[0]
        if len(cand) == 0:
            x = np.zeros(n + m + n)
            for row, var in enumerate(basis):
                x[var] = T[row, -1]
            return float(T[-1, -1]), x[:n]
        j = int(cand[0])
        col = T[:-1, j]
        pos = col > tol
        if not pos.any():
            return float("inf"), np.full(n, np.inf)
        ratios = np.full(m + n, np.inf)
        ratios[pos] = T[:-1, -1][pos] / col[pos]
        ties = np.nonzero(ratios <= ratios.min() + 1e-12)[0]
        r = int(min(ties, key=lambda i: basis[i]))
        T[r] /= T[r, j]
        for i in np.nonzero(np.abs(T[:, j]) > 0)[0]:
            if i != r:
                T[i] -= T[i, j] * T[r]
        basis[r] = j
    raise RuntimeError("simplex did not converge")


def counts_vector(spec: MacroSpec, machines: dict[str, float]) -> np.ndarray:
    """[K] machine counts from a {kind name: count} dict (a trace's ``machines``)."""
    v = np.zeros(spec.n_kinds)
    for name, n in machines.items():
        v[spec.kind_index[name]] = n
    return v


def _net(spec: MacroSpec, ks: np.ndarray) -> np.ndarray:
    """[I, Ka] net items per cycle of the running kinds."""
    return (spec.kind_out.astype(np.float64) - spec.kind_in.astype(np.float64)).T[:, ks]


def _free_vector(spec: MacroSpec, free: dict[str, float] | None) -> np.ndarray:
    f = np.zeros(spec.n_items)
    for name, v in (free or {}).items():
        if name in spec.item_index and v > 0:
            f[spec.item_index[name]] = v
    return f


def ideal_rates(spec: MacroSpec, machines: np.ndarray, items: list[str], free: dict[str, float] | None = None) -> dict[str, float]:
    """The most of each item per game second the counts ``machines`` [K] could make, each item on its own."""
    ub = np.asarray(machines, np.float64) * spec.kind_rate
    ks = np.nonzero(ub > 0)[0]
    if len(ks) == 0:
        return {i: 0.0 for i in items}
    A = _net(spec, ks)
    f = _free_vector(spec, free)
    return {it: max(0.0, lp_max(A[spec.item_index[it]], -A, f, ub[ks])[0]) for it in items}


def lab_bonus_of(spec: MacroSpec, techs) -> float:
    """The laboratory research-speed bonus of the finished technologies ``techs`` (names): the sum of their ``laboratory-speed``
    modifiers (``spec.tech_lab_speed``, read from the game data).  Additive, as ``FactorySim`` combines them
    (``labs * (1 + bonus)``)."""
    idx = {t: i for i, t in enumerate(spec.techs)}
    return float(sum(float(spec.tech_lab_speed[idx[t]]) for t in techs if t in idx))


def research_rate(spec: MacroSpec, machines: np.ndarray, pack_per_unit: np.ndarray, unit_time: float,
                  free: dict[str, float] | None = None, lab_bonus: float = 0.0) -> float:
    """Research units per second of a technology (mix) the counts could do with perfect movement: packs consumed in the ratios
    ``pack_per_unit`` [I] (the spec's ``tech_packs`` row, or a time-weighted mix of rows), at most
    ``sum(labs * lab_speed) * (1 + lab_bonus) / unit_time`` units per second, packs from the machines or from ``free``."""
    counts = np.asarray(machines, np.float64)
    lab_cap = float(sum(counts[k] * s for k, s in zip(spec.lab_kinds, spec.lab_speed))) * (1.0 + lab_bonus) / max(unit_time, 1e-9)
    ub = counts * spec.kind_rate
    ks = np.nonzero(ub > 0)[0]
    if lab_cap <= 0:
        return 0.0
    A = _net(spec, ks) if len(ks) else np.zeros((spec.n_items, 0))
    # variables: x (running kinds) then r (units/s).  Per item: -A x + pack_per_unit * r <= free
    M = np.hstack([-A, np.asarray(pack_per_unit, np.float64).reshape(-1, 1)])
    val, _ = lp_max(np.r_[np.zeros(len(ks)), 1.0], M, _free_vector(spec, free), np.r_[ub[ks], lab_cap])
    return max(0.0, val)


def rocket_part_rate(spec: MacroSpec, machines: np.ndarray, free: dict[str, float] | None = None) -> float:
    """Rocket parts per second the silos could make with perfect movement of their ingredients."""
    ub = np.asarray(machines, np.float64) * spec.kind_rate
    ks = np.nonzero(ub > 0)[0]
    silo = [i for i, k in enumerate(ks) if spec.kind_role[k] == "silo"]
    if not silo:
        return 0.0
    A = _net(spec, ks)
    c = np.zeros(len(ks))
    c[silo] = 1.0  # one part per cycle
    return max(0.0, lp_max(c, -A, _free_vector(spec, free), ub[ks])[0])


def _craft_totals(spec: MacroSpec, recipe: str) -> tuple[dict[str, float], dict[str, float]]:
    """(products, ingredients) of ONE hand craft of ``recipe`` with every intermediate crafted by hand too: what the game's production
    statistics count for it (docs/MACRO_SPEC.md section 7: the executor crafts missing intermediates first).

    The numbers come from ``MacroCodec.hand_plan``, the one hand-crafting planner (nothing of it is copied here), run on an
    EMPTY inventory, so that every intermediate is crafted.  Two probes of it give the totals without a crafts count:

    * the amount of an item the whole craft needs (ingredients of the recipe plus those of its intermediate crafts) is what the planner
      reports as ``consume`` when exactly that item is in stock in plenty (nothing of it is crafted, the levels above it are unchanged);
    * the surplus intermediates it returns on completion (the 4th copper cable of two crafts) is its ``extra`` on the empty inventory.

    Every item the craft needs is consumed (by the recipe itself or by an intermediate craft); an item with a hand recipe is produced
    in the amount needed plus the surplus; the recipe's own products come on top.  This is a stock-FREE count, an upper bound on the
    intermediates: the real executor uses what the inventory holds first (docs/LOGI_EVAL.md section 4)."""
    cache = spec.__dict__.setdefault("_flow_craft_totals", {})
    if recipe in cache:
        return cache[recipe]
    rec = spec.gd.recipes[recipe]
    prod, ing = dict(rec.products), {}
    if recipe in spec.hand:
        codec = _codec_of(spec)
        n, h = spec.n_items, spec.hand.index(recipe)
        stock = torch.zeros(n + 1, n)  # row 0: empty inventory; row 1 + b: plenty of item b only
        stock[1 + torch.arange(n), torch.arange(n)] = 1e9
        need = codec.hand_in[h].reshape(1, 1, n).expand(n + 1, 1, n)
        ok = torch.ones(n + 1, spec.n_hand, dtype=torch.bool)
        _, consume, extra, _ = codec.hand_plan(stock, need, ok)
        needed = torch.diagonal(consume[1:, 0, :]).numpy()  # [I] what the whole craft takes of each item
        surplus = extra[0, 0].numpy()
        for i, name in enumerate(spec.items):
            if needed[i] > 1e-6:
                ing[name] = round(float(needed[i]), 4)
                if spec.item_hand[i] >= 0:
                    prod[name] = prod.get(name, 0.0) + round(float(needed[i] + surplus[i]), 4)
    else:  # not a hand recipe of the spec: the recipe alone
        ing = dict(rec.ingredients)
    cache[recipe] = (prod, ing)
    return prod, ing


def hand_flows(spec: MacroSpec, steps: list[dict]) -> tuple[dict[str, float], dict[str, float]]:
    """(products, ingredients) of the valid hand crafts in ``steps`` plus, added to the products, the yield of its MINE actions: what
    the character produced and consumed outside every machine and every daemon move.

    A craft counts as the game's production statistics count it: the intermediates the hand-crafting planner makes for it are in
    both sums (a hand-built drill is 5 gears, 3 circuits and 10 cables as well as the drill; the gears the drill takes appear as
    produced and as consumed, so their net is zero).  The trace does not carry the stock before each craft, so the intermediates are
    counted as if none were in stock: an UPPER BOUND on what was crafted (see :func:`_craft_totals`), which is the sound side for the
    audit's lower bound on what the cells produced."""
    prod: dict[str, float] = {}
    ing: dict[str, float] = {}
    recipes = spec.gd.recipes
    for st in steps:
        act, valid = st["action"], st.get("valid", True)
        if valid and act.startswith("craft(") and act[6:-1] in recipes:
            p, g = _craft_totals(spec, act[6:-1])
            for it, amt in p.items():
                prod[it] = prod.get(it, 0.0) + amt
            for it, amt in g.items():
                ing[it] = ing.get(it, 0.0) + amt
        elif valid and act.startswith("mine(") and act[5:-1] in MINE_TARGETS:
            it = act[5:-1]
            prod[it] = prod.get(it, 0.0) + float(spec.mine_yield[MINE_TARGETS.index(it)])
    return prod, ing


def _codec_of(spec: MacroSpec) -> MacroCodec:
    return spec.__dict__.get("_flow_codec") or spec.__dict__.setdefault("_flow_codec", MacroCodec(spec))


def hand_net(spec: MacroSpec, steps: list[dict], stocks_before: list[dict]) -> dict[str, float]:
    """EXACT net change of the stock that the valid hand crafts in ``steps`` and their MINE yields made: per craft the planner's own
    answer on the stock the character held when it queued the craft (``MacroCodec.hand_plan``: the inventory is used first, only what
    is missing is crafted), ``products + surplus intermediates - what left the stock``.  ``stocks_before[k]`` is the stock before
    ``steps[k]``: the ``after["stock"]`` of the step before it (``Trace.start`` for the first), so the figure is exact up to the timing
    of the snapshots (machines and the daemon add to the stock between two decisions, which the planner then does not see).  An
    intermediate that came out of the stock nets to zero; one that was crafted and used nets to zero as well, and only its surplus
    (the 4th copper cable of two crafts) is left."""
    net: dict[str, float] = {}
    recipes = spec.gd.recipes
    crafts: list[tuple[str, dict]] = []
    for st, before in zip(steps, stocks_before):
        act, valid = st["action"], st.get("valid", True)
        if valid and act.startswith("craft(") and act[6:-1] in recipes:
            crafts.append((act[6:-1], before))
        elif valid and act.startswith("mine(") and act[5:-1] in MINE_TARGETS:
            it = act[5:-1]
            net[it] = net.get(it, 0.0) + float(spec.mine_yield[MINE_TARGETS.index(it)])
    planned = [(r, b) for r, b in crafts if r in spec.hand]
    for r, _ in crafts:
        if r not in spec.hand:  # not a hand recipe of the spec: the recipe alone
            rec = recipes[r]
            for it, amt in rec.products.items():
                net[it] = net.get(it, 0.0) + amt
            for it, amt in rec.ingredients.items():
                net[it] = net.get(it, 0.0) - amt
    if planned:
        codec = _codec_of(spec)
        stock = torch.tensor([[float(b.get(it, 0.0)) for it in spec.items] for _, b in planned])
        h = torch.tensor([spec.hand.index(r) for r, _ in planned])
        ok = torch.ones(len(planned), spec.n_hand, dtype=torch.bool)
        _, consume, extra, _ = codec.hand_plan(stock, codec.hand_in[h].unsqueeze(1), ok)
        tot = (codec.hand_out[h] + extra[:, 0] - consume[:, 0]).sum(0).numpy()
        for i, it in enumerate(spec.items):
            if abs(tot[i]) > 1e-6:
                net[it] = net.get(it, 0.0) + round(float(tot[i]), 4)
    return net


def hand_and_mined(spec: MacroSpec, steps: list[dict]) -> dict[str, float]:
    """Items the character made or mined in ``steps`` (decisions of a trace: ``{"action": ..., "valid": ...}``): the products of its
    valid hand crafts, intermediates included (:func:`hand_flows`), and the yield of its MINE actions, gross (no machine made them,
    but the game's production statistics count them)."""
    return hand_flows(spec, steps)[0]


def free_supply(spec: MacroSpec, steps: list[dict], a0: dict, a1: dict, window_s: float,
                stocks_before: list[dict] | None = None) -> dict[str, float]:
    """Items per game second the machines did not make but could use, over one window (snapshots ``a0`` at its start and ``a1`` at
    its end, the decisions ``steps`` taken inside it): per item what left the stock (signed), plus the products of the window's hand
    crafts NET of their ingredients (the plates a hand craft takes out of the stock are in the drawdown but are not supply for the
    machines, so they are subtracted), plus the yield of its MINE actions; negative totals count as zero.  The one implementation
    behind LOGI-EVAL's ``factory_eta``.

    With ``stocks_before`` (the stock before each of ``steps``: the trace carries it in every snapshot) the hand crafts are the planner's
    exact net on the stock the character really held (:func:`hand_net`): an intermediate taken from the stock is not supply, and
    neither is one that was crafted and used.  Without it the crafts are counted stock-free (:func:`hand_flows`, an upper bound on the
    intermediates)."""
    sig = {it: a0["stock"].get(it, 0.0) - a1["stock"].get(it, 0.0) for it in spec.items}
    if stocks_before is not None:
        for it, v in hand_net(spec, steps, stocks_before).items():
            sig[it] = sig.get(it, 0.0) + v
        return {it: max(0.0, v) / window_s for it, v in sig.items()}
    prod, ing = hand_flows(spec, steps)
    for it, v in prod.items():
        sig[it] = sig.get(it, 0.0) + v
    for it, v in ing.items():
        sig[it] = sig.get(it, 0.0) - v
    return {it: max(0.0, v) / window_s for it, v in sig.items()}
