#!/usr/bin/env python3
"""Look things up in the machine-readable Factorio Lua API that ships with the game.

The game bundles an offline copy of https://lua-api.factorio.com/latest/ in
``<factorio>/doc-html`` including ``runtime-api.json`` (classes, events, concepts,
defines) and ``prototype-api.json``.  This tool answers "what exactly is the signature
of X in *this* game version" without guessing.

    tools/apidoc.py LuaSurface                 # list members of a class
    tools/apidoc.py LuaSurface.create_entity   # full signature + description
    tools/apidoc.py LuaEntity launch           # members of LuaEntity matching "launch"
    tools/apidoc.py -e on_rocket_launched      # an event and its payload
    tools/apidoc.py -c MapGenSettings          # a concept (table/union type)
    tools/apidoc.py -d inventory               # a defines table (prefix match on path)
    tools/apidoc.py -s "ticks_to_run"          # full-text search over names+descriptions
    tools/apidoc.py -p RecipePrototype         # a prototype (data stage) type
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from factorio_rl import paths  # noqa: E402


@lru_cache(maxsize=None)
def load(kind: str = "runtime") -> dict:
    return json.loads((paths.api_docs_dir() / f"{kind}-api.json").read_text())


def fmt_type(t) -> str:
    if t is None:
        return "nil"
    if isinstance(t, str):
        return t
    ct = t.get("complex_type")
    if ct == "array":
        return f"array[{fmt_type(t['value'])}]"
    if ct == "dictionary" or ct == "LuaCustomTable":
        return f"dict[{fmt_type(t['key'])} -> {fmt_type(t['value'])}]"
    if ct == "union":
        return " | ".join(fmt_type(o) for o in t["options"])
    if ct == "literal":
        return repr(t["value"])
    if ct == "type":
        return fmt_type(t["value"])
    if ct == "LuaLazyLoadedValue":
        return f"LuaLazyLoadedValue<{fmt_type(t['value'])}>"
    if ct == "LuaStruct":
        return "struct{" + ", ".join(f"{a['name']}: {fmt_type(a.get('type') or a.get('read_type'))}" for a in t.get("attributes", [])) + "}"
    if ct == "table" or ct == "tuple":
        ps = ", ".join(f"{p['name']}{'?' if p.get('optional') else ''}: {fmt_type(p['type'])}" for p in t.get("parameters", []))
        return ("table{" if ct == "table" else "tuple{") + ps + "}"
    if ct == "function":
        return "function(" + ", ".join(fmt_type(p) for p in t.get("parameters", [])) + ")"
    if ct == "builtin":
        return "builtin"
    if ct == "struct":
        return "struct"
    return json.dumps(t)[:200]


def clean(desc: str, width: int = 100000) -> str:
    return re.sub(r"\s+\n", "\n", (desc or "").strip())[:width]


def show_method(cls: str, m: dict) -> None:
    fmt = m.get("format", {})
    params = sorted(m.get("parameters", []), key=lambda p: p.get("order", 0))
    ps = ", ".join(f"{p['name']}{'?' if p.get('optional') else ''}: {fmt_type(p['type'])}" for p in params)
    if fmt.get("takes_table"):
        ps = "{" + ps + "}"
    rets = ", ".join(fmt_type(r["type"]) + ("?" if r.get("optional") else "") for r in m.get("return_values", []))
    print(f"\n{cls}.{m['name']}({ps})" + (f" -> {rets}" if rets else ""))
    if m.get("description"):
        print("  " + clean(m["description"]).replace("\n", "\n  "))
    for p in params:
        if p.get("description"):
            print(f"    - {p['name']}: {clean(p['description'])}")
    for g in m.get("variant_parameter_groups", []) or []:
        gp = ", ".join(f"{p['name']}{'?' if p.get('optional') else ''}: {fmt_type(p['type'])}" for p in g.get("parameters", []))
        print(f"    [variant {g['name']}] {gp}")
    for r in m.get("return_values", []):
        if r.get("description"):
            print(f"    returns: {clean(r['description'])}")
    if m.get("raises"):
        print("    raises: " + ", ".join(f"{r['name']}({r.get('timeframe')})" for r in m["raises"]))
    for ex in m.get("examples", []) or []:
        print("    example:\n      " + ex.strip().replace("\n", "\n      "))


def show_attr(cls: str, a: dict) -> None:
    rt, wt = a.get("read_type"), a.get("write_type")
    rw = ("R" if rt is not None else "") + ("W" if wt is not None else "")
    typ = fmt_type(rt if rt is not None else wt)
    extra = f"  (write: {fmt_type(wt)})" if rt is not None and wt is not None and fmt_type(wt) != typ else ""
    print(f"\n{cls}.{a['name']} :: {typ}{'?' if a.get('optional') else ''} [{rw}]{extra}")
    if a.get("description"):
        print("  " + clean(a["description"]).replace("\n", "\n  "))
    if a.get("subclasses"):
        print(f"    only for: {', '.join(a['subclasses'])}")


def find_class(name: str) -> dict | None:
    for c in load()["classes"]:
        if c["name"].lower() == name.lower():
            return c
    return None


def members(cls: dict, with_parents: bool = True):
    seen = set()
    cur, chain = cls, []
    while cur is not None:
        chain.append(cur)
        parent = cur.get("parent")
        cur = find_class(parent) if (with_parents and parent) else None
    for c in chain:
        for m in c.get("methods", []):
            if m["name"] not in seen:
                seen.add(m["name"])
                yield c["name"], "method", m
        for a in c.get("attributes", []):
            if a["name"] not in seen:
                seen.add(a["name"])
                yield c["name"], "attr", a
        for op in c.get("operators", []):
            pass


def cmd_class(spec: str, pattern: str | None) -> int:
    cname, _, member = spec.partition(".")
    cls = find_class(cname)
    if cls is None:
        cands = [c["name"] for c in load()["classes"] if cname.lower() in c["name"].lower()]
        print(f"no class {cname!r}; similar: {cands}")
        return 1
    if member:
        hits = [(o, k, m) for o, k, m in members(cls) if m["name"] == member]
        if not hits:
            hits = [(o, k, m) for o, k, m in members(cls) if member.lower() in m["name"].lower()]
        if not hits:
            print(f"{cname} has no member matching {member!r}")
            return 1
        for owner, kind, m in hits:
            (show_method if kind == "method" else show_attr)(owner, m)
        return 0
    print(f"class {cls['name']}" + (f" : {cls['parent']}" if cls.get("parent") else ""))
    print("  " + clean(cls.get("description", "")).replace("\n", "\n  "))
    rows = []
    for owner, kind, m in members(cls):
        if pattern and pattern.lower() not in m["name"].lower() and pattern.lower() not in (m.get("description") or "").lower():
            continue
        if kind == "method":
            params = sorted(m.get("parameters", []), key=lambda p: p.get("order", 0))
            ps = ", ".join(p["name"] + ("?" if p.get("optional") else "") for p in params)
            if m.get("format", {}).get("takes_table"):
                ps = "{" + ps + "}"
            rets = ", ".join(fmt_type(r["type"]) for r in m.get("return_values", []))
            sig = f"{m['name']}({ps})" + (f" -> {rets}" if rets else "")
        else:
            rt, wt = m.get("read_type"), m.get("write_type")
            rw = ("R" if rt is not None else "") + ("W" if wt is not None else "")
            sig = f"{m['name']} :: {fmt_type(rt if rt is not None else wt)} [{rw}]"
        first = clean(m.get("description", "")).split("\n")[0][:110]
        rows.append((kind, sig[:150], first, owner))
    for kind, sig, first, owner in sorted(rows):
        inh = "" if owner == cls["name"] else f"  <{owner}>"
        print(f"  {'M' if kind == 'method' else 'A'} {sig}{inh}\n      {first}")
    return 0


def cmd_event(name: str) -> int:
    evs = [e for e in load()["events"] if name.lower() in e["name"].lower()]
    exact = [e for e in evs if e["name"] == name]
    for e in exact or evs:
        print(f"\nevent {e['name']}")
        print("  " + clean(e.get("description", "")).replace("\n", "\n  "))
        for d in e.get("data", []):
            print(f"    {d['name']}{'?' if d.get('optional') else ''}: {fmt_type(d['type'])} - {clean(d.get('description', ''))}")
        if e.get("filter"):
            print(f"    filter: {e['filter']}")
    return 0 if evs else 1


def cmd_concept(name: str) -> int:
    cs = [c for c in load()["concepts"] if name.lower() in c["name"].lower()]
    exact = [c for c in cs if c["name"].lower() == name.lower()]
    for c in exact or cs[:8]:
        print(f"\nconcept {c['name']} :: {fmt_type(c.get('type'))}")
        print("  " + clean(c.get("description", "")).replace("\n", "\n  "))
        t = c.get("type")
        if isinstance(t, dict):
            for p in sorted(t.get("parameters", []) or [], key=lambda p: p.get("order", 0)):
                print(f"    {p['name']}{'?' if p.get('optional') else ''}: {fmt_type(p['type'])} - {clean(p.get('description', ''))}")
            for g in t.get("variant_parameter_groups", []) or []:
                gp = ", ".join(f"{p['name']}{'?' if p.get('optional') else ''}: {fmt_type(p['type'])}" for p in g.get("parameters", []))
                print(f"    [variant {g['name']}] {gp}")
            for o in (t.get("options") or []) if t.get("complex_type") == "union" else []:
                if isinstance(o, dict) and o.get("description"):
                    print(f"    option {fmt_type(o)}: {clean(o['description'])}")
    if not cs:
        print(f"no concept matching {name!r}")
    return 0 if cs else 1


def cmd_defines(prefix: str) -> int:
    found = False

    def walk(node, path):
        nonlocal found
        full = ".".join(path)
        if prefix.lower() in full.lower():
            if node.get("values"):
                found = True
                print(f"\ndefines.{full}: {clean(node.get('description', ''))}")
                for v in node["values"]:
                    print(f"    {v['name']}" + (f"  -- {clean(v.get('description', ''))}" if v.get("description") else ""))
        for sub in node.get("subkeys", []) or []:
            walk(sub, path + [sub["name"]])

    for d in load()["defines"]:
        walk(d, [d["name"]])
    if not found:
        print(f"no defines matching {prefix!r}")
    return 0 if found else 1


def cmd_search(text: str, limit: int = 60) -> int:
    t = text.lower()
    n = 0
    api = load()
    for c in api["classes"]:
        for kind in ("methods", "attributes"):
            for m in c.get(kind, []):
                if t in m["name"].lower() or t in (m.get("description") or "").lower():
                    print(f"{c['name']}.{m['name']}  [{kind[:-1]}]  {clean(m.get('description', '')).splitlines()[0][:100] if m.get('description') else ''}")
                    n += 1
                    if n >= limit:
                        print("... (truncated)")
                        return 0
    for e in api["events"]:
        if t in e["name"].lower() or t in (e.get("description") or "").lower():
            print(f"event {e['name']}")
    for c in api["concepts"]:
        if t in c["name"].lower():
            print(f"concept {c['name']}")
    return 0


def cmd_prototype(name: str) -> int:
    api = load("prototype")
    hits = [p for p in api["prototypes"] if name.lower() == p["name"].lower()] or [
        p for p in api["types"] if name.lower() == p["name"].lower()
    ]
    if not hits:
        cands = [p["name"] for p in api["prototypes"] + api["types"] if name.lower() in p["name"].lower()]
        print(f"no prototype/type {name!r}; similar: {cands[:40]}")
        return 1
    for p in hits:
        print(f"{p['name']}" + (f" : {p['parent']}" if p.get("parent") else "") + (f"   (type name: {p['typename']!r})" if p.get("typename") else ""))
        print("  " + clean(p.get("description", "")).replace("\n", "\n  "))
        for prop in p.get("properties", []) or []:
            d = clean(prop.get("description", "")).split("\n")[0][:110]
            default = prop.get("default")
            dflt = f" = {default if isinstance(default, str) else fmt_type(default)}" if default is not None else ""
            print(f"    {prop['name']}{'?' if prop.get('optional') else ''}: {fmt_type(prop['type'])}{dflt}\n        {d}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("pattern", nargs="?")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("-e", "--event", action="store_true")
    g.add_argument("-c", "--concept", action="store_true")
    g.add_argument("-d", "--defines", action="store_true")
    g.add_argument("-s", "--search", action="store_true")
    g.add_argument("-p", "--prototype", action="store_true")
    a = ap.parse_args()
    if a.event:
        return cmd_event(a.name)
    if a.concept:
        return cmd_concept(a.name)
    if a.defines:
        return cmd_defines(a.name)
    if a.search:
        return cmd_search(a.name)
    if a.prototype:
        return cmd_prototype(a.name)
    return cmd_class(a.name, a.pattern)


if __name__ == "__main__":
    sys.exit(main())
