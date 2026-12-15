# Modified from Floodgates (https://github.com/MisakiTaro0414/floodgates), licensed under the Apache License 2.0.
import argparse
import glob
import json
import math
import os
import re

from transformers import PreTrainedTokenizerFast

TASK_ORDER = ["gsm8k", "math500", "humaneval", "mbpp", "bbh"]
METHOD_ORDER = ["DAS-Wave", "DAS-Wave w. CPD", "DAS-Wave w. CPD (block verification)",
                "Floodgates", "Floodgates w. CPD", "Floodgates w. CPD (block verification)"]
_tok = {}


def tokenizer(model_dir):
    if model_dir not in _tok:
        tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(model_dir, "tokenizer.json"))
        tc = json.load(open(os.path.join(model_dir, "tokenizer_config.json")))
        e = tc.get("eos_token"); e = e["content"] if isinstance(e, dict) else e
        _tok[model_dir] = (tok, tok.convert_tokens_to_ids(e) if e else None)
    return _tok[model_dir]


def cut_len(tok, eos, out, stops, cap, LB=40):
    for L in range(1, len(out) + 1):
        if (eos is not None and out[L - 1] == eos) or any(x in tok.decode(out[max(0, L - LB):L]) for x in stops):
            return L
    return min(len(out), cap + 1)


def method_name(r):
    d = r["das"]
    name = "DAS-Wave" if r["method"] == "daswave" else "Floodgates"
    if d.get("q") == "frozen":
        name += " w. CPD"
        if d.get("verify") == "bv":
            name += " (block verification)"
    return name


def load(path):
    r = json.load(open(path))
    recs = {}
    for line in open(path[:-5] + "_outputs.jsonl"):
        x = json.loads(line)
        recs[x["idx"]] = x
    return r, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    args = ap.parse_args()
    files = []
    for p in args.results:
        files += sorted(glob.glob(os.path.join(p, "*.json"))) if os.path.isdir(p) else [p]
    groups = {}
    for f in files:
        if f.endswith("_outputs.jsonl"):
            continue
        r, recs = load(f)
        g = groups.setdefault(re.sub(r"_sh\d+of\d+", "", r["label"]), {"r": r, "recs": {}, "shards": set()})
        g["recs"].update(recs)
        g["shards"].add(r.get("shard"))
    runs = []
    for lab, g in sorted(groups.items()):
        n = int(g["r"]["shard"].split("/")[1]) if g["r"].get("shard") else 1
        if len(g["shards"]) != n:
            print(f"skipped {lab}: {len(g['shards'])} of {n} shards")
            continue
        runs.append((lab, g["r"], g["recs"]))
    key = lambda r: (r["model"], r["task"], r["temp"], r["top_p"], r["seed"])
    plain = {}
    for lab, r, recs in runs:
        if r["bench_mode"] in ("plain", "both"):
            plain.setdefault(key(r), {}).update({i: x for i, x in recs.items() if "plain" in x})
    table = {}
    for lab, r, recs in runs:
        if r["bench_mode"] == "plain":
            continue
        P = plain.get(key(r))
        if not P:
            print(f"skipped {lab}: no autoregressive run with the same model, task, sampling and seed")
            continue
        tok, eos = tokenizer(r["model_dir"])
        ids = sorted(set(recs) & set(P))
        st = ss = pt = ps = cyc = 0
        for i in ids:
            s = recs[i]["spec"]
            st += cut_len(tok, eos, s, r["stops"], r["max_new"]) - 1; ss += recs[i]["dt_spec"]; cyc += len(recs[i]["tau"])
            pt += len(P[i]["plain"]) - 1; ps += P[i]["dt_plain"]
        table[(r["model"], (r["temp"], r["top_p"], r["seed"]), r["task"], method_name(r))] = {
            "n": len(ids), "speedup": (st / ss) / (pt / ps), "tau": st / cyc, "tok_s": st / ss, "ar_tok_s": pt / ps}
    for model, setting in sorted({(k[0], k[1]) for k in table}):
        tasks = [t for t in TASK_ORDER if any(k[0] == model and k[1] == setting and k[2] == t for k in table)]
        print(f"\n{model}  T={setting[0]} top-p={setting[1]} seed={setting[2]}")
        print(f"{'method':42s}" + "".join(f"{t:>19s}" for t in tasks) + f"{'geo. mean':>12s}")
        for meth in METHOD_ORDER:
            cells, sps = [], []
            for t in tasks:
                c = table.get((model, setting, t, meth))
                if c is None:
                    cells.append(f"{'-':>19s}"); continue
                base = meth.split(" w. CPD")[0]
                b = table.get((model, setting, t, base)) if meth != base else None
                gain = f"{100 * (c['tok_s'] / b['tok_s'] - 1):+.0f}%" if b else ""
                cells.append(f"{c['speedup']:>7.2f}x{gain:>6s} {c['tau']:4.1f}")
                sps.append(c["speedup"])
            gm = math.exp(sum(map(math.log, sps)) / len(sps)) if sps and len(sps) == len(tasks) else None
            if sps:
                print(f"{meth:42s}" + "".join(cells) + (f"{gm:>11.2f}x" if gm else f"{'-':>12s}"))


if __name__ == "__main__":
    main()
