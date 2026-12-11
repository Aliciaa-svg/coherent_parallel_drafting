# Modified from Floodgates (https://github.com/MisakiTaro0414/floodgates), licensed under the Apache License 2.0.
import os, sys; sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import gzip, hashlib, json, time
import torch
from floodgates.paths import MODELS_DIR, trace
from floodgates.paths import model_dir as paths_model_dir
from floodgates.models.raven_min import RavenMin
from floodgates.drafters.drafter_raven import RavenSelfDrafter
from floodgates.engines.raven_engine_sample import RavenSampleEngine
from transformers import PreTrainedTokenizerFast

MODELS = {"rl32": "Recurrent-Llama-3.2-train-recurrence-32", "tl32": "Recurrent-TinyLlama-3T-train-recurrence-32",
          "olmo32": "Recurrent-OLMo-2-0425-train-recurrence-32", "huginn": "huginn-0125"}
SHORT = {v: k for k, v in MODELS.items()}
CODE_STOPS = "<|endoftext|>;;<|endofmask|>;;</s>;;\nif __name__;;\ndef main(;;\nprint(;;\n# Test;;\nassert ;;\n```"
TASKS = {"gsm8k": (512, "Q:;;</s>;;<|im_end|>"), "math500": (2048, "Problem:"), "humaneval": (1024, CODE_STOPS),
         "mbpp": (1024, CODE_STOPS), "bbh": (1024, "</s>;;Q;;\n\n")}


def model_dir(x):
    return os.path.join(MODELS_DIR, MODELS[x]) if x in MODELS else paths_model_dir(x.rstrip("/"))


def read_trace(path):
    f = gzip.open(path, "rt") if path.endswith(".gz") else open(path)
    with f:
        return [json.loads(l) for l in f if l.strip()]


spec = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 1
TASK = os.environ.get("TASK", "gsm8k"); TMAX_NEW, TSTOPS = TASKS[TASK]
TEMP = float(os.environ.get("TEMP", 1.0)); TOP_P = float(os.environ.get("TOP_P", 0.7)); Q_TOPP = os.environ.get("Q_TOPP", "1") == "1"
SEED = int(os.environ.get("SEED", 1000)); BUCKET = int(os.environ.get("BUCKET", 256)); K_CAND = int(os.environ.get("TOPP_CAND", 4096))
OUT = os.environ.get("OUT", "results")
kind, c, target = spec.split(":", 2)
assert kind in ("wave", "hybrid"), f"spec must be wave:J,k,gamma:<model> or hybrid:J,k,gamma:<drafter dir>, got {spec}"
v = [int(x) for x in c.split(",")]
cfg = c.replace(",", "-")
das = {"mode": "wave", "J": v[0], "k": v[1], "gamma": v[2], "q": os.environ.get("DAS_Q", "sample")}
assert das["q"] in ("sample", "frozen"), "DAS_Q: sample (independent resampling) | frozen (CPD)"
run_dr, a = None, None
if kind == "wave":
    method = "daswave"; model = model_dir(target)
else:
    method = "floodgates"; run_dr = target.rstrip("/")
    a = json.load(open(os.path.join(run_dr, "args.json"))); model = model_dir(a["model"])
    cfg += f"-{os.path.basename(run_dr)}"
    das["init"] = "drafter"
    if os.environ.get("WAVE_CARRY", "1") == "1":
        das["carry"] = True
suffix = f"_q{das['q']}" + ("-full" if das["q"] == "sample" and not Q_TOPP else "")
if method == "floodgates":
    suffix += "_carry" if das.get("carry") else "_restart"
qt = Q_TOPP
VERIFY = os.environ.get("VERIFY", "token")
assert VERIFY in ("token", "bv"), "VERIFY: token | bv (block verification)"
if VERIFY == "bv":
    das["verify"] = "bv"; suffix += "_bv"
MS = SHORT.get(os.path.basename(model.rstrip("/")), os.path.basename(model.rstrip("/")))
TR = os.environ.get("TRACE", trace(model, TASK))
rows = read_trace(TR)
N = int(os.environ.get("N_PROBLEMS", len(rows)))
rows = rows[:N]
MAX_NEW = int(os.environ.get("MAX_NEW", 1024 if (MS == "tl32" and TASK == "math500") else TMAX_NEW))
if MS == "tl32":
    assert max(len(r["input"]) for r in rows) + MAX_NEW <= 2048, f"TinyLlama {TASK}: prompt + {MAX_NEW} new tokens exceed its 2048 context"
gidx = list(range(len(rows)))
SHARD = os.environ.get("SHARD")
if SHARD:
    sk, sn = (int(x) for x in SHARD.split("/"))
    rows, gidx = rows[sk::sn], gidx[sk::sn]
TAG = os.environ.get("EVAL_TAG", f"_sh{sk}of{sn}" if SHARD else "")
suffix += (f"_cand{K_CAND}" if K_CAND != 4096 else "") + (f"_seed{SEED}" if SEED != 1000 else "")
label = f"{method}_{cfg}_{MS}_{TASK}_T{TEMP}_p{TOP_P}{TAG}{suffix}"
MODE = os.environ.get("BENCH_MODE", "both")
assert MODE in ("both", "plain", "spec"), MODE
if MODE == "plain":
    label = f"plain_{MS}_{TASK}_T{TEMP}_p{TOP_P}{TAG}" + (f"_seed{SEED}" if SEED != 1000 else "")
elif MODE == "spec":
    label += "_speconly"
os.makedirs(OUT, exist_ok=True); base = os.path.join(OUT, label)

m = RavenMin(model)
dr = None
if run_dr is not None:
    dr = RavenSelfDrafter(m, k=a["k"], rank=a["rank"], shift=a.get("shift", False), feedback=a.get("feedback", False), iters=a.get("iters", 1),
                          carry=a.get("carry", False), causal=a.get("causal", False))
    missing, unexpected = dr.load_state_dict(torch.load(os.path.join(run_dr, "drafter.pt")), strict=False)
    assert not unexpected and all(x.startswith("m.") or x == "draft_emb" for x in missing), (unexpected, [x for x in missing if not x.startswith("m.")])
    dr.eval().requires_grad_(False)
K = das["gamma"]
tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(model, "tokenizer.json"))
tc = json.load(open(os.path.join(model, "tokenizer_config.json")))
eos_tok = tc.get("eos_token"); eos_tok = eos_tok["content"] if isinstance(eos_tok, dict) else eos_tok
eos = tok.convert_tokens_to_ids(eos_tok) if eos_tok else None
STOPS = [x for x in os.environ.get("STOP_STRS", TSTOPS).split(os.environ.get("STOP_SEP", ";;")) if x]
LB = max(12, max(len(tok(x, add_special_tokens=False)["input_ids"]) for x in STOPS) + K + 2)
stop = lambda out: any(x in tok.decode(out[-LB:]) for x in STOPS) or (eos is not None and eos in out[-K - 1:])


def end_reason(out):
    if any(x in tok.decode(out) for x in STOPS):
        return "stop"
    if eos is not None and eos in out:
        return "eos"
    return "max" if len(out) >= MAX_NEW else "other"


max_len = max(len(r["input"]) for r in rows) + MAX_NEW + K + 2
tmax = min(4096, BUCKET * (max_len // BUCKET + 1))
eng = RavenSampleEngine(m, dr, n_rounds=n, temp=TEMP, top_p=TOP_P, q_topp=Q_TOPP, tmax=tmax, bucket=BUCKET,
                        graphs=os.environ.get("GRAPHS", "1") == "1", das=das)
print(f"{label}: spec {spec} task {TASK} N {len(rows)} (idx {gidx[0]}..{gidx[-1]}) MAX_NEW {MAX_NEW} stops {STOPS} "
      f"T {TEMP} top-p {TOP_P} q_mode {eng.q_mode} drafts/cycle {eng.nd} das {das} trace {TR}", flush=True)
t = time.time(); eng.warmup(max_len); print(f"graphs captured in {time.time() - t:.0f}s (tmax {tmax})", flush=True)
torch.cuda.manual_seed(0)
eng.generate_plain(rows[0]["input"], 32, stop); eng.generate_spec(rows[0]["input"], 32, stop)
eng.uncov.zero_()
recs = []; t_start = time.time()
for i, (g, r) in enumerate(zip(gidx, rows)):
    rec = {"idx": g, "seed": SEED + g}
    if MODE != "spec":
        torch.cuda.manual_seed(SEED + g)
        o_p, dt_p = eng.generate_plain(r["input"], MAX_NEW, stop)
        rec.update({"plain": o_p, "dt_plain": dt_p, "end_plain": end_reason(o_p)})
    if MODE != "plain":
        torch.cuda.manual_seed(SEED + g)
        o_s, tau, dt_s = eng.generate_spec(r["input"], MAX_NEW, stop)
        rec.update({"spec": o_s, "tau": tau, "dt_spec": dt_s, "end_spec": end_reason(o_s)})
    recs.append(rec)
    if (i + 1) % 10 == 0 or i + 1 == len(rows):
        msg = f"{i + 1}/{len(rows)}"
        if MODE != "spec":
            P = sum(len(x["plain"]) - 1 for x in recs) / sum(x["dt_plain"] for x in recs)
            msg += f"  plain {P:.1f} tok/s"
        if MODE != "plain":
            S_ = sum(len(x["spec"]) - 1 for x in recs) / sum(x["dt_spec"] for x in recs)
            ts = [t_ for x in recs for t_ in x["tau"]]
            msg += f"  spec {S_:.1f} tok/s  tau {sum(ts) / len(ts):.2f}"
        if MODE == "both":
            msg += f"  speedup {S_ / P:.2f}"
        print(msg + f"  ({time.time() - t_start:.0f}s)", flush=True)


def agg(sel_p, sel_s):
    rp = [x for x in recs if "plain" in x and sel_p(x)]; rs = [x for x in recs if "spec" in x and sel_s(x)]
    tp = sum(x["dt_plain"] for x in rp); ts = sum(x["dt_spec"] for x in rs)
    np_ = sum(len(x["plain"]) - 1 for x in rp); ns = sum(len(x["spec"]) - 1 for x in rs)
    taus = [t_ for x in rs for t_ in x["tau"]]
    pt = np_ / tp if tp else None; st = ns / ts if ts else None
    return {"n_plain": len(rp), "n_spec": len(rs), "plain_tok_s": pt, "spec_tok_s": st, "speedup": st / pt if pt and st else None,
            "tau": sum(taus) / len(taus) if taus else None, "cycles": len(taus), "plain_tokens": np_, "spec_tokens": ns,
            "plain_seconds": tp, "spec_seconds": ts}


sha = lambda key: hashlib.sha1(json.dumps([x.get(key) for x in recs]).encode()).hexdigest()
res = {"label": label, "method": method, "cfg": cfg, "model": MS, "model_dir": model, "spec": spec, "drafter": run_dr, "task": TASK,
       "temp": TEMP, "top_p": TOP_P, "q_topp": qt, "q_mode": eng.q_mode, "das": das, "rounds": n,
       "all": agg(lambda x: True, lambda x: True),
       "ends_plain": {k: sum(x.get("end_plain") == k for x in recs) for k in ("stop", "eos", "max", "other")},
       "ends_spec": {k: sum(x.get("end_spec") == k for x in recs) for k in ("stop", "eos", "max", "other")},
       "plain_outputs_sha1": sha("plain"), "spec_outputs_sha1": sha("spec"),
       "topp_cand": eng.k_cand, "uncovered_rows": dict(zip(("plain_and_prefill", "verify_target", "proposal"), eng.uncov.tolist())),
       "bench_mode": MODE, "n": len(recs), "idx": gidx, "shard": SHARD, "seed": SEED,
       "drafts_per_cycle": eng.nd, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
       "bucket": BUCKET, "tmax": tmax, "max_new": MAX_NEW, "stops": STOPS, "trace": TR, "wall_seconds": time.time() - t_start}
res.update({k: res["all"][k] for k in ("plain_tok_s", "spec_tok_s", "speedup", "tau", "cycles")})
print(json.dumps({k: v for k, v in res.items() if k != "idx"}), flush=True)
json.dump(res, open(base + ".json", "w"), indent=1)
with open(base + "_outputs.jsonl", "w") as f:
    for x in recs:
        f.write(json.dumps(x) + "\n")
print(f"wrote {base}.json", flush=True)
