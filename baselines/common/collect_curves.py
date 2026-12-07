"""Merge results/baselines/curve_<method>_<step>/summary.json into baselines/results/curves.json
({method: [{step, AL, AL_ci, ms_draft, ms_round}, ...]})."""
import glob, json, os, re
R = os.path.join(os.environ.get("SCD_RESULTS", "/work/zp70/sigma_cd/results"), "baselines")
out = {}
for f in glob.glob(os.path.join(R, "curve_*", "summary.json")):
    m = re.match(r"curve_(.+)_(\d+)$", os.path.basename(os.path.dirname(f)))
    (name, r), = json.load(open(f))["methods"].items()
    out.setdefault(m.group(1), []).append({"step": int(m.group(2)), "AL": r["AL"], "AL_ci": r["AL_ci"],
                                           "ms_draft": r["ms_draft"], "ms_round": r["ms_round"]})
for v in out.values():
    v.sort(key=lambda x: x["step"])
dst = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "curves.json")
json.dump(out, open(dst, "w"), indent=1)
for k, v in sorted(out.items()):
    print(k, " ".join(f"{x['step'] // 1000}k:{x['AL']:.2f}" for x in v))
