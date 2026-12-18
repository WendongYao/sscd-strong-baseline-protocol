"""Per-epoch changed-class test IoU from an official SemiCD-VL / UniMatch debug.log -> last, best, best epoch."""
import re, sys, json
ious = [float(m.group(1)) for m in re.finditer(r"IoU \(Unchanged/Changed\): [0-9.]+/([0-9.]+)", open(sys.argv[1], errors="ignore").read())]
print(json.dumps({"n_evals": len(ious), "last": ious[-1] if ious else None, "best": max(ious) if ious else None,
                  "best_epoch": (ious.index(max(ious)) if ious else None), "all": ious}))
