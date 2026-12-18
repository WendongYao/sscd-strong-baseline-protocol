"""Gate readout (PLAN_CN.md 2026-12-08 12:10). Validation-split IoU only (whu_semi5_pilot test folder = validation)."""
import csv, os
H = os.path.dirname(os.path.abspath(__file__))
r = {x["tag"]: x for x in csv.DictReader(open(os.path.join(H, "logs", "gate_results.csv")))}
iou = lambda t: float(r[t]["cIoU"]) * (100 if float(r[t]["cIoU"]) <= 1 else 1)
ref = iou("gate_r50_sup")
order = ["gate_dino_lr1e-4", "gate_dino_bb1e-5", "gate_dino_lr3e-5", "gate_dino_lr3e-4"]   # tie -> earlier in this list
for t in ["gate_r50_sup"] + order:
    print(f"{t:20s} val IoU {iou(t):6.2f}  precision {float(r[t]['Precision']):.3f}  recall {float(r[t]['Recall']):.3f}")
best = max(order, key=lambda t: (iou(t), -order.index(t)))
print(f"best DINOv2: {best} ({iou(best):.2f}); R50 reference {ref:.2f}")
print("GATE PASSED: run the 9 test-split runs with this setting" if iou(best) >= ref else "GATE NOT PASSED: stop; report as a limitation")
