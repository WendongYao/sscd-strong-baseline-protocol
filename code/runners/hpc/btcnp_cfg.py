"""PLAN_CN.md 2026-12-10 11:50: writes the BTC config for one run, exactly as mkcfg_semi(ds, iters, backbone='r50np') of the Colab
queue r50np_5 (colabcli/job_r50np_5.py), with data_path = the node-local copy. LENGTH I<n>: Colab epoch rule for n iterations;
E<n>: n epochs (BTC full-data recipe, as whu_full.sh / levir_np_full.sh). Prints: config path, epochs, iterations per epoch, state_every.
Usage: btcnp_cfg.py <btc_dir> <dataset> <length> <data_path>"""
import os, re, sys
btc, ds, length, out = sys.argv[1:5]
n = len(os.listdir(f'{out}/{ds}/train/A'))
ipe_ceil, ipe = (n + 31) // 32, n // 32
if length.startswith('I'):
    iters = int(length[1:]); ep = (iters + ipe_ceil - 1) // ipe_ceil
elif length.startswith('E'):
    ep = int(length[1:])
else:
    raise SystemExit(f'bad length {length}')
k = max(1, 600 // ipe)
t = open(f'{btc}/configs/exp/BTC-T.yaml').read()
t = re.sub(r'^([ \t]*dataset:[ \t]*).*$', lambda m: f'{m.group(1)}"{ds}"\n  use_hf: False\n  data_path: "{out}"', t, count=1, flags=re.M)
t = re.sub(r'^([ \t]*epochs:[ \t]*)\d+', lambda m: f'{m.group(1)}{ep}', t, count=1, flags=re.M)
t = re.sub(r'^(vis_path:[ \t]*)True', lambda m: f'{m.group(1)}False', t, count=1, flags=re.M)
t = re.sub(r'^config_tag:[ \t]*BTC-T', 'config_tag: BTC-R50NP', t, count=1, flags=re.M)
t = re.sub(r'^([ \t]*model_name:[ \t]*).*$', lambda m: f'{m.group(1)}microsoft/resnet-50', t, count=1, flags=re.M)
t, nsub = re.subn(r'^([ \t]*pretrained:[ \t]*)True', lambda m: f'{m.group(1)}False', t, flags=re.M)
assert nsub == 1 and 'microsoft/resnet-50' in t and 'config_tag: BTC-R50NP' in t and 'pretrained: False' in t
assert f'data_path: "{out}"' in t and f'"{ds}"' in t
cfg = f'configs/exp/semi2_r50np_{ds.replace("/", "_")}_{length}.yaml'
open(f'{btc}/{cfg}', 'w').write(t)
print(cfg, ep, ipe, k)
