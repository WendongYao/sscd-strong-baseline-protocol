"""Builds btc_semi_colab.ipynb from the cell sources below plus semi_train.py and build_data.py."""
import json
import sys
from pathlib import Path

here = Path(__file__).parent
semi_train = (here.parent / "semi_train.py").read_text()
unimatch_train = (here.parent.parent / "unimatch" / "unimatch_train.py").read_text()
build_data = (here / "build_data.py").read_text()

MD_INTRO = """# BTC 半监督实验(假设乙第二步)

**用法只有一个:菜单「代码执行程序 → 全部运行」。** 第一次、暂停之后、异常断开之后都一样,它会自己判断从哪里接着跑。

- 已跑完的训练记在 Drive 的 `btc_semi/results_<队列名>.csv` 里,再次运行会跳过。
- **暂停**:点正在运行的单元格左边的停止按钮(中断执行)。脚本会把当前训练的最近一次存档复制到 Drive,然后自动释放显卡(不再扣单元)。之后「全部运行」即从存档接着跑。
- **异常断开**(浏览器崩溃、运行时被回收):已完成的训练不丢;正在跑的那一次从头重跑(存档只放在运行时的本地磁盘上,每约 10 分钟一次,运行时还在就能接上)。
- 全部跑完后自动释放显卡。
- 每个新运行时要重新装环境和重建数据,约 10–15 分钟。
"""

C_CONFIG = r'''
# ---- 1. 配置与 Drive ----
QUEUE_NAME = "__QUEUE__"            # "val" = 验证集调参队列;"final" = 最终评测队列
RELEASE_WHEN_DONE = True      # 队列跑完后自动释放显卡
RELEASE_ON_PAUSE = True       # 手动中断(暂停)后保存状态并释放显卡

import json, os, re, shutil, subprocess, sys, time
from google.colab import drive
drive.mount('/content/drive')
DRIVE = '/content/drive/MyDrive/btc_semi'
os.makedirs(DRIVE + '/logs', exist_ok=True)
WORK = '/content/work'; BTC = WORK + '/BTC-change-detection'; RAW = WORK + '/semicd_raw'; OUT = WORK + '/semicd_btc'
VENV = '/content/venv'; PY = VENV + '/bin/python'; STATE = '/content/state'
os.makedirs(WORK, exist_ok=True); os.makedirs(STATE, exist_ok=True)
BTC_COMMIT = 'db41090f2f26b84b2bd803b517756a10f0805b2f'

def sh(cmd, **kw):
    print('$', cmd if isinstance(cmd, str) else ' '.join(cmd), flush=True)
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)

def set_status(state, **kw):
    d = {'state': state, 'queue': QUEUE_NAME, 'updated': time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), **kw}
    with open(DRIVE + '/status.json', 'w') as f: json.dump(d, f, ensure_ascii=False)

gpu = subprocess.run('nvidia-smi --query-gpu=name,memory.total --format=csv,noheader', shell=True, capture_output=True, text=True).stdout.strip()
print('GPU:', gpu or '没有 GPU —— 请在「代码执行程序 → 更改运行时类型」里选 A100')
assert gpu, 'no GPU runtime'
set_status('SETUP', gpu=gpu)
'''

C_ENV = r'''
# ---- 2. 环境(与本机 btc_env 相同的版本,装在独立的虚拟环境里)----
PKGS = ("torch==2.7.0+cu118 torchvision==0.22.0+cu118 lightning==2.6.6 torchmetrics==1.7.2 albumentations==2.0.8 albucore==0.0.24 "
        "transformers==4.48.3 tokenizers==0.21.4 safetensors==0.8.0 timm==1.0.31 jsonargparse==4.53.0 numpy==2.2.6 datasets==3.6.0 "
        "huggingface_hub==0.36.2 opencv-python-headless==5.1.0.95 pillow==12.3.0 pandas==2.3.3 scipy==1.15.3 einops==0.8.2 yacs==0.1.8 "
        "h5py==3.16.0 matplotlib==3.10.9 wandb==0.31.0 pyyaml==6.0.3 attrs")
if not os.path.exists(VENV + '/.ok'):
    t0 = time.time()
    sh(f'{sys.executable} -m pip -q install virtualenv')
    sh(f'{sys.executable} -m virtualenv -q {VENV}')
    sh(f'{VENV}/bin/pip -q install --extra-index-url https://download.pytorch.org/whl/cu118 {PKGS}')
    open(VENV + '/.ok', 'w').close()
    print(f'environment built in {time.time() - t0:.0f} s')
sh([PY, '-c', 'import sys, torch, lightning, albumentations, torchmetrics, transformers; '
              'print("python", sys.version.split()[0], "| torch", torch.__version__, "| lightning", lightning.__version__, "| albumentations", albumentations.__version__, '
              '"| torchmetrics", torchmetrics.__version__, "| transformers", transformers.__version__); '
              'assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'])
if not os.path.exists(BTC + '/train.py'):
    sh(f'git clone -q https://github.com/blaz-r/BTC-change-detection.git {BTC}')
sh(f'git -C {BTC} checkout -q {BTC_COMMIT} && git -C {BTC} rev-parse HEAD')
'''

C_DATA = r'''
# ---- 5. 数据:从原始 LEVIR-CD 重建 256 像素版和各标注比例的划分(与本机同一脚本)----
sh([PY, WORK + '/build_data.py', RAW, OUT])
'''

C_CHECKS = r'''
# ---- 6. 两项环境核对(只做一次,结果记在 Drive 的 checks.json)----
import csv, glob
CHECKS_FILE = DRIVE + '/checks.json'
checks = json.load(open(CHECKS_FILE)) if os.path.exists(CHECKS_FILE) else {}

def mkcfg_btc(src, dst, ds, data_path, epochs=None, val_freq=None):
    t = open(f'{BTC}/configs/exp/{src}').read()
    t = re.sub(r'^([ \t]*dataset:[ \t]*).*$', lambda m: f'{m.group(1)}"{ds}"\n  use_hf: False\n  data_path: "{data_path}"', t, count=1, flags=re.M)
    if epochs is not None: t = re.sub(r'^([ \t]*epochs:[ \t]*)\d+', lambda m: f'{m.group(1)}{epochs}', t, count=1, flags=re.M)
    if val_freq is not None: t = re.sub(r'^([ \t]*val_freq:[ \t]*)\d+', lambda m: f'{m.group(1)}{val_freq}', t, count=1, flags=re.M)
    t = re.sub(r'^(vis_path:[ \t]*)True', lambda m: f'{m.group(1)}False', t, count=1, flags=re.M)
    open(f'{BTC}/configs/exp/{dst}', 'w').write(t)
    return f'configs/exp/{dst}'

def run_btc(tag, args, logname):
    for old in glob.glob(f'{BTC}/results/*/*/{tag}_*'): shutil.rmtree(old)      # BTC refuses to reuse a results folder
    t0 = time.time()
    with open(f'{DRIVE}/logs/{logname}.log', 'w') as lf:
        subprocess.run([PY, 'train.py', *args, '--tag', tag], cwd=BTC, stdout=lf, stderr=subprocess.STDOUT, check=True)
    res = glob.glob(f'{BTC}/results/*/*/{tag}_*/*/res.csv')
    assert len(res) == 1, res
    row = list(csv.DictReader(open(res[0])))[-1]
    return {k: float(v) for k, v in row.items() if k in ('F1', 'Precision', 'Recall', 'cIoU')} | {'seconds': round(time.time() - t0)}

if 'anchor' not in checks:
    set_status('CHECK anchor')
    cfg = mkcfg_btc('BTC-B.yaml', 'colab_anchor_B.yaml', 'levir', OUT + '/full')
    checks['anchor'] = run_btc('colabanchor', ['--config', cfg, '--eval_only', '--ckpt_path', 'blaz-r/BTC-B_levir'], 'check_anchor')
    json.dump(checks, open(CHECKS_FILE, 'w'), indent=1)
a = checks['anchor']; print(f"核对一(作者 BTC-B 权重只评测,重建的测试集): cIoU {a['cIoU']:.4f}, F1 {a['F1']:.4f} —— 本机是 0.8453 / 0.9162")
assert abs(a['cIoU'] - 0.8453) < 0.0010, '核对一对不上:数据或环境与本机不一致,先排查,不要往下跑'

if 'sup_r5_s42' not in checks:
    set_status('CHECK sup_r5_s42')
    cfg = mkcfg_btc('BTC-T.yaml', 'colab_check_r5.yaml', 'levir_semi5', OUT, epochs=500, val_freq=100)
    checks['sup_r5_s42'] = run_btc('colabcheck_r5_s42', ['--config', cfg, '--seed', '42'], 'check_sup_r5_s42')
    json.dump(checks, open(CHECKS_FILE, 'w'), indent=1)
s = checks['sup_r5_s42']; d = 100 * (s['cIoU'] - 0.7921)
print(f"核对二(BTC-T 纯监督,5% 标注,种子 42,BTC 原脚本,测试集): cIoU {s['cIoU']:.4f}, 用时 {s['seconds']} 秒 —— 本机是 0.7921,相差 {d:+.2f} 个点")
assert abs(d) <= 1.0, '核对二相差超过 1 个点:先排查,不要往下跑'
'''

C_QUEUE = r'''
# ---- 7. 训练队列(可随时中断;再次「全部运行」即续跑)----
QUEUES = {
"val": """
# 验证集调参(5% 标注;levir_semi5_pilot 的 "test" 文件夹是验证集)。全部用种子 43,在同一台机器上相互比较。
# TAG DATASET SEED ITERATIONS LAMBDA_U TAU CUTMIX_P
val_sup_s43     levir_semi5_pilot 43 6000 0   0.95 0.5
val_fm_t95_s43  levir_semi5_pilot 43 6000 1.0 0.95 0.5
val_fm_nc_s43   levir_semi5_pilot 43 6000 1.0 0.95 0
val_fm_t99_s43  levir_semi5_pilot 43 6000 1.0 0.99 0.5
val_fm_l05_s43  levir_semi5_pilot 43 6000 0.5 0.95 0.5
val_fm_l20_s43  levir_semi5_pilot 43 6000 2.0 0.95 0.5
""",
"final": """
# 最终评测(2026-11-21 写定,见 PLAN_CN.md):LEVIR-CD 5/10/20/40% x 种子 42/43/44,测试集,最后一轮模型。
# 每个(种子, 比例)先跑纯监督(lambda_u 0),再跑半监督(lambda_u 1, tau 0.99, CutMix 0.5),同机同脚本配对。
# TAG DATASET SEED ITERATIONS LAMBDA_U TAU CUTMIX_P
fin_sup_r5_s42  levir_semi5 42 6000 0   0.99 0.5
fin_fm_r5_s42   levir_semi5 42 6000 1.0 0.99 0.5
fin_sup_r10_s42  levir_semi10 42 6000 0   0.99 0.5
fin_fm_r10_s42   levir_semi10 42 6000 1.0 0.99 0.5
fin_sup_r20_s42  levir_semi20 42 6000 0   0.99 0.5
fin_fm_r20_s42   levir_semi20 42 6000 1.0 0.99 0.5
fin_sup_r40_s42  levir_semi40 42 6000 0   0.99 0.5
fin_fm_r40_s42   levir_semi40 42 6000 1.0 0.99 0.5
fin_sup_r5_s43  levir_semi5 43 6000 0   0.99 0.5
fin_fm_r5_s43   levir_semi5 43 6000 1.0 0.99 0.5
fin_sup_r10_s43  levir_semi10 43 6000 0   0.99 0.5
fin_fm_r10_s43   levir_semi10 43 6000 1.0 0.99 0.5
fin_sup_r20_s43  levir_semi20 43 6000 0   0.99 0.5
fin_fm_r20_s43   levir_semi20 43 6000 1.0 0.99 0.5
fin_sup_r40_s43  levir_semi40 43 6000 0   0.99 0.5
fin_fm_r40_s43   levir_semi40 43 6000 1.0 0.99 0.5
fin_sup_r5_s44  levir_semi5 44 6000 0   0.99 0.5
fin_fm_r5_s44   levir_semi5 44 6000 1.0 0.99 0.5
fin_sup_r10_s44  levir_semi10 44 6000 0   0.99 0.5
fin_fm_r10_s44   levir_semi10 44 6000 1.0 0.99 0.5
fin_sup_r20_s44  levir_semi20 44 6000 0   0.99 0.5
fin_fm_r20_s44   levir_semi20 44 6000 1.0 0.99 0.5
fin_sup_r40_s44  levir_semi40 44 6000 0   0.99 0.5
fin_fm_r40_s44   levir_semi40 44 6000 1.0 0.99 0.5
""",
"r50_40": """
# ResNet-50, 40% labels (2026-11-24, see PLAN_CN.md): per seed supervised, FixMatch (tau 0.99) and UniMatch (tau 0.95),
# same machine and same scripts; 6000 iterations (68 epochs), last-epoch model, TEST split, run once.
# TAG DATASET SEED ITERATIONS LAMBDA_U TAU CUTMIX_P SCRIPT BACKBONE
r50_sup_r40_s42  levir_semi40 42 6000 0   0.99 0.5 semi_train.py     r50
r50_fm_r40_s42   levir_semi40 42 6000 1.0 0.99 0.5 semi_train.py     r50
r50_um_r40_s42   levir_semi40 42 6000 1.0 0.95 0.5 unimatch_train.py r50
r50_sup_r40_s43  levir_semi40 43 6000 0   0.99 0.5 semi_train.py     r50
r50_fm_r40_s43   levir_semi40 43 6000 1.0 0.99 0.5 semi_train.py     r50
r50_um_r40_s43   levir_semi40 43 6000 1.0 0.95 0.5 unimatch_train.py r50
r50_sup_r40_s44  levir_semi40 44 6000 0   0.99 0.5 semi_train.py     r50
r50_fm_r40_s44   levir_semi40 44 6000 1.0 0.99 0.5 semi_train.py     r50
r50_um_r40_s44   levir_semi40 44 6000 1.0 0.95 0.5 unimatch_train.py r50
""",
}
RES = f'{DRIVE}/results_{QUEUE_NAME}.csv'

def done_tags():
    if not os.path.exists(RES): return set()
    return {l.split(',')[0] for l in open(RES).read().splitlines()[1:] if l.strip()}

def mkcfg_semi(ds, iters, backbone='swin'):
    n = len(os.listdir(f'{OUT}/{ds}/train/A'))
    ipe_ceil, ipe = (n + 31) // 32, n // 32
    ep = (iters + ipe_ceil - 1) // ipe_ceil          # same epoch rule as step 1 (500 / 261 / 134 / 68 for 6000 iterations)
    k = max(1, 600 // ipe)
    t = open(f'{BTC}/configs/exp/BTC-T.yaml').read()
    t = re.sub(r'^([ \t]*dataset:[ \t]*).*$', lambda m: f'{m.group(1)}"{ds}"\n  use_hf: False\n  data_path: "{OUT}"', t, count=1, flags=re.M)
    t = re.sub(r'^([ \t]*epochs:[ \t]*)\d+', lambda m: f'{m.group(1)}{ep}', t, count=1, flags=re.M)
    t = re.sub(r'^(vis_path:[ \t]*)True', lambda m: f'{m.group(1)}False', t, count=1, flags=re.M)
    if backbone == 'r50':
        t = re.sub(r'^config_tag:[ \t]*BTC-T', 'config_tag: BTC-R50', t, count=1, flags=re.M)
        t = re.sub(r'^([ \t]*model_name:[ \t]*).*$', lambda m: f'{m.group(1)}microsoft/resnet-50', t, count=1, flags=re.M)
        assert 'microsoft/resnet-50' in t and 'config_tag: BTC-R50' in t
    cfg = f'configs/exp/semi2_{backbone}_{ds}_{iters}.yaml'
    open(f'{BTC}/{cfg}', 'w').write(t)
    return cfg, ep, ipe, k

def save_pause_state(tag):
    src = f'{STATE}/{tag}'
    if not os.path.exists(f'{src}/state.ckpt'): return False
    dst = f'{DRIVE}/pause_state/{tag}'; os.makedirs(dst, exist_ok=True)
    for f in ('state.ckpt', 'resumes.txt', 'heartbeat.json'):
        if os.path.exists(f'{src}/{f}'): shutil.copyfile(f'{src}/{f}', f'{dst}/{f}')
    return True

def restore_pause_state(tag):
    src = f'{DRIVE}/pause_state/{tag}'
    if os.path.exists(f'{src}/state.ckpt') and not os.path.exists(f'{STATE}/{tag}/state.ckpt'):
        os.makedirs(f'{STATE}/{tag}', exist_ok=True)
        for f in os.listdir(src): shutil.copyfile(f'{src}/{f}', f'{STATE}/{tag}/{f}')
        print(f'restored the paused state of {tag} from Drive')
    if os.path.exists(src): shutil.rmtree(src)

def release():
    print('flushing Drive and releasing the GPU runtime ...', flush=True)
    try: drive.flush_and_unmount()
    except Exception as e: print('flush:', e)
    from google.colab import runtime
    runtime.unassign()

lines = [l.split() for l in QUEUES[QUEUE_NAME].splitlines() if l.strip() and not l.strip().startswith('#')]
print(f'queue {QUEUE_NAME}: {len(lines)} runs, {len(done_tags() & {l[0] for l in lines})} already done')
current, proc = None, None
try:
    for fields in lines:
        tag, ds, seed, iters, lam, tau, cut = fields[:7]
        script = fields[7] if len(fields) > 7 else 'semi_train.py'
        backbone = fields[8] if len(fields) > 8 else 'swin'
        if tag in done_tags(): print('skip', tag, '(done)'); continue
        current = tag
        restore_pause_state(tag)
        cfg, ep, ipe, k = mkcfg_semi(ds, int(iters), backbone)
        print(f"---- {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC {tag}: {ds}, seed {seed}, {ep} epochs x {ipe} iterations, lambda_u {lam}, tau {tau}, cutmix {cut}, {script}, {backbone}", flush=True)
        set_status('RUNNING', tag=tag)
        cmd = [PY, '-u', script, '--config', cfg, '--seed', seed, '--tag', tag, '--unl_root', f'{OUT}/full/levir/train',
               '--lambda_u', lam, '--tau', tau, '--cutmix_p', cut, '--state_dir', f'{STATE}/{tag}', '--state_every', str(k),
               '--log_every', '10', '--results_csv', RES]
        proc = subprocess.Popen(cmd, cwd=BTC, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        last = 0
        with open(f'{DRIVE}/logs/{tag}.log', 'a') as lf:
            for line in proc.stdout:
                lf.write(line)
                if line.startswith('[semi'):
                    print(line.rstrip(), flush=True)
                    if time.time() - last > 120:
                        lf.flush(); set_status('RUNNING', tag=tag, last=line.strip()[:160]); last = time.time()
        rc = proc.wait(); proc = None
        if rc != 0 or tag not in done_tags():
            set_status('FAIL', tag=tag, rc=rc)
            print(subprocess.run(f'tail -30 "{DRIVE}/logs/{tag}.log"', shell=True, capture_output=True, text=True).stdout)
            raise RuntimeError(f'{tag} failed with exit code {rc}; see {DRIVE}/logs/{tag}.log')
        current = None
    set_status('DONE')
    print('==== queue done ===='); print(open(RES).read())
    if RELEASE_WHEN_DONE: release()
except KeyboardInterrupt:
    if proc is not None:
        proc.terminate()
        try: proc.wait(timeout=30)
        except Exception: proc.kill()
    saved = save_pause_state(current) if current else False
    set_status('PAUSED', tag=current, state_saved=bool(saved))
    print(f'已暂停。{current} 的存档' + ('已复制到 Drive,下次「全部运行」会从存档接着跑。' if saved else '还没有产生(不到 10 分钟),下次从头跑这一次。'))
    if RELEASE_ON_PAUSE: release()
'''


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.strip("\n").splitlines(keepends=True)}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


cells = [
    md(MD_INTRO),
    code(C_CONFIG),
    code("import os; os.environ['MPLBACKEND'] = 'Agg'   # fix: Colab's inline matplotlib backend does not exist inside the virtual environment"),
    code(C_ENV),
    code("# ---- 3. 半监督训练脚本(与本机 semi2\\semi_train.py 相同)----\n%%writefile /content/work/BTC-change-detection/semi_train.py\n" + semi_train),
    code("# ---- 3b. UniMatch 式训练脚本(与本机 unimatch\\unimatch_train.py 相同)----\n%%writefile /content/work/BTC-change-detection/unimatch_train.py\n" + unimatch_train),
    code("# ---- 4. 数据重建脚本 ----\n%%writefile /content/work/build_data.py\n" + build_data),
    code(C_DATA),
    code(C_CHECKS),
    code(C_QUEUE),
]
# %%writefile must be the first line of its cell
for c in cells:
    if c["cell_type"] == "code" and len(c["source"]) > 1 and c["source"][1].startswith("%%writefile"):
        c["source"] = c["source"][1:]

nb = {
    "nbformat": 4,
    "nbformat_minor": 0,
    "metadata": {
        "colab": {"provenance": [], "gpuType": "A100", "machine_shape": "hm"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "cells": cells,
}
qname = sys.argv[1] if len(sys.argv) > 1 else "val"
for c in cells:
    c["source"] = [l.replace("__QUEUE__", qname) for l in c["source"]]
out = here / ("btc_semi_colab.ipynb" if qname == "val" else f"btc_semi_{qname}.ipynb")
assert qname in ("val", "final", "r50_40")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1))
print("wrote", out, out.stat().st_size, "bytes")

# syntax check of the plain-python cells
for name, src in (("config", C_CONFIG), ("env", C_ENV), ("data", C_DATA), ("checks", C_CHECKS), ("queue", C_QUEUE)):
    compile(src, name, "exec")
print("cells compile")
