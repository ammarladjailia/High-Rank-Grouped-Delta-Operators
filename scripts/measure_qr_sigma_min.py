"""Smallest singular value of the pre-QR generator outputs G(x) (manuscript Assumption 4, Section 6.6).

Canonical beta in [0,2] runs (r=4, G=4), five seeds, full CIFAR-10 test set (800,000 matrices), float64.
Writes results/qr_sigma_min.json.  Run: bash scripts/py312.sh scripts/measure_qr_sigma_min.py
"""
import json, torch, numpy as np, torchvision, torchvision.transforms as T
from torch.utils.data import DataLoader
from utils.config import load_config
from models.resnet import ResNetBackbone
from models.hrg_delta import HRGDeltaLayer
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tf = T.Compose([T.ToTensor(), T.Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))])
dl = DataLoader(torchvision.datasets.CIFAR10('data', train=False, download=False, transform=tf), batch_size=500)
m = load_config('configs/cifar10_beta_02.yaml')['model']
allv = []; per = {}
for s in [2026, 42, 123, 456, 789]:
    d = 'outputs/cifar10_beta_02_rerun_seed2026/seed_2026' if s == 2026 else f'outputs/cifar10_beta_02/seed_{s}'
    net = ResNetBackbone(stem_channels=m['stem_channels'], stage_channels=m['stage_channels'], blocks_per_stage=m['blocks_per_stage'], num_classes=10,
          hrg_after_each_block=True, hrg_kwargs=dict(rank=m['rank'], groups=m['groups'], dynamic_q=True, dynamic_beta=True, beta_max=m['beta_max'])).to(dev)
    ck = torch.load(f'{d}/checkpoint_best.pt', map_location=dev, weights_only=False); net.load_state_dict(ck.get('model_state', ck)); net.eval()
    vals = []
    for L in [x for x in net.modules() if isinstance(x, HRGDeltaLayer)]:
        L.q_gen.register_forward_hook(lambda mod, i, o, L=L: vals.append(torch.linalg.svdvals(o.double().view(o.shape[0], L.groups, L.group_dim, L.rank)).min(-1).values.flatten().cpu()))
    with torch.no_grad():
        for x, _ in dl: net(x.to(dev))
    v = torch.cat(vals).numpy(); per[s] = float(v.min()); allv.append(v)
v = np.concatenate(allv)
out = {'n_matrices': int(v.size), 'sigma_min_min': float(v.min()), 'sigma_min_p1': float(np.percentile(v, 1)), 'sigma_min_median': float(np.median(v)), 'per_seed_min': per}
print(json.dumps(out, indent=1)); json.dump(out, open('results/qr_sigma_min.json', 'w'), indent=1)
