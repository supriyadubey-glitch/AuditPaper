import os, subprocess, numpy as np, pandas as pd, cv2, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import roc_auc_score
C = '/content/drive/MyDrive/cxr/'; dev, bs, SZ = 'cuda', 32, 320
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

def ensure_tbx():
    if not os.path.isdir('/content/tbx11k/TBX11K/imgs'):
        subprocess.run(['unzip', '-q', '-o', C + 'tbx11k/TBX11K.zip', '-d', '/content/tbx11k'], check=True)

def _raw_path(p, nlm_map):
    bn = os.path.basename(p)
    if '/tbx11k/' in p:
        folder, rest = bn.split('_', 1); return f'/content/tbx11k/TBX11K/imgs/{folder}/{rest}'
    return nlm_map[bn]

def _load_many(paths):
    f = lambda p: cv2.resize(cv2.imread(p, cv2.IMREAD_GRAYSCALE), (SZ, SZ), interpolation=cv2.INTER_AREA)
    with ThreadPoolExecutor(8) as ex: return np.stack(list(ex.map(f, paths)))

def get_data():
    U = pd.read_csv(C + 'manifests/unified.csv')
    B = U[U.dataset.isin(['tbx11k', 'nlm']) & U.label_fine.isin(['normal', 'tb'])].reset_index(drop=True)
    Y = (B.label_fine == 'tb').astype(int).values
    os.makedirs(C + 'cache', exist_ok=True); X = {}
    for kind in ['raw', 'norm']:
        f = C + f'cache/B_{kind}{SZ}.npy'
        if os.path.exists(f): X[kind] = np.load(f)
        else:
            if kind == 'raw':
                ensure_tbx(); nm = {fn: os.path.join(dp, fn) for dp, _, fs in os.walk(C + 'nlm/png') for fn in fs}
                paths = [_raw_path(p, nm) for p in B.path8]
            else: paths = list(B.path8)
            X[kind] = _load_many(paths); np.save(f, X[kind])
    tb = B.dataset == 'tbx11k'
    I = dict(tr=np.where(tb & (B.b_split == 'train'))[0], va=np.where(tb & (B.b_split == 'val'))[0],
             tests={'TBX11K test': np.where(tb & (B.b_split == 'test'))[0], 'Shenzhen': np.where(B.source == 'shenzhen')[0], 'Montgomery': np.where(B.source == 'montgomery')[0]})
    return dict(B=B, Y=Y, X=X, idx=I)

def prep(xb, train):
    x = torch.from_numpy(xb).to(dev).float().div(255).unsqueeze(1)
    if train:
        n = x.size(0); a = (torch.rand(n, device=dev) - .5) * 2 * np.radians(5); s = 1 + (torch.rand(n, device=dev) - .5) * 0.2; t = (torch.rand(n, 2, device=dev) - .5) * 0.1
        th = torch.stack([torch.stack([s*torch.cos(a), -s*torch.sin(a), t[:, 0]], 1), torch.stack([s*torch.sin(a), s*torch.cos(a), t[:, 1]], 1)], 1)
        x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode='border', align_corners=False)
    return (x.repeat(1, 3, 1, 1) - mean) / std

def train_model(X, tr_idx, Y, seed, ep=6, extra_idx=None):
    """extra_idx: images of an added source, sampled with replacement to about one third of each epoch."""
    torch.manual_seed(seed); np.random.seed(seed)
    m = torchvision.models.densenet121(weights='DEFAULT'); m.classifier = nn.Linear(1024, 1); m = m.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ep); sc = torch.amp.GradScaler()
    for e in range(ep):
        m.train(); idx = np.asarray(tr_idx)
        if extra_idx is not None and len(extra_idx): idx = np.concatenate([idx, np.random.choice(extra_idx, len(idx) // 2, replace=True)])
        perm = np.random.permutation(idx)
        for i in range(0, len(perm) - bs + 1, bs):
            b = perm[i:i+bs]; y = torch.tensor(Y[b], device=dev).float()
            with torch.autocast('cuda', dtype=torch.float16): o = m(prep(X[b], True)).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(o.float(), y); opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update()
        sch.step()
    m.eval(); return m

def predict_all(m, X, idx=None, b=64):
    idx = np.arange(len(X)) if idx is None else np.asarray(idx)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        return torch.cat([m(prep(X[idx[i:i+b]], False)).squeeze(1).float().cpu() for i in range(0, len(idx), b)]).numpy()

def aucs(D, logit):
    return {k: roc_auc_score(D['Y'][v], logit[v]) for k, v in D['idx']['tests'].items()}

def boot_ci(y, s, n=1000, seed=0):
    r = np.random.default_rng(seed); v = []
    for _ in range(n):
        j = r.integers(0, len(y), len(y))
        if y[j].min() != y[j].max(): v.append(roc_auc_score(y[j], s[j]))
    return np.percentile(v, [2.5, 97.5])
