"""Small frozen-representation heads with grouped epoch selection and seed summaries."""

import numpy as np
from scipy.special import expit, softmax
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from .baselines import score_metrics
from .round3_reliability import interval
from .round4_reliability import grouped_folds, subset


FAMILIES = ('Linear-BCE', 'MLP-BCE', 'MLP-TCP')
SEEDS = (42, 142, 242)
EPOCHS = (25, 50, 100, 200)
SPLIT_SEED = 20261118
FIT = {'learning_rate': .001, 'weight_decay': .01, 'dropout': .1, 'hidden': 64,
       'batch': 'full training fold', 'dtype': 'float32', 'inference_batch': 512}


class ConfidenceHead(nn.Module):
    def __init__(self, family, input_dim=512):
        super().__init__()
        if family not in FAMILIES:
            raise ValueError('Unknown confidence-head family.')
        self.net = (nn.Sequential(nn.Linear(input_dim, 1)) if family == 'Linear-BCE' else
                    nn.Sequential(nn.Linear(input_dim, FIT['hidden']), nn.ReLU(),
                                  nn.Dropout(FIT['dropout']), nn.Linear(FIT['hidden'], 1)))

    def forward(self, values):
        return self.net(values).squeeze(-1)


def targets_from_logits(logits, targets):
    z, y = np.asarray(logits, float), np.asarray(targets)
    if (z.ndim != 2 or not len(z) or not np.isfinite(z).all() or y.shape != (len(z),)
            or not np.issubdtype(y.dtype, np.integer) or np.any(y < 0) or np.any(y >= z.shape[1])):
        raise ValueError('Require finite logits and aligned valid integer true labels.')
    return (z.argmax(axis=1) == y).astype(np.uint8), softmax(z, axis=1)[np.arange(len(z)), y]


def objective(logits, correct, tcp, family):
    if family == 'MLP-TCP':
        return torch.nn.functional.mse_loss(torch.sigmoid(logits), tcp)
    if family in ('Linear-BCE', 'MLP-BCE'):
        return torch.nn.functional.binary_cross_entropy_with_logits(logits, correct)
    raise ValueError('Unknown training objective.')


def initialize_head(family, input_dim, seed, correct_prior, device):
    if not 0 < correct_prior < 1:
        raise ValueError('Training fold must contain correct and incorrect predictions.')
    torch.manual_seed(seed)
    model = ConfidenceHead(family, input_dim).to(device)
    with torch.no_grad():
        model.net[-1].bias.fill_(float(np.log(correct_prior/(1-correct_prior))))
    return model


def predict_head(bundle, features, device='cpu'):
    x = np.asarray(features, float)
    if x.ndim != 2 or x.shape[1] != bundle['input_dim'] or not np.isfinite(x).all():
        raise ValueError('Head prediction requires finite matching hidden representations.')
    mean, scale = bundle['mean'].numpy(), bundle['scale'].numpy()
    standardized = torch.from_numpy(((x-mean)/scale).astype(np.float32)).to(device)
    # Restoring a module must not consume the caller's training/dropout RNG stream.
    with torch.random.fork_rng(devices=[]):
        model = ConfidenceHead(bundle['family'], bundle['input_dim'])
    model.load_state_dict(bundle['state'])
    model = model.to(device).eval()
    with torch.inference_mode():
        logits = np.concatenate([model(standardized[i:i+FIT['inference_batch']]).cpu().numpy()
                                 for i in range(0, len(x), FIT['inference_batch'])])
    if not np.isfinite(logits).all():
        raise FloatingPointError('Nonfinite head logits.')
    return logits.astype(np.float64)


def train_head(features, correct, tcp, family, seed, checkpoints=EPOCHS, device='cpu'):
    x, y, t = np.asarray(features, float), np.asarray(correct), np.asarray(tcp, float)
    if (x.ndim != 2 or not len(x) or not np.isfinite(x).all() or y.shape != (len(x),)
            or t.shape != y.shape or not np.array_equal(np.unique(y), [0, 1])
            or not np.isfinite(t).all() or np.any(t < 0) or np.any(t > 1)):
        raise ValueError('Require finite features, binary correctness and valid TCP targets.')
    checkpoints = tuple(sorted(set(checkpoints)))
    if not checkpoints or checkpoints[0] < 1:
        raise ValueError('Epoch checkpoints must be positive.')
    scaler = StandardScaler().fit(x)
    values = torch.from_numpy(scaler.transform(x).astype(np.float32)).to(device)
    correct_tensor = torch.tensor(y, dtype=torch.float32, device=device)
    tcp_tensor = torch.tensor(t, dtype=torch.float32, device=device)
    model = initialize_head(family, x.shape[1], seed, float(y.mean()), device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=FIT['learning_rate'], weight_decay=FIT['weight_decay'])
    saved, history = {}, []
    for epoch in range(1, max(checkpoints)+1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(values), correct_tensor, tcp_tensor, family)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite confidence-head loss.')
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach()))
        if epoch in checkpoints:
            saved[epoch] = {'family': family, 'seed': seed, 'epoch': epoch, 'input_dim': x.shape[1],
                'mean': torch.from_numpy(scaler.mean_.copy()), 'scale': torch.from_numpy(scaler.scale_.copy()),
                'state': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                'train_samples': len(x), 'train_errors': int((1-y).sum()), 'prior': float(y.mean()),
                'loss_history': history.copy()}
    return saved


def select_epochs(clean, augmented, seed=SPLIT_SEED, device='cpu', progress=None):
    np.testing.assert_array_equal(clean['original_image_id'], augmented['original_image_id'])
    np.testing.assert_array_equal(clean['targets'], augmented['targets'])
    _, tcp = targets_from_logits(clean['logits'], clean['targets'])
    partitions = grouped_folds(clean, 3, seed)
    observations = {(family, epoch): [] for family in FAMILIES for epoch in EPOCHS}
    for fold, (train, held) in enumerate(partitions):
        for training_seed in SEEDS:
            for family in FAMILIES:
                candidates = train_head(clean['pooled_features'][train], clean['correct'][train], tcp[train],
                                        family, training_seed, device=device)
                for epoch, model in candidates.items():
                    for domain, records in (('clean', clean), ('augmented', augmented)):
                        score = -predict_head(model, records['pooled_features'][held], device)
                        metrics = score_metrics(records['correct'][held], score)
                        observations[family, epoch].append({'fold': fold, 'seed': training_seed, 'domain': domain,
                            'risk90': metrics['risk_at_90pct_coverage'], 'aurc': metrics['aurc'], 'auroc': metrics['error_auroc']})
        if progress:
            progress(fold+1)
    selected, candidates = {}, []
    for family in FAMILIES:
        group = []
        for epoch in EPOCHS:
            records = observations[family, epoch]
            row = {'family': family, 'epoch': epoch,
                   **{'mean_'+key: float(np.mean([r[key] for r in records])) for key in ('risk90', 'aurc', 'auroc')},
                   'fold_seed_domain_metrics': records}
            group.append(row)
        best = min(group, key=lambda r: (r['mean_risk90'], r['mean_aurc'], -r['mean_auroc'], r['epoch']))
        selected[family] = best['epoch']
        candidates.extend(group)
    return selected, {'selected_epochs': selected, 'candidates': candidates,
                      'folds': [{'train_ids': clean['original_image_id'][a].tolist(),
                                 'held_ids': clean['original_image_id'][b].tolist()} for a, b in partitions]}


def nested_heads(clean, augmented, device='cpu', progress=None):
    from .round4_reliability import C_COLUMNS, fit_fusion, predict_fusion
    np.testing.assert_array_equal(clean['original_image_id'], augmented['original_image_id'])
    _, tcp = targets_from_logits(clean['logits'], clean['targets'])
    names = [f'{family}-s{seed}' for family in FAMILIES for seed in SEEDS]+['C-LR']
    scores = {domain: {name: np.full(len(tcp), np.nan) for name in names} for domain in ('clean', 'augmented')}
    folds = np.full(len(tcp), -1, dtype=np.int64)
    selections, models = [], {}
    for fold, (train, held) in enumerate(grouped_folds(clean, 5, SPLIT_SEED)):
        chosen, search = select_epochs(subset(clean, train), subset(augmented, train), SPLIT_SEED+fold+1, device,
                                       lambda n: progress('inner_fold', fold, n) if progress else None)
        selections.append({'fold': fold, 'train_ids': clean['original_image_id'][train].tolist(),
                           'held_ids': clean['original_image_id'][held].tolist(), 'search': search})
        baseline = fit_fusion(clean['features'][train], clean['correct'][train], C_COLUMNS)
        for domain, records in (('clean', clean), ('augmented', augmented)):
            scores[domain]['C-LR'][held] = 1-predict_fusion(baseline, records['features'][held])
        for family in FAMILIES:
            for training_seed in SEEDS:
                name = f'{family}-s{training_seed}'
                model = train_head(clean['pooled_features'][train], clean['correct'][train], tcp[train],
                                   family, training_seed, (chosen[family],), device)[chosen[family]]
                models[f'{fold}/{name}'] = model
                for domain, records in (('clean', clean), ('augmented', augmented)):
                    scores[domain][name][held] = -predict_head(model, records['pooled_features'][held], device)
        folds[held] = fold
        if progress:
            progress('outer_complete', fold, chosen)
    if np.any(folds < 0) or any(not np.isfinite(score).all() for d in scores.values() for score in d.values()):
        raise ValueError('OOF coverage is incomplete.')
    return scores, folds, selections, models


def summary_groups(method_names):
    return {**{name: [name] for name in method_names if not any(name.startswith(f+'-s') for f in FAMILIES)},
            **{family: [f'{family}-s{seed}' for seed in SEEDS] for family in FAMILIES}}


def family_metrics(metrics, draws, metric_order):
    groups = summary_groups(list(metrics))
    summarized, summarized_draws = {}, {}
    for family, names in groups.items():
        if not all(name in metrics for name in names):
            raise ValueError('Missing prespecified training seed.')
        values = {}
        keys = [key for key, value in metrics[names[0]].items()
                if (isinstance(value, (int, float)) and not isinstance(value, bool)) or key in metric_order]
        for key in keys:
            samples = [metrics[name][key] for name in names]
            if any(value is None for value in samples):
                values[key] = {'mean': None, 'seed_std': None, 'per_seed_or_baseline': samples,
                               'undefined_models': sum(value is None for value in samples)}
                continue
            values[key] = {'mean': float(np.mean(samples)), 'seed_std': float(np.std(samples, ddof=1)) if len(samples)>1 else 0.,
                           'per_seed_or_baseline': samples, 'undefined_models': 0}
        summarized[family] = values
        summarized_draws[family] = draws[:, [list(metrics).index(name) for name in names]].mean(axis=1)
    pairs = [(family, baseline) for family in FAMILIES for baseline in ('C-LR', 'MSP', 'Margin', 'Prototype-only')
             if baseline in groups]
    pairs += [('MLP-BCE', 'Linear-BCE'), ('MLP-TCP', 'MLP-BCE')]
    comparisons = {}
    for a, b in pairs:
        comparisons[f'{a} minus {b}'] = {key: {
            'delta': summarized[a][key]['mean']-summarized[b][key]['mean']
            if key in summarized[a] and key in summarized[b] and summarized[a][key]['mean'] is not None
            and summarized[b][key]['mean'] is not None else None,
            **interval(summarized_draws[a][:, j]-summarized_draws[b][:, j])} for j, key in enumerate(metric_order)}
    return summarized, comparisons


def head_probabilities(logits):
    """Float64 sigmoid for reporting; ranking must retain the unsquashed logits."""
    return expit(np.asarray(logits, dtype=float))
