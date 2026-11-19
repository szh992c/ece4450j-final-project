"""Create training-only EDA and descriptive corruption examples from verified evidence."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
from torchvision.datasets import CIFAR10

from src.evaluate_baselines import file_sha256, write_csv, write_json
from src.experiment_utils import Trajectory, finalize, verify_run
from src.final_data import CONDITIONS, condition_dataset, validate_labels, verify_corruption_files
from src.final_protocol import load_protocol, verify_assets
from src.reliability_features import FEATURE_NAMES, load_reliability_cache, make_reliability_features


LABELS = ('airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')


def select_descriptive_cases(conditions, cutoffs):
    """Frozen predicates and lowest original ID; none is replaced if empty."""
    predicates = ('high_confidence_wrong', 'wrong_rejected', 'correct_rejected')
    selected, used = [], set()
    for predicate in predicates:
        found = None
        for name in ('gaussian_noise-3', 'motion_blur-3', 'fog-3', 'jpeg_compression-3'):
            item = conditions[name]
            index = list(item['score_names'])
            rm = item['error_scores'][:, index.index('RM-Clean')]
            msp = 1-item['error_scores'][:, index.index('MSP')]
            wrong = item['correct'] == 0
            accept = rm <= cutoffs['RM-Clean']['error_score_max']
            mask = wrong & (msp >= .99) & accept if predicate == 'high_confidence_wrong' else wrong & ~accept if predicate == 'wrong_rejected' else ~wrong & ~accept
            for position in np.argsort(item['original_image_id']):
                identity = int(item['original_image_id'][position])
                if mask[position] and identity not in used:
                    found = {'category': predicate, 'condition': name, 'position': int(position), 'original_image_id': identity}
                    used.add(identity)
                    break
            if found:
                break
        selected.append(found or {'category': predicate, 'found': False})
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('outputs/b3-analysis-20261117'))
    parser.add_argument('--data-dir', type=Path, default=Path('data'))
    parser.add_argument('--original', type=Path, default=Path('outputs/final-experiments-20261114-235920-226123'))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol = load_protocol(args.original / 'protocol.json')
    verify_assets(protocol)
    verify_run(args.original)
    train, _ = load_reliability_cache(Path(protocol['train_cache']))
    with np.load(Path(protocol['model_run']) / 'validation_clean/records.npz', allow_pickle=False) as saved:
        validation = {key: saved[key].copy() for key in ('original_image_id', 'targets', 'correct', 'features')}
    if np.intersect1d(train['original_image_id'], validation['original_image_id']).size:
        raise ValueError('EDA training and Validation originals overlap.')
    args.output.mkdir(parents=True, exist_ok=False)
    trajectory = Trajectory(args.output)
    trajectory.add('started', training_only_eda=True, cases_are_posthoc_descriptions=True)
    assets = args.output / 'assets'
    assets.mkdir()
    font_path = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font_path))
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=str(font_path)).get_name(),
                         'font.size': 12, 'axes.unicode_minus': False})
    split = json.loads(Path(protocol['split_manifest']).read_text(encoding='utf-8'))['indices']
    training_data = CIFAR10(args.data_dir, train=True, download=False)
    training_labels = np.asarray(training_data.targets)
    class_counts = {name: np.bincount(training_labels[ids], minlength=10).tolist() for name, ids in split.items()}
    correct_counts = {name: {'samples': len(item['correct']), 'correct': int(item['correct'].sum()),
                            'errors': int((1-item['correct']).sum()), 'error_fraction': float((1-item['correct']).mean())}
                      for name, item in (('Reliability Train', train), ('Validation', validation))}
    correlation = spearmanr(train['features'], axis=0).statistic
    distributions = {}
    for column, feature in enumerate(FEATURE_NAMES):
        distributions[feature] = {}
        for correct, label in ((1, 'correct'), (0, 'wrong')):
            values = train['features'][train['correct'] == correct, column]
            distributions[feature][label] = {'count': len(values), 'mean': float(values.mean()),
                'std': float(values.std()), 'quantiles_10_50_90': np.quantile(values, [.1, .5, .9]).tolist()}
    write_json(args.output / 'eda.json', {'class_counts': class_counts, 'correctness_counts': correct_counts,
                 'feature_names': list(FEATURE_NAMES), 'training_spearman': correlation.tolist(),
                 'training_distributions': distributions, 'test_data_used_for_eda': False})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), layout='constrained')
    class_x = np.arange(10)
    for offset, (name, counts) in enumerate(class_counts.items()):
        axes[0].bar(class_x + (offset-1)*.26, counts, .26, label=name)
    axes[0].set(xticks=class_x, xlabel='真实类别编号', ylabel='原图数', title='固定分层划分')
    axes[0].legend(fontsize=8)
    for x, (name, counts) in enumerate(correct_counts.items()):
        axes[1].bar(x, counts['correct'], color='#0072B2', label='正确' if x == 0 else None)
        axes[1].bar(x, counts['errors'], bottom=counts['correct'], color='#D55E00', label='错误' if x == 0 else None)
        axes[1].text(x, counts['samples']+55, f"错误 {counts['errors']} ({counts['error_fraction']:.2%})", ha='center', fontsize=9)
    axes[1].set(xticks=[0, 1], xticklabels=list(correct_counts), ylabel='图片数', ylim=(0, 6600), title='错误标签不平衡')
    axes[1].legend()
    fig.savefig(assets / 'eda-splits.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.7), layout='constrained')
    for column, axis in enumerate(axes.ravel()):
        edges = np.histogram_bin_edges(train['features'][:, column], bins=30)
        for correct, label, color in ((1, '正确', '#0072B2'), (0, '错误', '#D55E00')):
            values = train['features'][train['correct'] == correct, column]
            axis.hist(values, bins=edges, histtype='step', density=True, color=color, label=f'{label} n={len(values)}', linewidth=1.8)
        axis.set(title=FEATURE_NAMES[column], ylabel='组内概率密度', xlabel='原始特征值')
        axis.legend(fontsize=9)
    fig.savefig(assets / 'eda-features.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(6.5, 5.4), layout='constrained')
    image = axis.imshow(correlation, vmin=-1, vmax=1, cmap='coolwarm')
    axis.set(xticks=np.arange(4), yticks=np.arange(4), xticklabels=FEATURE_NAMES, yticklabels=FEATURE_NAMES,
             title='训练特征的 Spearman 相关')
    plt.setp(axis.get_xticklabels(), rotation=25, ha='right')
    for i in range(4):
        for j in range(4):
            axis.text(j, i, f'{correlation[i,j]:.4f}', ha='center', va='center', color='white' if abs(correlation[i,j])>.6 else 'black')
    fig.colorbar(image, ax=axis)
    fig.savefig(assets / 'eda-correlation.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    cases_data = {}
    for name in CONDITIONS:
        with np.load(args.original / name / 'records.npz', allow_pickle=False) as saved:
            cases_data[name] = {key: saved[key].copy() for key in ('original_image_id', 'targets', 'predicted_labels', 'correct', 'logits', 'features', 'error_scores', 'score_names')}
    clean_data = CIFAR10(args.data_dir, train=False, download=False)
    targets = np.asarray(clean_data.targets)
    corruption_dir = args.data_dir / 'cifar10-c'
    pre_sliced, _, data_hashes = verify_corruption_files(corruption_dir)
    validate_labels(np.load(corruption_dir / 'labels.npy', allow_pickle=False), targets)
    selected = select_descriptive_cases(cases_data, protocol['thresholds'])
    case_records, case_rows = [], []
    for number, selected_case in enumerate(selected, 1):
        if selected_case.get('found') is False:
            case_records.append(selected_case)
            continue
        identity, condition = selected_case['original_image_id'], selected_case['condition']
        kind = condition.rsplit('-', 1)[0]
        record = {**selected_case, 'found': True, 'true_label': int(targets[identity]), 'true_class': LABELS[int(targets[identity])], 'views': []}
        for level in (0, 1, 3, 5):
            name = 'clean' if level == 0 else f'{kind}-{level}'
            item = cases_data[name]
            position = int(np.flatnonzero(item['original_image_id'] == identity)[0])
            if not np.array_equal(item['targets'], targets):
                raise ValueError('Case labels not aligned to source pixels.')
            names = list(item['score_names'])
            msp = float(1-item['error_scores'][position, names.index('MSP')])
            reliability = float(1-item['error_scores'][position, names.index('RM-Clean')])
            predicted = int(item['predicted_labels'][position])
            accepted = bool(item['error_scores'][position, names.index('RM-Clean')] <= protocol['thresholds']['RM-Clean']['error_score_max'])
            pixels = clean_data.data[identity] if level == 0 else condition_dataset(corruption_dir, kind, level, targets, pre_sliced).pixels[identity]
            target_image = assets / f'case-{number}-{name}-id{identity}.png'
            Image.fromarray(np.array(pixels, copy=True)).save(target_image)
            view = {'condition': name, 'severity': level, 'original_image_id': identity, 'predicted_label': predicted,
                    'predicted_class': LABELS[predicted], 'correct': bool(item['correct'][position]),
                    'msp': msp, 'rm_clean': reliability, 'rm_accept': accepted,
                    'image': str(target_image.resolve()), 'image_sha256': file_sha256(target_image)}
            record['views'].append(view)
            case_rows.append({'category': selected_case['category'], 'true_class': record['true_class'], **{k:v for k,v in view.items() if k not in ('image', 'image_sha256')}})
        case_records.append(record)
    write_json(args.output / 'cases.json', {'selection': 'posthoc fixed predicates, condition order then ascending original ID, no duplicates',
                                          'used_for_model_selection': False, 'cases': case_records})
    write_csv(args.output / 'cases.csv', case_rows)
    # Save untransformed source images above. The figure only composes evidence and labels.
    fig, axes = plt.subplots(3, 4, figsize=(11, 8.7), layout='constrained')
    for row, record in enumerate(case_records):
        if not record.get('found'):
            for axis in axes[row]:
                axis.axis('off')
            continue
        for column, view in enumerate(record['views']):
            axis = axes[row, column]
            axis.imshow(Image.open(view['image']), interpolation='nearest')
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_title(f"{view['condition']}\n{view['predicted_class']} {'正确' if view['correct'] else '错误'}", fontsize=10)
            axis.set_xlabel(f"MSP {view['msp']:.3f}  RM {view['rm_clean']:.3f}\n{'接受' if view['rm_accept'] else '拒答'}", fontsize=9)
            if column == 0:
                axis.set_ylabel(f"ID {record['original_image_id']}\n真类 {record['true_class']}", fontsize=10)
    fig.savefig(assets / 'corruption-cases.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    inputs = [Path(protocol['train_cache']), Path(protocol['split_manifest']), args.original / 'manifest.json',
              Path(protocol['model_run']) / 'validation_clean/records.npz', Path(__file__)]
    summary = {'training_only_eda': True, 'test_cases_used_for_tuning': False,
        'class_counts': class_counts, 'correctness_counts': correct_counts, 'training_spearman': correlation.tolist(),
        'cases_found': sum(case.get('found', False) for case in case_records), 'case_views': len(case_rows),
        'input_sha256': {str(p.resolve()): file_sha256(p) for p in inputs}, 'data_sha256': data_hashes}
    verify_assets(protocol)
    finalize(args.output, summary, trajectory)
    print(json.dumps({'output': str(args.output), 'correctness_counts': correct_counts, 'case_views': len(case_rows)}, indent=2), flush=True)


if __name__ == '__main__':
    main()
