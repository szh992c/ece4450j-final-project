"""Independent prepare / smoke / train / evaluate / report interface for Round 29."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import traceback

from src.round29_data import BASE, DATASETS, ROOT, prepare
from src.round29_evaluation import evaluate, report
from src.round29_training import METHODS, SEEDS, smoke, train_one
from src.round15_execution import WakeGuard


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'smoke', 'train', 'evaluate', 'report'))
    parser.add_argument('--dataset', choices=(*DATASETS, 'all'), default='all')
    parser.add_argument('--method', choices=(*METHODS, 'all'), default='all')
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--output', type=Path, default=BASE)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--label-file', type=Path)
    parser.add_argument('--animal-root', type=Path)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after-epoch', type=int)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args(argv)
    datasets = DATASETS if args.dataset == 'all' else (args.dataset,)
    methods = METHODS if args.method == 'all' else (args.method,)
    seeds = SEEDS if args.seed is None else (args.seed,)
    if args.stage == 'prepare':
        results = [prepare(dataset, args.output, args.data_root, args.label_file,
                           args.animal_root, args.download) for dataset in datasets]
        results = [{'dataset': row['dataset'], 'train': len(row['partitions']['train']),
                    'validation': len(row['partitions']['validation']), 'test': row['official_test'],
                    'label_audit': row['label_audit']} for row in results]
    elif args.stage == 'smoke':
        results = [smoke(dataset, args.output, args.device) for dataset in datasets]
    elif args.stage == 'train':
        # The default matrix is CIFAR-10N first, then Animal-10N, with fixed methods/seeds.
        with WakeGuard():
            results = [train_one(dataset, method, seed, args.output,
                                 resume=args.resume and (args.output / 'training' / dataset / f'{method}-{seed}' / 'resume.pt').exists(),
                                 stop_after_epoch=args.stop_after_epoch, device=args.device)
                       for dataset in datasets for method in methods for seed in seeds]
        results = [{'status': row['status'], 'dataset': row.get('config', {}).get('dataset'),
                    'method': row.get('config', {}).get('method'), 'seed': row.get('config', {}).get('seed'),
                    'epochs': row.get('epochs', row.get('epoch'))} for row in results]
    elif args.stage == 'evaluate':
        results = evaluate(args.output, None if args.dataset == 'all' else args.dataset,
                           None if args.method == 'all' else args.method, args.seed, args.device)
    else:
        results = report(args.output)
    print(json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        # Preserve the failed command and traceback without claiming a completed stage.
        import sys
        index = sys.argv.index('--output') + 1 if '--output' in sys.argv else None
        output = Path(sys.argv[index]) if index is not None else BASE
        destination = output / 'failures'
        destination.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d-%H%M%S-%f')
        (destination / f'{stamp}.json').write_text(json.dumps(
            {'command': sys.argv, 'type': type(error).__name__, 'message': str(error),
             'traceback': traceback.format_exc()}, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        raise
