"""Freeze, evaluate and report one complete Round 29 dataset batch."""

import argparse
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import traceback

from src.evaluate_baselines import write_json
from src.round29_data import BASE, DATASETS
from src.round29_dataset_evaluation import evaluate_dataset, freeze_dataset, report_dataset
from src.round15_execution import WakeGuard


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'evaluate', 'report', 'all'))
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--output', type=Path, default=BASE)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    try:
        with WakeGuard():
            if args.stage == 'freeze':
                result = freeze_dataset(args.output, args.dataset)
            elif args.stage == 'evaluate':
                result = evaluate_dataset(args.output, args.dataset, args.device)
            elif args.stage == 'report':
                result = report_dataset(args.output, args.dataset)
            else:
                evaluate_dataset(args.output, args.dataset, args.device)
                result = report_dataset(args.output, args.dataset)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    except Exception:
        stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d-%H%M%S-%f')
        write_json(args.output / 'failures' / f'dataset-evaluation-{stamp}.json',
                   {'dataset': args.dataset, 'stage': args.stage, 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
