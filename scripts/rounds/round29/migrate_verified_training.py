"""Preserve legacy runs and migrate only verified, semantically identical two-seed checkpoints."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil

import torch

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.round29_training import METHODS, SEEDS, source_hashes, train_one, atomic_save, same_nested


def migrate(legacy_output, output, verification, formal_verification, transition):
    short = json.loads(verification.read_text())
    full = json.loads(formal_verification.read_text())
    original = json.loads((transition / 'transition.json').read_text())
    if short['current_source_sha256'] != source_hashes() or full['current_source_sha256'] != source_hashes():
        raise ValueError('Verification sources differ from the migration implementation.')
    if not full['exact_state_rng_metrics_predictions'] or any(
            not row['exact_legacy_equivalence'] or not row['exact_resume_equivalence'] for row in short['runs'].values()):
        raise ValueError('Exact old/new and continuous/resumed results required before migration.')
    records = []
    for method in METHODS:
        for seed in SEEDS:
            source = legacy_output / 'training/cifar10n' / f'{method}-{seed}'
            if not (source / 'resume.pt').exists():
                continue
            destination = output / 'training/cifar10n' / source.name
            if destination.exists():
                raise ValueError('Migration destination already exists; never overwrite a trained run.')
            old_config = json.loads((source / 'config.json').read_text())
            freeze = json.loads((output / 'smoke/cifar10n/batch-freeze.json').read_text())
            if freeze['source_sha256'] != source_hashes() or freeze['batch_size'] != 128:
                raise ValueError('New memory freeze does not match verified sources/batch.')
            if old_config['source_sha256'] != original['legacy_source_sha256']:
                raise ValueError('Legacy run sources differ from captured originals.')
            new_config = train_one('cifar10n', method, seed, output, config_only=True)
            allowed = {'source_sha256', 'batch_freeze_sha256', 'execution'}
            old_semantic = {key: value for key, value in old_config.items() if key not in allowed}
            new_semantic = {key: value for key, value in new_config.items() if key not in allowed}
            if old_semantic != new_semantic:
                raise ValueError(f'Experiment semantics differ during migration: {source.name}')
            saved = torch.load(source / 'resume.pt', map_location='cpu', weights_only=False)
            best = torch.load(source / 'best.pt', map_location='cpu', weights_only=False)
            if saved['config'] != old_config or best['config'] != old_config:
                raise ValueError('Legacy checkpoint metadata differs from original run config.')
            if method == 'sure' and seed == 242 and digest(source / 'resume.pt') != full['legacy_resume_sha256']:
                raise ValueError('Formal checkpoint changed after full next-epoch verification.')
            destination.mkdir(parents=True)
            shutil.copy2(source / 'curves.json', destination / 'curves.json')
            write_json(destination / 'config.json', new_config)
            saved['config'], best['config'] = new_config, new_config
            atomic_save(saved, destination / 'resume.pt')
            atomic_save(best, destination / 'best.pt')
            persisted = torch.load(destination / 'resume.pt', map_location='cpu', weights_only=False)
            if not same_nested(saved, persisted):
                raise ValueError('Migration persisted recovery state changed.')
            del persisted
            if (source / 'summary.json').exists():
                summary = json.loads((source / 'summary.json').read_text())
                if summary['config'] != old_config or summary['checkpoint_sha256'] != digest(source / 'best.pt'):
                    raise ValueError('Completed legacy artifact verification failed.')
                summary.update(config=new_config, checkpoint_sha256=digest(destination / 'best.pt'),
                               resume_sha256=digest(destination / 'resume.pt'), curves_sha256=digest(destination / 'curves.json'))
                write_json(destination / 'summary.json', summary)
            record = {'method': method, 'seed': seed, 'epoch': saved['epoch'],
                      'source': str(source.resolve()), 'source_resume_sha256': digest(source / 'resume.pt'),
                      'source_best_sha256': digest(source / 'best.pt'), 'source_config_sha256': digest(source / 'config.json'),
                      'destination_resume_sha256': digest(destination / 'resume.pt'),
                      'semantic_config_unchanged': True, 'model_optimizer_swa_crl_rng_unchanged': True,
                      'verification_sha256': digest(verification), 'formal_verification_sha256': digest(formal_verification)}
            write_json(destination / 'migration.json', record)
            records.append(record)
            print(json.dumps({'migrated': source.name, 'epoch': saved['epoch']}, ensure_ascii=False), flush=True)
            del saved, best
    receipt = {'schema': 'round29-verified-migration-v1', 'recorded_at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
               'seeds': list(SEEDS), 'excluded_seed': 342, 'excluded_legacy_files_preserved': True,
               'test_evaluated': False, 'records': records, 'current_source_sha256': source_hashes()}
    write_json(output / 'migration.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy-output', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--verification', type=Path, required=True)
    parser.add_argument('--formal-verification', type=Path, required=True)
    parser.add_argument('--transition', type=Path, required=True)
    args = parser.parse_args()
    migrate(args.legacy_output, args.output, args.verification, args.formal_verification, args.transition)
