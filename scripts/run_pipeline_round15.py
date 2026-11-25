"""Round15 staged preparation, OOF training, screening, sealed confirmation, cost and delivery."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from src.cinic_confirmation import digest
from src.evaluate_baselines import write_json
from src.final_data import CORRUPTIONS, SEVERITIES
from src.round14_data import read_json
from src.round15_execution import (ROOT, BASE, SOURCES, TRAINING as OLD_TRAINING, FITTING as OLD_FITTING,
                                   bindings, start, complete, completed, run_child, now, WakeGuard)


def layout(suffix):
    return {'preparation': BASE / f'runs/preparation-{suffix}', 'training': BASE / f'runs/training-{suffix}',
            'fitting': BASE / f'runs/fitting-{suffix}', 'evaluation': BASE / f'runs/evaluation-{suffix}',
            'selection': BASE / f'analysis/selection-{suffix}', 'new_source': BASE / f'runs/new-source-{suffix}',
            'confirmation': BASE / f'runs/confirmation-{suffix}', 'analysis': BASE / f'analysis/final-{suffix}',
            'cost': BASE / f'runs/cost-{suffix}', 'execution': BASE / f'runs/execution-{suffix}',
            'audits': BASE / f'audits/formal-{suffix}'}


def command(name, module, arguments):
    return run_child(module, arguments, BASE / f'audits/commands/{name}')


def running_trainers(training):
    shell = shutil.which('pwsh') or shutil.which('powershell')
    query = "$ErrorActionPreference='Stop'; Get-CimInstance Win32_Process | Where-Object {$_.Name -match '^(python|pythonw)\\.exe$'} | Select-Object ProcessId,CommandLine | ConvertTo-Json -Compress"
    row = subprocess.run([shell, '-NoProfile', '-Command', query], cwd=ROOT, capture_output=True, text=True,
                         encoding='utf-8', errors='replace', creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if row.returncode:
        raise RuntimeError('Existing trainer query failed; duplicate GPU training will not be started.')
    values = json.loads(row.stdout) if row.stdout.strip() else []
    if isinstance(values, dict):
        values = [values]
    matched = []
    for value in values:
        text = value.get('CommandLine') or ''
        if not any(m in text for m in ('scripts.train_pipeline_round15', 'scripts.train_member_round15')):
            continue
        if '--training' not in text and '--output' not in text:
            raise ValueError('Existing trainer has no inspectable artifact destination.')
        match = re.search(r'--(?:training|output)\s+(?:"([^"]+)"|(\S+))', text)
        if match:
            target = Path(match.group(1) or match.group(2))
            target = (target if target.is_absolute() else ROOT / target).resolve()
            if target == training or target.is_relative_to(training):
                matched.append({'pid': value['ProcessId'], 'path': str(target)})
    return matched


def train(p, groups, variant):
    while running_trainers(p['training']):
        print({'event': 'attached_to_existing_serial_training', 'time': now()}, flush=True)
        for _ in range(10):
            time.sleep(3)
    command('training', 'scripts.train_pipeline_round15', ['--preparation', p['preparation'], '--training', p['training'],
            '--groups', *groups, '--variant', variant])


def source_snapshot(output):
    paths = [*sorted((ROOT / 'src').glob('round15*.py')), *sorted((ROOT / 'scripts').glob('*round15.py')),
             ROOT / 'tests/test_round15_pipeline.py', ROOT / 'docs/experiments/round15/plan.md']
    values = bindings(paths)
    target = output / 'implementation-source-sha256.json'
    if target.exists() and read_json(target) != values:
        raise ValueError('Round15 implementation changed after execution binding; preserve prior run and review recovery.')
    write_json(target, values)
    for relative,checksum in values.items():
        retained=output/'source'/relative
        retained.parent.mkdir(parents=True,exist_ok=True)
        if not retained.exists():
            retained.write_bytes((ROOT/relative).read_bytes())
        if digest(retained)!=checksum:
            raise ValueError('The round15 implementation source snapshot changed before recovery.')
    return values


def seal(p, recipe):
    output = p['confirmation']
    output.mkdir(parents=True, exist_ok=True)
    path = output / 'pre-scoring-seal.json'
    source = completed(p['new_source'])
    if not source['source_gate_pass']:
        raise ValueError('New-source gate failed; five-seed confirmation cannot be sealed or scored.')
    groups = {str(g): completed(p['fitting'] / f'group-{g}') for g in range(1, 6)}
    seal = {'kind': 'round15-five-group-pre-scoring-seal-v1', 'recipe': recipe,
            'fitted_groups': {str(g): digest(p['fitting'] / f'group-{g}/manifest.json') for g in range(1, 6)},
            'new_source_manifest_sha256': digest(p['new_source'] / 'manifest.json'),
            'selection_sha256': digest(p['selection'] / 'selection.json'),
            'main_checkpoints': {str(g): groups[str(g)]['checkpoint_sha256']['main'] for g in range(1, 6)},
            'all_model_scaler_cutoff_inclusion_sealed': True, 'final_scores_seen': False}
    if path.exists():
        old = read_json(path)
        if {k:v for k,v in old.items() if k != 'sealed_at'} != seal:
            raise ValueError('The all-five pre-scoring seal changed.')
    else:
        write_json(path, {**seal, 'sealed_at': now()})
    return path


def current_smoke(p):
    from scripts.smoke_pipeline_round15 import run
    keys=[ROOT/'scripts/smoke_pipeline_round15.py',ROOT/'src/round15_reliability.py',ROOT/'src/round15_runtime.py',
          ROOT/'src/round15_training.py',ROOT/'src/round15_data.py']
    expected=bindings(keys)
    previous=BASE/'history/pipeline-smoke-20261124'
    if (previous/'summary.json').exists() and read_json(previous/'config.json')['source_sha256']==expected:
        smoke=completed(previous)
    else:
        import hashlib
        token=hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()[:12]
        output=BASE/f'history/pipeline-smoke-{token}'
        smoke=run(output,BASE/'history/teacher-smoke-10142',BASE/'history/teacher-smoke-uninterrupted-10142')
    if smoke.get('pass') is not True or smoke['formal_result'] is not False:
        raise ValueError('The current pipeline implementation needs a passed non-result real-input smoke.')
    write_json(p['execution']/'latest-smoke.json',{'source_sha256':expected,'pass':True,'formal_result':False,
                                                'summary':smoke})
    return smoke


def preserve_round14(output):
    previous = ROOT / 'outputs/experiments/round14/runs/continuation-20261121/summary.json'
    original = read_json(previous)['source_sha256']
    from src.round15_execution import verify_bindings
    verify_bindings(original)
    manifests = [SOURCES/'manifest.json',SOURCES/'summary.json', OLD_TRAINING/'manifest.json',OLD_TRAINING/'summary.json',
                 OLD_FITTING/'manifest.json',OLD_FITTING/'summary.json']
    manifests += sorted(OLD_TRAINING.glob('group-*/*/summary.json'))
    manifests += sorted(OLD_TRAINING.glob('group-*/*/best.pt'))
    values = {p.relative_to(ROOT).as_posix(): digest(p) for p in manifests}
    path = output / 'round14-protected-sha256.json'
    if path.exists():
        if read_json(path) != values:
            raise ValueError('An original round14 training/source/fitting artifact changed during round15.')
    else:
        write_json(path, values)
    return {'protected_original_sources': len(original), 'protected_manifests_and_weights': len(values),
            'original_bytes_verified': True}


def verify_preflight(p):
    review=read_json(p['execution']/'implementation-review.json')
    evidence=ROOT/review['test_evidence']
    if not review.get('preflight_complete') or read_json(evidence).get('returncode')!=0:
        raise ValueError('Formal execution requires the actual successful core regression/pre-run review evidence.')
    full=BASE/'audits/commands/full-verification-pre-scoring/attempt-001-command.json'
    dependency=BASE/'audits/commands/dependency-check/attempt-001-command.json'
    if not full.exists() or not dependency.exists() or any(read_json(path).get('returncode')!=0 for path in (full,dependency)):
        raise ValueError('The pre-scoring full regression and dependency checks have not completed successfully.')
    write_json(p['execution']/'preflight-evidence.json',{'full_tests':267,'core_tests':61,'round15_core_tests':13,
               'full_command_sha256':digest(full),'dependency_command_sha256':digest(dependency),
               'implementation_review_sha256':digest(p['execution']/'implementation-review.json'),
               'passed':True,'reviewed_at':now()})


def execute(stage, suffix):
    p = layout(suffix)
    p['execution'].mkdir(parents=True, exist_ok=True)
    if stage != 'prepare':
        source_snapshot(p['execution'])
    status_path = p['execution']/'status.json'
    status = {'requested_stage': stage, 'started': now(), 'status': 'running'}
    write_json(status_path, status)
    try:
        if stage in ('train','fit','screen','confirm','time','all'):
            verify_preflight(p)
        if stage in ('prepare','all'):
            from src.round15_data import prepare
            prepare(p['preparation'])
            preserve_round14(p['execution'])
        if stage in ('train','all'):
            if stage == 'all':
                smoke = BASE / 'history/pipeline-smoke-20261124/summary.json'
                if not smoke.exists() or not read_json(smoke)['pass']:
                    raise ValueError('Formal training requires the completed minimal real-input smoke.')
            train(p, [1,2], 'both')
        if stage in ('fit','all'):
            current_smoke(p)
        if stage == 'cross-predict':
            from scripts.train_pipeline_round15 import cross_predict
            for g in (1,2):
                cross_predict(p['preparation'],p['training'],g)
        if stage in ('fit','all'):
            command('fit-screening','scripts.fit_pipeline_round15',['--preparation',p['preparation'],'--training',p['training'],
                    '--fitting',p['fitting'],'--groups',1,2])
            command('audit-training-screening','scripts.audit_pipeline_round15',['training','--preparation',p['preparation'],
                    '--training',p['training'],'--output',p['audits']/'training-screening'])
            command('audit-fit-screening','scripts.audit_pipeline_round15',['fit','--fitting',p['fitting'],
                    '--output',p['audits']/'fit-screening'])
        if stage in ('screen','all'):
            command('evaluate-screening','scripts.evaluate_pipeline_round15',['--preparation',p['preparation'],
                    '--training',p['training'],'--fitting',p['fitting'],'--evaluation',p['evaluation'],'--groups',1,2])
            command('audit-screening','scripts.audit_pipeline_round15',['evaluation','--evaluation',p['evaluation'],
                    '--fitting',p['fitting'],'--domains','selection','--output',p['audits']/'screening'])
            command('replay-screening','scripts.audit_pipeline_round15',['replay','--preparation',p['preparation'],
                    '--training',p['training'],'--evaluation',p['evaluation'],'--fitting',p['fitting'],
                    '--domains','selection','--output',p['audits']/'replay-screening'])
            command('select','scripts.select_pipeline_round15',['--preparation',p['preparation'],'--training',p['training'],
                    '--fitting',p['fitting'],'--evaluation',p['evaluation'],'--output',p['selection']])
            chosen=completed(p['selection'])
            if not chosen['selected']:
                status.update(status='screening_stopped',reason=chosen['reason'],finished=now())
                write_json(status_path,status)
                if stage=='all':
                    return report(p,'screening_stopped')
                return status
        if stage in ('confirm','all'):
            recipe=read_json(p['selection']/'selection.json')['selected']
            if not recipe:
                raise ValueError('Screening stopped; confirmation is prohibited.')
            command('new-source','scripts.prepare_sources_round15',['--selection',p['selection']/'selection.json',
                    '--output',p['new_source']])
            source=completed(p['new_source'])
            if not source['source_gate_pass']:
                status.update(status='source_stopped',reason=source['reason'],finished=now())
                write_json(status_path,status)
                if stage=='all':
                    return report(p,'source_stopped')
                return status
            auxiliary=recipe.split('/')[0]
            if auxiliary!='original':
                train(p,[3,4,5],auxiliary)
            command('fit-confirmation','scripts.fit_pipeline_round15',['--preparation',p['preparation'],'--training',p['training'],
                    '--fitting',p['fitting'],'--groups',3,4,5,'--auxiliaries',auxiliary])
            command('audit-training-final','scripts.audit_pipeline_round15',['training','--preparation',p['preparation'],
                    '--training',p['training'],'--groups',1,2,3,4,5,'--output',p['audits']/'training-final'])
            command('audit-fit-final','scripts.audit_pipeline_round15',['fit','--fitting',p['fitting'],
                    '--groups',1,2,3,4,5,'--output',p['audits']/'fit-final'])
            seal_path=seal(p,recipe)
            domains=['stl-new','cinic-valid','stl','cifar-clean',*[f'{c}-{s}' for c in CORRUPTIONS for s in SEVERITIES]]
            command('evaluate-confirmation','scripts.evaluate_pipeline_round15',['--preparation',p['preparation'],'--training',p['training'],
                    '--fitting',p['fitting'],'--evaluation',p['evaluation'],'--groups',1,2,3,4,5,'--domains',*domains,
                    '--auxiliaries',auxiliary,'--new-source',p['new_source'],'--seal',seal_path])
            command('audit-confirmation','scripts.audit_pipeline_round15',['evaluation','--evaluation',p['evaluation'],
                    '--fitting',p['fitting'],'--domains',*domains,'--output',p['audits']/'confirmation'])
            command('real-replay','scripts.audit_pipeline_round15',['replay','--preparation',p['preparation'],
                    '--training',p['training'],'--evaluation',p['evaluation'],'--fitting',p['fitting'],
                    '--domains','stl-new','cinic-valid','stl','cifar-clean','gaussian_noise-3',
                    '--output',p['audits']/'real-replay'])
            command('analysis','scripts.analyze_pipeline_round15',['--evaluation',p['evaluation'],'--selection',p['selection']/'selection.json',
                    '--output',p['analysis']])
            command('audit-statistics','scripts.audit_pipeline_round15',['statistics','--evaluation',p['evaluation'],
                    '--analysis',p['analysis'],'--output',p['audits']/'statistics'])
        if stage in ('time','all'):
            if not (p['confirmation']/'pre-scoring-seal.json').exists() or not (p['analysis']/'summary.json').exists():
                raise ValueError('Formal cost requires a sealed, completed five-seed confirmation and analysis.')
            command('cost','scripts.benchmark_pipeline_round15',['run','--training',p['training'],'--fitting',p['fitting'],
                    '--selection',p['selection']/'selection.json','--output',p['cost']])
            command('audit-cost','scripts.audit_cost_round15',['--cost',p['cost'],'--training',p['training'],
                    '--fitting',p['fitting'],'--output',p['audits']/'cost'])
        if stage=='audit':
            command('audit-screening','scripts.audit_pipeline_round15',['evaluation','--evaluation',p['evaluation'],
                    '--fitting',p['fitting'],'--domains','selection','--output',p['audits']/'screening'])
        if stage=='report':
            chosen=completed(p['selection'])
            terminal='screening_stopped' if not chosen['selected'] else 'source_stopped' if (
                (p['new_source']/'summary.json').exists() and not completed(p['new_source'])['source_gate_pass']) else 'completed'
            return report(p,terminal)
        if stage=='all':
            return report(p,'completed')
        status.update(status='stage_complete',finished=now())
        write_json(status_path,status)
        return status
    except Exception as error:
        write_json(p['execution']/f'failure-{time.time_ns()}.json',{'stage':stage,'type':type(error).__name__,
                   'message':str(error),'timestamp':now(),'formal_negative_results_retained':True})
        status.update(status='technical_failure',error=str(error),finished=now())
        write_json(status_path,status)
        raise


def report(p, terminal):
    preserve_round14(p['execution'])
    command('report','scripts.report_pipeline_round15',['--base',BASE,'--suffix',p['execution'].name.removeprefix('execution-'),
            '--terminal',terminal])
    return read_json(p['execution']/'status.json')


class ExecutionLock:
    def __init__(self,folder):
        self.folder=folder
        self.path=folder/'process-lock.json'

    def __enter__(self):
        self.folder.mkdir(parents=True,exist_ok=True)
        if self.path.exists():
            old=read_json(self.path)
            shell=shutil.which('pwsh') or shutil.which('powershell')
            probe=subprocess.run([shell,'-NoProfile','-Command',
                f"$ErrorActionPreference='Stop'; $p=Get-Process -Id {int(old['pid'])} -ErrorAction SilentlyContinue; if ($p) {{'alive'}} else {{'gone'}}"],
                capture_output=True,text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            if probe.returncode or probe.stdout.strip()!='gone':
                raise RuntimeError('A round15 continuation is still running or its state cannot be verified; refusing duplicate execution.')
            retained=self.folder/f'stale-lock-{old["pid"]}-{time.time_ns()}.json'
            retained.write_bytes(self.path.read_bytes())
            self.path.unlink()
        with self.path.open('x',encoding='utf-8') as handle:
            json.dump({'pid':os.getpid(),'started':now()},handle)
        return self

    def __exit__(self,*exc):
        if self.path.exists() and read_json(self.path)['pid']==os.getpid():
            self.path.unlink()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','cross-predict','train','fit','screen','confirm','time','audit','report','all'))
    parser.add_argument('--suffix',default='20261124')
    args=parser.parse_args()
    with ExecutionLock(layout(args.suffix)['execution']), WakeGuard():
        print(execute(args.stage,args.suffix),flush=True)
