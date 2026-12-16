"""Run the published dependency graph, checking the provenance and content of cached stages."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
TARGETS = 'all prepare baseline sparsity interactions predictions model_comparison cases robustness high_dimensional appendix test'.split()


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def signature(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def code_version():
    files = [p for folder in ['src', 'paper', 'environment', 'experiments']
             for p in (ROOT/folder).rglob('*')
             if p.suffix in {'.R', '.py', '.cpp', '.txt', '.csv'} or p.name == 'workflow.json']
    return signature({str(p.relative_to(ROOT)): digest(p) for p in files})


def ordered(graph, target):
    result = []
    def visit(name):
        if name not in result:
            for dep in graph[name]['needs']:
                visit(dep)
            result.append(name)
    visit(target)
    return result


def workspace(dest):
    if not dest:
        return ROOT
    dest = dest.resolve()
    if dest.is_relative_to(ROOT) and not dest.is_relative_to(ROOT/'runs'):
        raise ValueError('独立复算目录请选择项目以外或 runs/ 下的新子目录')
    marker = dest/'.ap-replication' 
    if not marker.exists():
        dest.mkdir(parents=True, exist_ok=True)
        if any(dest.iterdir()):
            raise ValueError('独立复算需要空目录')
        marker.write_text(str(ROOT))
    if marker.read_text() != str(ROOT):
        raise ValueError('复算目录属于另一套输入')
    for name in ['src', 'tests', 'environment', 'paper', 'experiments']:
        shutil.copytree(ROOT/name, dest/name, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
    if not (dest/'original').exists():
        (dest/'original').symlink_to(ROOT/'original')
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=['list', *TARGETS], nargs='?', default='all')
    parser.add_argument('--plan', action='store_true')
    parser.add_argument('--work-dir', type=Path, help='从作者输入开始的独立目录，重复指定可恢复')
    args = parser.parse_args()
    graph = json.loads((ROOT/'experiments/workflow.json').read_text())
    if args.target == 'list':
        print(' '.join(TARGETS))
        return
    order = ordered(graph, args.target)
    if args.plan:
        for stage in order:
            print(stage, *(' '.join(cmd) for cmd in graph[stage]['commands']), sep='\n  ')
        return
    needs_r = any(cmd[0] == 'Rscript' for name in order for cmd in graph[name]['commands'])
    if needs_r and not os.environ.get('AP_RSCRIPT'):
        parser.error('需要 Rscript，可设置 AP_RSCRIPT')
    root = workspace(args.work_dir)
    os.environ['AP_INDEPENDENT_BUILD'] = str(int(root != ROOT))
    runs = root/'runs'
    runs.mkdir(exist_ok=True)
    lock = (runs/'.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX)
    for path in ['results/tables','results/figures','data/cache/reference','data/cache/cross_sections']:
        (root/path).mkdir(exist_ok=True, parents=True)
    logdir = Path(tempfile.mkdtemp(prefix=datetime.now().strftime('%Y%m%d-%H%M%S-'), dir=runs))
    print(logdir, flush=True)
    version = code_version()
    with (ROOT/'environment/original_sha256.csv').open() as f:
        for row in csv.DictReader(f):
            if digest(root/row['path']) != row['sha256']:
                raise ValueError('作者输入与发布版本不一致 '+row['path'])
    released = json.loads((ROOT/'environment/release_cache.json').read_text())
    shipped = (ROOT/'environment/release_version').read_text().strip()
    state_file = runs/'checkpoints.json'
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    reference = {}
    versions = {}
    with (logdir/'stages.tsv').open('w', buffering=1) as journal:
        for name in order:
            step = graph[name]
            keys = step['products']
            expected = {p: released[p] for p in keys}
            parents = [versions[d] for d in step['needs']]
            token = signature([version, parents, name])
            ref_token = signature([shipped,[reference[d] for d in step['needs']],name])
            reference[name] = signature([ref_token, expected])
            record = state.get(name, {})
            if record.get('token') == token:
                expected = record['files']
            elif token != ref_token:
                expected = {}
            found = {p: digest(root/p) for p in keys if (root/p).is_file()}
            if keys and expected == found and len(found) == len(keys):
                versions[name] = signature([token, found])
                print(name, 'verified-cache', sep='\t', file=journal)
                continue
            print(name, 'running', sep='\t', file=journal)
            # Some legacy fitters skip on file existence. Quarantine the previous
            # stage generation together, including interrupted writes, before retry.
            for p in found:
                dest = logdir/'previous'/p
                dest.parent.mkdir(exist_ok=True, parents=True)
                (root/p).rename(dest)
            with (logdir/(name+'.log')).open('w') as out:
                for cmd in step['commands']:
                    exe = {'python':sys.executable,'Rscript':os.environ.get('AP_RSCRIPT')}.get(cmd[0],cmd[0])
                    print('$', *cmd, file=out, flush=True)
                    run = subprocess.run([exe,*cmd[1:]],cwd=root,stdout=out,stderr=subprocess.STDOUT)
                    if run.returncode:
                        print(name, 'failed', run.returncode, sep='\t', file=journal)
                        raise SystemExit(f'{name} 失败，详见 {out.name}')
            found = {p:digest(root/p) for p in keys}
            versions[name] = signature([token, found])
            state[name] = dict(token=token,files=found)
            tmp = state_file.with_suffix('.tmp')
            tmp.write_text(json.dumps(state))
            tmp.replace(state_file)
            print(name, 'passed', sep='\t', file=journal)
    print(args.target, 'OK', flush=True)


if __name__ == '__main__':
    main()
