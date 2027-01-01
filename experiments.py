"""Six distinct >=30-epoch configurations: baseline plus controlled ablations."""
import argparse
import subprocess
import sys
import csv
import json
import tempfile
from pathlib import Path

def main(argv=()):
    parser = argparse.ArgumentParser(description='Run the six visual similarity experiments.')
    parser.add_argument('--overwrite', action='store_true',
                        help='Allow existing experiment output directories to be reused')
    parser.add_argument('--out-root', type=Path,
                        help='Write all jobs and the summary under this directory')
    args = parser.parse_args(argv)
    project = Path(__file__).resolve().parent
    output_root = args.out_root.resolve() if args.out_root else project / 'runs'
    jobs = [('baseline',[])]
    jobs += [(f'margin_{m}',['--margin',str(m)]) for m in (0.1,0.5)]
    jobs += [(f'dim_{d}',['--dim',str(d)]) for d in (64,256)]
    jobs += [('random',['--mining','random'])]
    # 0.3/128/hard is reused from baseline, avoiding redundant runs.
    # Six distinct jobs cover all requested ablation values.
    existing = [output_root / name for name, _ in jobs
                if (output_root / name).exists()]
    summary = output_root / 'results.csv'
    if summary.exists():
        existing.append(summary)
    if existing and not args.overwrite:
        parser.error('Experiment output already exists: ' + ', '.join(str(p) for p in existing)
                     + '. Use --overwrite to reuse these directories.')
    for name,flags in jobs:
        subprocess.run([sys.executable, str(project / 'train.py'), '--epochs', '30', '--lr', '0.0001',
                        '--out', str(output_root / name)] + flags + (['--overwrite'] if args.overwrite else []),
                       check=True, cwd=project)
    rows = []
    for name,_ in jobs:
        r = json.loads((output_root / name / 'results.json').read_text(encoding='utf-8'))
        c = r['config']
        rows.append({'run':name,'lr':c['lr'],'batch_size':r['batch_size'],'margin':c['margin'],
                     'dim':c['dim'],'mining':c['mining'],'optimizer':c['optimizer'],
                     'val_triplet_accuracy':r['val_triplet_accuracy'],**r['test']})
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', newline='', dir=summary.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(summary)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    main(sys.argv[1:])
