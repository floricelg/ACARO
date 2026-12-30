"""Export ACARO experimental tables from the published result archives.
No training, network access or third-party packages are required.
"""
from pathlib import Path, PurePosixPath
import csv
import io
import zipfile

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
OUT = ROOT / 'tables'
LABELS = {'Static_100': 'Static 100%', 'QB_direct': 'QB direct',
          'QB_prag': 'QB band', 'Arbori_fara_corectie': 'Trees without correction',
          'ACARO_v3': 'ACARO', 'Rolling_quantile': 'Rolling quantile',
          'Rolling_max': 'Rolling max'}

def main():
    OUT.mkdir(exist_ok=True)
    manifest = []
    def export(data, relative, source):
        rows = list(csv.reader(io.StringIO(data.decode('utf-8-sig'))))
        if not rows:
            raise ValueError(f'Empty CSV: {source}')
        target = OUT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('w', encoding='utf-8', newline='') as f:
            csv.writer(f).writerows(rows)
        manifest.append([relative.as_posix(), source, len(rows)-1])
    for name in ['bootstrap.csv','fixed_policy_sensitivity.csv','per_day.csv',
                 'per_vm.csv','reproduced.csv','validation.csv']:
        export((RESULTS/name).read_bytes(), Path('primary')/name, name)
    for name in ['ACARO_v4_v5_results.zip','ACARO_v6_results.zip','ACARO_v7_results.zip']:
        with zipfile.ZipFile(RESULTS/name) as archive:
            for member in sorted(archive.namelist()):
                path = PurePosixPath(member.replace(chr(92), '/'))
                if path.suffix.lower() != '.csv':
                    continue
                if path.is_absolute() or '..' in path.parts or ':' in str(path):
                    raise ValueError(f'Unsafe archive path: {member}')
                export(archive.read(member), Path(name.removesuffix('.zip'), *path.parts), name+'::'+str(path))
    source = OUT/'ACARO_v4_v5_results'/'supplementary_v5'/'test_comparison.csv'
    with source.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    baseline = next(float(r['loss_total']) for r in rows if r['model']=='Static_100')
    with (OUT/'benchmark_summary.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['Policy','Windows','Mean total penalty','Mean CPU penalty','Deficit frequency (%)','Change frequency (%)','Mean capacity (%)','Penalty reduction vs static (%)'])
        for r in sorted(rows,key=lambda r:float(r['loss_total'])):
            w.writerow([LABELS.get(r['model'],r['model']),r['n'],r['loss_total'],r['loss_cpu'],r['deficit_pct'],r['change_pct'],r['mean_capacity_pct'],(1-float(r['loss_total'])/baseline)*100])
    manifest.append(['benchmark_summary.csv','Derived from supplementary_v5/test_comparison.csv',len(rows)])
    with (OUT/'manifest.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['output','source','data_rows']); w.writerows(manifest)
    print(f'Generated {len(manifest)} CSV tables and manifest in {OUT}')

if __name__ == '__main__':
    main()
