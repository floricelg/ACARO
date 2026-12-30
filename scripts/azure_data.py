"""Read the Azure Public Dataset V1 exports as streams (no pandas required)."""
import csv
import gzip
import hashlib
import heapq
import math

VM = 'trace_data_vmtable_vmtable.csv.gz'
CPU = 'trace_data_vm_cpu_readings_vm_cpu_readings-file-{}-of-125.csv.gz'
STEP = 300

def _data_file(folder, name):
    """Use the original gzip file when both formats are present."""
    gz = folder / name
    plain = gz.with_suffix('')
    if gz.is_file():
        return gz
    if plain.is_file():
        return plain
    raise ValueError(f'În {folder} lipsește {plain.name} sau {gz.name}.')


def _open_trace(path):
    """Detect compression by content, including files with a misleading suffix."""
    with open(path, 'rb') as raw:
        compressed = raw.read(2) == bytes((31, 139))
    opener = gzip.open if compressed else open
    return opener(path, 'rt', newline='', encoding='utf-8-sig')


def check_files(folder, parts):
    paths = [folder / 'schema.csv', _data_file(folder, VM)]
    paths.extend(_data_file(folder, CPU.format(i)) for i in range(1, parts + 1))
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        raise ValueError(f'În {folder} lipsesc: ' + ', '.join(missing))
    with paths[0].open(encoding='utf-8-sig', newline='') as src:
        fields = {(r['filepattern'].split('/')[0], int(r['field_number'])): r['content'].strip().lower()
                  for r in csv.DictReader(src)}
    expected = {'vmtable': {1: 'vm id', 10: 'vm virtual core count', 11: 'vm memory (gb)'},
                'vm_cpu_readings': dict(enumerate(['timestamp','vm id','min cpu','max cpu','avg cpu'], 1))}
    if any(fields.get((table, i)) != label for table, names in expected.items()
           for i, label in names.items()):
        raise ValueError('Schema nu corespunde Azure V1. Verifică dacă ai pus schema V2 din greșeală.')
    return paths[1], paths[2:]

def select_initial(path, count, seed):
    # Choose from the first observed instant only, without looking at future uptime.
    ids = set()
    with _open_trace(path) as f:
        for line in f:
            ts, vm, _ = line.split(',', 2)
            if int(ts) != 0:
                break
            ids.add(vm)
    if not ids:
        raise ValueError('Fișierul CPU 1 trebuie să înceapă la secunda 0.')
    def key(vm):
        return hashlib.sha256(f'{seed}|{vm}'.encode()).digest()
    return heapq.nsmallest(count, ids, key=key), len(ids)

def read_cpu(paths, selected):
    series = {vm: {} for vm in selected}
    report = []
    for path in paths:
        print('Citesc', path.name, flush=True)
        kept = invalid = duplicate = total = 0
        start = end = None
        with _open_trace(path) as f:
            for line in f:
                ts, vm, values = line.split(',', 2)
                total += 1
                t = int(ts)
                start = t if start is None else min(t, start)
                end = t if end is None else max(t, end)
                if vm not in series:
                    continue
                try:
                    lo, hi, avg = map(float, values.split(','))
                except ValueError:
                    invalid += 1
                    continue
                if t < 0 or t % STEP or not (0 <= lo <= avg + 1e-5 and
                        avg - 1e-5 <= hi <= 100 and 0 <= avg <= 100 and lo <= hi):
                    invalid += 1
                    continue
                row = (lo, hi, avg)
                if t in series[vm]:
                    if series[vm][t] != row:
                        raise ValueError(f'Două citiri diferite pentru aceeași VM la secunda {t}.')
                    duplicate += 1
                    continue
                series[vm][t] = row
                kept += 1
        if not total:
            raise ValueError(f'Fișier gol: {path.name}')
        report.append(dict(file=path.name, rows=total, start_s=start, end_s=end,
                           selected_rows=kept, invalid_selected=invalid, duplicates_selected=duplicate))
    return series, report

def read_specs(path, selected):
    # Ignore all lifetime CPU summaries, deletion times and classifications.
    specs = {}
    wanted = set(selected)
    print('Verific configurațiile VM...', flush=True)
    with _open_trace(path) as f:
        for line in f:
            vm, _, rest = line.partition(',')
            if vm not in wanted:
                continue
            _, cores, memory = rest.rstrip().rsplit(',', 2)
            try:
                pair = int(cores), float(memory)
            except ValueError:
                continue
            if min(pair) > 0 and math.isfinite(pair[1]):
                specs[vm] = pair
    return specs
