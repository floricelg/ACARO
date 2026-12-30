"""Pregătește Microsoft Azure Public Dataset V1 pentru studiul CPU.

Reluare până la partea 32 din terminalul proiectului:
python prepare_30days_v2.py --download --end-part 32
python prepare_30days_v2.py --status

Reia aceeași bază. Face o singură copie înainte de trecerea la v2.
Cheia este (secundă, VM). Copiile numerice identice se numără o dată.
Pentru valori diferite se păstrează variantele în conflict_cpu și se
exclude cheia din obs. Nu se inventează valori CPU. Vedeți duplicate.csv.
Pentru continuare utilizați această versiune, inclusiv după întreruperi.
Date Microsoft, CC BY 4.0, Azure Public Dataset V1, 2017.
https://github.com/Azure/AzurePublicDataset/blob/master/AzurePublicDatasetV1.md
Citați Cortez et al., Resource Central, SOSP 2017, DOI 10.1145/3132747.3132772.
"""
import argparse
import csv
import gzip
import hashlib
import http.client
import json
import math
import os
import shutil
import sqlite3
import sys
import time
import urllib.request
from contextlib import closing, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "run_outputs" / "AzureV1_30days_1000"
BASE = "https://github.com/Azure/AzurePublicDataset/releases/download/dataset-v1/"
VM = "trace_data_vmtable_vmtable.csv.gz"
CPU = "trace_data_vm_cpu_readings_vm_cpu_readings-file-{}-of-125.csv.gz"
COUNT, SEED, DAY = 1000, 13, 86400
SPLITS = [("pilot_01",0,1), ("train_02_14",1,14), ("validation_15_21",14,21),
          ("test_22_30",21,30)]
# SHA-256 pentru versiunile extrase, în formatul CSV original Microsoft.
PLAIN_TABLE = "c08be06dcdb71a443331d97f080ca040f10134071c9b630d4af9ec0b833ca34a"
PLAIN_CPU1 = "57a5a91107e95f1d7f86830b7f658ce9f3814e72640f008e5c724da35efe0f1f"
GZ_TABLE = "721af8726278cbc472776677f867815bffad31bfe57638016a8d84e960bf425a"

def say(*args):
    print(*args, flush=True)

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(2**20), b""):
            h.update(buf)
    return h.hexdigest()

def local(name):
    for p in (DATA / name, (DATA / name).with_suffix("")):
        if p.is_file():
            return p
    return None

def is_gz(p):
    with p.open("rb") as f:
        return f.read(2) == b"\x1f\x8b"

def records(path):
    return gzip.open(path, "rb") if is_gz(path) else path.open("rb", buffering=2**20)

def verify(p, zipped, plain=None):
    packed = is_gz(p)
    digest = sha(p)
    expected = zipped if packed else plain
    if expected is not None and digest != expected:
        raise ValueError(f"{p.name} diferă de originalul Microsoft V1. Verifică versiunea și dacă ai modificat fișierul.")
    if not packed and expected is None:
        raise ValueError(f"Pentru partea {p.name} folosește arhiva originală .csv.gz pentru verificarea integrității.")
    return digest

def init_cohort():
    schema = DATA/"schema.csv"
    table, first = local(VM), local(CPU.format(1))
    if not (schema.is_file() and table and first):
        raise ValueError("În data sunt necesare schema.csv, vmtable și primul fișier CPU V1 (.csv sau .csv.gz).")
    if "vm virtual core count,integer" not in schema.read_text(encoding="utf-8-sig").lower():
        raise ValueError("Schema nu este cea a setului Azure V1.")
    verify(table,GZ_TABLE,PLAIN_TABLE)
    verify(first,ASSETS[1][1],PLAIN_CPU1)
    pool=set()
    with records(first) as f:
        for line in f:
            ts,vm,_=line.split(b",",2)
            if ts!=b"0":
                break
            pool.add(vm)
    if len(pool)!=143104:
        raise ValueError(f"Lotul inițial are {len(pool)} VM. Verifică partea 1.")
    prefix = f"{SEED}|".encode()
    cohort=sorted(pool,key=lambda vm: hashlib.sha256(prefix+vm).digest())[:COUNT]
    mapping={vm:i for i,vm in enumerate(cohort)}
    specs={}
    with records(table) as f:
        for line in f:
            vm,_,rest=line.partition(b",")
            if vm in mapping:
                _,cores,ram=rest.rstrip().rsplit(b",",2)
                specs[vm]=(int(cores),float(ram))
    if len(specs)!=COUNT:
        raise ValueError("Configurații VM incomplete.")
    return [(mapping[vm],vm.decode('ascii'),*specs[vm]) for vm in cohort]

@contextmanager
def lock():
    # Blocarea la nivelul sistemului de operare se eliberează și după o întrerupere.
    with (OUT/"run.lock").open("a+b") as f:
        if f.tell()==0:
            f.write(b"x")
            f.flush()
        f.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("O altă rulare este activă. Păstrează un singur proces.") from exc
        yield

def download(i):
    name=CPU.format(i)
    p=OUT/f"download_{i:03d}.part"
    size, expected=ASSETS[i]
    for attempt in range(1,5):
        try:
            pos=p.stat().st_size if p.exists() else 0
            if pos>size:
                p.unlink()
                pos=0
            if pos<size:
                headers={"User-Agent":"AzureV1-study/1.0", "Accept-Encoding":"identity"}
                if pos:
                    headers["Range"]=f"bytes={pos}-"
                req=urllib.request.Request(BASE+name,headers=headers)
                with urllib.request.urlopen(req,timeout=150) as r:
                    if r.status==200:
                        pos=0
                    elif r.status!=206 or not r.headers.get("Content-Range","").startswith(f"bytes {pos}-"):
                        raise OSError("Răspuns HTTP incompatibil cu reluarea.")
                    with p.open("ab" if pos else "wb") as target:
                        milestone=pos//100_000_000
                        while True:
                            block=r.read(1024*1024)
                            if not block:
                                break
                            if target.tell()+len(block)>size:
                                raise ValueError("Fișierul depășește dimensiunea oficială.")
                            target.write(block)
                            if target.tell()//100_000_000>milestone:
                                milestone+=1
                                say(f"  Descărcat {target.tell()/1e6:.0f}/{size/1e6:.0f} MB")
            if p.stat().st_size!=size:
                raise OSError("Descărcare incompletă.")
            if sha(p)!=expected:
                p.unlink()
                raise OSError("Suma SHA-256 nu corespunde.")
            return p
        except (OSError,http.client.HTTPException) as exc:
            if attempt==4:
                raise
            say(f"  Încercarea {attempt} a eșuat ({exc}). Reiau automat.")
            time.sleep(2**attempt)
    raise RuntimeError("Descărcare eșuată")

def init_db(con):
    con.execute("PRAGMA cache_size=-32768")
    con.executescript("""
        CREATE TABLE IF NOT EXISTS vm(id INTEGER PRIMARY KEY, label TEXT UNIQUE, cores INTEGER, ram REAL);
        CREATE TABLE IF NOT EXISTS obs(t INTEGER, id INTEGER, lo REAL, hi REAL, avg REAL,
            PRIMARY KEY(t,id)) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS done(part INTEGER PRIMARY KEY, digest TEXT, total INTEGER,
            kept INTEGER, invalid INTEGER, outside INTEGER);
    """)
    if con.execute("SELECT COUNT(*) FROM vm").fetchone()[0]==0:
        say("Verific V1 și selectez 1.000 de VM prezente la secunda 0...")
        cohort=init_cohort()
        with con:
            con.executemany("INSERT INTO vm VALUES(?,?,?,?)",cohort)
    keys={vm.encode("ascii"):i for i,vm in con.execute("SELECT id,label FROM vm")}
    if len(keys)!=COUNT:
        raise ValueError("Selecția din baza de lucru este incompletă.")
    return keys

def setup_v2(con):
    # Copia de siguranță este creată înainte de prima modificare a bazei v1.
    migrated = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='audit_cpu'").fetchone()
    if not migrated and con.execute("SELECT 1 FROM done LIMIT 1").fetchone():
        backup=OUT/"checkpoint_before_v2.sqlite3"
        if backup.exists():
            backup=OUT/f"checkpoint_before_v2_{time.time_ns()}.sqlite3"
        temp=backup.with_suffix(".sqlite3.tmp")
        if temp.exists():
            raise ValueError(f"Fișier de backup temporar deja prezent: {temp}. Mută-l separat și reia.")
        say("Fac o copie a bazei înainte de actualizare...",backup.name)
        with closing(sqlite3.connect(temp)) as target:
            con.backup(target)
            if target.execute("PRAGMA quick_check").fetchone()!=("ok",):
                raise ValueError("Copia bazei nu a trecut verificarea SQLite.")
        temp.rename(backup)
    con.executescript("""
        CREATE TABLE IF NOT EXISTS conflict_cpu(
            t INTEGER, id INTEGER, lo REAL, hi REAL, avg REAL,
            detected_part INTEGER, reason TEXT
        );
        CREATE INDEX IF NOT EXISTS ix_conflict_cpu ON conflict_cpu(t,id);
        CREATE TABLE IF NOT EXISTS audit_cpu(
            part INTEGER PRIMARY KEY, valid_rows INTEGER, identical_copies INTEGER,
            new_conflicts INTEGER, already_conflicted INTEGER, net_rows INTEGER
        );
    """)

def ingest(con,i,path,digest,keys):
    total=invalid=outside=kept=0
    blocked=set(con.execute("SELECT DISTINCT t,id FROM conflict_cpu"))
    identical=conflicts=blocked_rows=valid=0
    with con, records(path) as f:
        # Tranzacția acoperă tot fragmentul, inclusiv auditul și tabela done.
        if not con.in_transaction:
            con.execute("BEGIN IMMEDIATE")
        cur=con.cursor()
        for line in f:
            total+=1
            ts, vm, values = line.split(b",",2)
            idx=keys.get(vm)
            if idx is None:
                continue
            t=int(ts)
            if not (0<=t<30*DAY):
                outside+=1
                continue
            try:
                lo,hi,avg=map(float,values.split(b","))
                if not (t%300==0 and 0<=lo<=hi<=100 and 0<=avg<=100 and lo-1e-5<=avg<=hi+1e-5):
                    raise ValueError()
            except ValueError:
                invalid+=1
                continue
            valid+=1
            key=(t,idx)
            values=(lo,hi,avg)
            if key in blocked:
                blocked_rows+=1
                cur.execute("INSERT INTO conflict_cpu VALUES(?,?,?,?,?,?,?)",(*key,*values,i,"later"))
                continue
            cur.execute("INSERT INTO obs VALUES(?,?,?,?,?) ON CONFLICT(t,id) DO NOTHING",(*key,*values))
            if cur.rowcount==1:
                kept+=1
                continue
            previous=cur.execute("SELECT lo,hi,avg FROM obs WHERE t=? AND id=?",key).fetchone()
            if previous is None:
                raise ValueError("Cheia duplicată nu a putut fi verificată.")
            if previous==values:
                identical+=1
                continue
            # Reținem inclusiv citirea existentă. detected_part indică detectarea,
            # nu neapărat fișierul de proveniență al citirii anterioare.
            cur.executemany("INSERT INTO conflict_cpu VALUES(?,?,?,?,?,?,?)",
                            [(*key,*previous,i,"previous"),(*key,*values,i,"different")])
            cur.execute("DELETE FROM obs WHERE t=? AND id=?",key)
            kept-=1
            conflicts+=1
            blocked.add(key)
        if total!=(10_000_000 if i<125 else 6_539_221):
            raise ValueError(f"Număr de rânduri neașteptat în partea {i}: {total}.")
        if valid!=kept+identical+2*conflicts+blocked_rows:
            raise ValueError("Audit inconsistent. Anulez partea curentă.")
        cur.execute("INSERT INTO audit_cpu VALUES(?,?,?,?,?,?)",
                    (i,valid,identical,conflicts,blocked_rows,kept))
        con.execute("INSERT INTO done VALUES (?,?,?,?,?,?)",(i,digest,total,kept,invalid,outside))
    say(f"  Copii identice: {identical}. Chei cu valori diferite excluse acum: {conflicts}. Alte citiri excluse: {blocked_rows}.")
    return kept

def report(con):
    parts=[dict(zip(["part","sha256","source_rows","selected","invalid_selected","outside_period_selected"],row))
           for row in con.execute("SELECT * FROM done ORDER BY part")]
    info=dict(dataset="Microsoft Azure Public Dataset V1",source=BASE,seed=SEED,initial_pool=143104,
              vm_count=COUNT,selection="First 1000 by SHA256(13|VM) at t=0. No lifetime-based selection.",
              split_days_inclusive={s:[a+1,b] for s,a,b in SPLITS},completed=len(parts),
              selected_rows=sum(p["selected"] for p in parts),parts=parts)
    info["selected_definition"]="Net change in usable rows per part. v1 parts were unique on successful import."
    audit=list(con.execute("SELECT * FROM audit_cpu ORDER BY part"))
    info["identical_copies"]=sum(r[2] for r in audit)
    info["conflicting_keys"]=sum(r[3] for r in audit)
    info["additional_conflicted_rows"]=sum(r[4] for r in audit)
    info["policy"]="One copy of numerically identical (lo,hi,avg). Conflicting keys excluded and archived in conflict_cpu."
    for table,query in [
        ("duplicate","SELECT * FROM audit_cpu ORDER BY part"),
        ("conflicte","SELECT * FROM conflict_cpu ORDER BY t,id,rowid")]:
        filename=OUT/(table+".csv")
        tmp=filename.with_suffix(".csv.tmp")
        with tmp.open("w",encoding="utf-8-sig",newline="") as stream:
            writer=csv.writer(stream)
            cur=con.execute(query)
            writer.writerow([c[0] for c in cur.description])
            writer.writerows(cur)
        tmp.replace(filename)
    write_json(OUT/"progress.json",info)
    return info

def write_json(path, obj):
    tmp=path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")
    tmp.replace(path)

def export(con, splits=SPLITS):
    # Se exportă cronologic, fără a evalua modele sau indicatori pe test.
    specs={i:(vm,cores,ram) for i,vm,cores,ram in con.execute("SELECT * FROM vm")}
    meta={}
    for label,a,b in splits:
        path=OUT/(label+".csv")
        temp=path.with_suffix(".csv.tmp")
        count=0
        stamps=set()
        members=set()
        say("Export",path.name)
        with temp.open("w",encoding="utf-8-sig",newline="") as stream:
            w=csv.writer(stream)
            w.writerow(["vm_id","seconds","vcpus","ram_gb","cpu_min","cpu_max","cpu_avg"])
            for t,idx,lo,hi,avg in con.execute("SELECT * FROM obs WHERE t>=? AND t<? ORDER BY t,id",
                                                (a*DAY,b*DAY)):
                vm,c,m=specs[idx]
                w.writerow((vm,t,c,m,lo,hi,avg))
                count+=1
                stamps.add(t)
                members.add(idx)
        if not count:
            raise ValueError(f"Lipsesc date din {label}.")
        temp.replace(path)
        meta[label]=dict(rows=count,vm_count=len(members),observed_times=len(stamps),
                         missing_times=(b-a)*288-len(stamps),sha256=sha(path))
    write_json(OUT/"export.json",meta)
    return meta

def run(end,permit):
    OUT.mkdir(parents=True,exist_ok=True)
    with lock(),closing(sqlite3.connect(OUT/"checkpoint.sqlite3")) as con:
        keys=init_db(con)
        setup_v2(con)
        if con.execute("SELECT COUNT(*) FROM obs").fetchone()[0]!=con.execute("SELECT COALESCE(SUM(kept),0) FROM done").fetchone()[0]:
            raise ValueError("Numărul de citiri nu corespunde părților finalizate. Baza nu va fi completată.")
        done={x[0] for x in con.execute("SELECT part FROM done")}
        todo=[i for i in range(1,end+1) if i not in done]
        pending=0
        for i in todo:
            if local(CPU.format(i)):
                continue
            p=OUT/f"download_{i:03d}.part"
            size=ASSETS[i][0]
            received=p.stat().st_size if p.is_file() else 0
            pending+=size-received if received<=size else size
        free=shutil.disk_usage(OUT).free
        say(f"Finalizate: {len(done)}/125. Trafic estimat pentru comanda curentă: {pending/1e9:.2f} GB.")
        if pending and not permit:
            raise ValueError("Fișiere lipsă. Folosește --download doar dacă dorești transferul.")
        if free < (3_000_000_000 if end>1 else 100_000_000):
            raise ValueError("Spațiu liber insuficient. Pentru rularea extinsă lasă minimum 3 GB liberi.")
        for i in todo:
            start=time.monotonic()
            name=CPU.format(i)
            p=local(name)
            temporary=p is None
            if temporary:
                cache=OUT/f"download_{i:03d}.part"
                if cache.is_file() and cache.stat().st_size==ASSETS[i][0]:
                    say(f"[{i}/125] Verific fișierul deja descărcat...")
                    if not permit and sha(cache)!=ASSETS[i][1]:
                        raise ValueError("Fișier temporar invalid. Reia cu --download și --end-part.")
                else:
                    say(f"[{i}/125] Descarc din GitHub Microsoft...")
                if not permit:
                    if not cache.is_file() or cache.stat().st_size!=ASSETS[i][0]:
                        raise ValueError("Transferul necesită --download.")
                    p=cache
                else:
                    p=download(i)
                digest=ASSETS[i][1]
            else:
                say(f"[{i}/125] Folosesc {p.name}")
                digest=verify(p,ASSETS[i][1],PLAIN_CPU1 if i==1 else None)
            say("  Filtrez datele...")
            kept=ingest(con,i,p,digest,keys)
            if temporary:
                p.unlink()
            done.add(i)
            report(con)
            say(f"  Salvat partea {i}: {kept:,} citiri, {time.monotonic()-start:.0f} s.")
        info=report(con)
        if con.execute("SELECT COUNT(*) FROM obs").fetchone()[0]!=info["selected_rows"]:
            raise ValueError("Totalul real de citiri diferă de jurnal.")
        say(f"Total copii identice: {info['identical_copies']}. Total chei conflictuale excluse: {info['conflicting_keys']}.")
        say(f"Progres: {len(done)}/125. VM: {COUNT}. Citiri selectate: {info['selected_rows']:,}.")
        if len(done)==125:
            out=export(con)
            if sum(v["rows"] for v in out.values())!=info["selected_rows"]:
                raise ValueError("Numărul de citiri exportate diferă de cel din baza de date.")
            say("GATA. 30 de zile pregătite. Păstrează test_22_30.csv pentru evaluarea finală.")
        elif end==1:
            say("VERIFICARE LOCALĂ OK. Pentru continuare: python prepare_30days_v2.py --download")
        else:
            say("Etapa solicitată s-a încheiat. Poți continua cu --download.")
        say("Folder:",OUT)

def main():
    parser=argparse.ArgumentParser(description="Azure V1. Implicit verifică local doar partea 1.")
    parser.add_argument("--download",action="store_true",help="Descarcă fragmentele lipsă până la 125 sau --end-part.")
    parser.add_argument("--end-part",type=int,help="Oprire după fragmentul indicat (1–125).")
    parser.add_argument("--status",action="store_true",help="Doar starea din progress.json")
    args=parser.parse_args()
    if args.status:
        path=OUT/"progress.json"
        if path.exists():
            info=json.loads(path.read_text(encoding="utf-8"))
            say(f"Procesate: {info['completed']}/125. Citiri: {info['selected_rows']:,}.")
        else:
            say("Nicio parte finalizată încă.")
        return
    end=args.end_part if args.end_part is not None else (125 if args.download else 1)
    if not 1<=end<=125:
        parser.error("--end-part trebuie să fie între 1 și 125")
    try:
        run(end,args.download)
    except KeyboardInterrupt:
        parser.exit(130,"Oprit. Rulează aceeași comandă pentru reluare.\n")
    except (OSError,ValueError,sqlite3.Error,EOFError,http.client.HTTPException) as exc:
        parser.exit(1,f"Prelucrare oprită: {exc}\nPărțile finalizate rămân salvate.\n")

# Manifest GitHub Releases, Azure/AzurePublicDataset, dataset-v1.
ASSETS = {
    1: (674597280, '0604ccd1fbfc54451f053d84fd6a5977d1bc8472a6d734992b543024c8c5f510'),
    2: (674936128, 'c799785e094bc83ae02f5f339f5ab46549b07827fab7a3e15ee4a9d963ae8dca'),
    3: (675461202, 'c334ebde4d789d5417bc8677dcff935f89e23319df65e045be5930e6a1da3b68'),
    4: (675700953, '03815ca6b2cadcf1aa2593b5fd05065b4a7c537ee55a632a6eb8828a0bf2b0f4'),
    5: (674887101, '416632742aa3ed100116da5657b0a45fb9050a7b813c9c7f29bfb6c0df77cbbf'),
    6: (674968586, '56dcf20307916cb7002abc611a973e9a67d67a5cc26c47e484e1b42d19bcfe0f'),
    7: (675539942, 'b90eb4a74e1af21def853a5b667907066bc2c72db9cc031581cc120a6cd27cd7'),
    8: (675669428, '43d4e81f8274990c3cb0282175b341a5a9b05e316e090c49bce15ccf8b51b8d4'),
    9: (674958498, '3d2a4ebecd033916747d0c72d46d81f1e39fb8202df70dc7c8a17fd2a421232d'),
    10: (675126972, '1f99234f6eb67a14f397667ff6dc1c5176cc4bb11584a749b04fccc5bd86996d'),
    11: (675619217, '7bccab364c0ef171910d1577f78e9e6bfd1f7581b467dd95a5ad3225339dd4c7'),
    12: (675704582, 'a5abe8785fcd293083a79ecf41af04de022fe8669a8ba758e33546926b109922'),
    13: (674956385, '01df8b2a637f12b3ab3aa6aa674776ab4b08a8d2d264b76cf0dbead89ae1c348'),
    14: (675052973, '8ae7dad79a9c8447956b13ab99dd68df0e3a507dd033ecdaa5ef9962c79bd431'),
    15: (675541710, '07c24ef6f3cbf01b79e15d0524337d32d1f37d83bde986bb8e1ca2c37a126a2a'),
    16: (675781604, '7710fc07e2f78eb7929b27470e1b50c78caa2b3e6ba069b34f6ee7b0ae708f45'),
    17: (675187749, '54e0348b9084f3e617a5c2c377c9d8fd32181467b83beb09a901c5051de6d1df'),
    18: (674651191, 'eaa7a9a61a4599a923f1af45556b0d216cadea6ad1350bd2e87cce9b07ec2607'),
    19: (675137512, 'ff8058114aa309104c50872bc2adc1a159e2d62c3e89926884691990e7c3fabe'),
    20: (675606361, '17274734891b6e64b3b5950b3ea869e09bac0c2ac5a563feb7451b63445b0853'),
    21: (674950537, '1180e68a36a99e8fce07ecb5660530a281a939c83b5b4a3a8dfff8bce3275663'),
    22: (674655407, '6dbc6ac62976ebeae39ce035bff4d8661085ba3f923029f1dddfbc1029e01073'),
    23: (675123023, '5144ec4d396d1c55824c136536aac1434d7c0a5a3e382aa239c70f6b23b2be3d'),
    24: (675519990, 'f1c451158ac25524af56581f08e375bdf51e99ed05d1b3cea2f551d68f0e2a1a'),
    25: (675198608, '8f0e63c3176c28a87c792722205a4a306d27cbd054338f570e957fd7da1a5281'),
    26: (674447345, '2b53f10c35fd914d09eefc2ba9f619674dcf3598f50f2a3d84f1bf95f822a4e3'),
    27: (674944934, '2ad996f81b5e720437f469dd0a5dcaddb3f92f84cfe1724cffc6370d33e1e7ed'),
    28: (675322798, 'e3609576fdc245e1499abe38d09ca6c0fec5f6195e0f3990b0dfcd4d4bc10054'),
    29: (675283172, '244ee4eafcc003b9ed9d91f551e7a674253aabe84b45f1ca06d7ba958e8d8430'),
    30: (674366083, 'd843f09132fd20dab60b421b4e16ebd50db147518afbd62612c59a09e8c4b2de'),
    31: (674863692, 'db3a89b4885953738cac2502e03eb8025fdc1eb8ce78298f64631ad47833d9e4'),
    32: (675470313, 'b42651a85f31c778d67660ed02ac614bf8b727dece96c764c71bd7d3ce846b3d'),
    33: (675228233, '240f68560b8ac9e4549aec47fafd3f4cec5033328eafccb53051ad356f5c518d'),
    34: (674651946, '4c01167183ed20b2c6dad6fdf1ce2b220c9e4de18fe2c4a028b1a2c9dc248900'),
    35: (675045415, 'e5ddd014643acce266f14d8a1d13ce784c34721ab72ce203ac12e734fe678e1c'),
    36: (675469670, '285ddb7ca390077929399453a38ec396d048827f8fe3e867730a5bdb8e4d15f8'),
    37: (675296207, '9e8beb2841ec6d806c1647e6c2d1747c25d8221432462cd0c2acb64d92e1a9a8'),
    38: (674732162, 'bdfabc8bd1e422b99269e35581c70cf4c717c548ce8743c90fc5a6933c6229c0'),
    39: (675006991, '054bdfb79f8ccae8e1ab28d9881f0e83086a81428eec6affe49945f757eba6cc'),
    40: (675294006, 'e7fba4503761728e41aac9ca42e755efee3357042da17b56e9e3f85324fb7dc0'),
    41: (675361820, '997eed69890391b3fdbc7b18355b1a4cf579358048acdeadccec49df4a799b84'),
    42: (674745891, '65d90da17902923e97f215ad3416d907eb6fdd6a870813b8f06f1cf7a02c015f'),
    43: (674924278, '2f1316b26b7c32ba14ddcfaf00c220063366538c51be91a46ece5f66ab570e93'),
    44: (675485308, 'c468135ff58050f1f72c21a177a6a49fcd1fc0e822d731a5c1713b410780c7e8'),
    45: (675498674, 'c94d49e89702b6d907cb51354a55277d51f6322a9c307d4f0d8cd4fdc4b99ed3'),
    46: (674611360, '34590464f84b591db2034a3ab744c262afc54e5bd97cefc909947c1660f8e9d9'),
    47: (674776561, '07924bd7ffdc13a325a78c1f20009cf0436f4d644a718c301a009a41ec567f55'),
    48: (675263466, '395dcc05332da1026d731a99edc5c4e1f95b2ac134f8926f0fab04bbace87395'),
    49: (676028800, '0ba80a0d8a346cae4b4dc8b0ea750eb6264e9171a6f6ea6b2a6bbc6e820633e3'),
    50: (675358060, '4a156a4c9a349ce7b2ca69b1646f5ffb99a428453a95d5968878475b04a75941'),
    51: (675209128, 'd06cb224bf487ab238d1f0d2f1b3f2e352d46a11dc1417d82de1f214149e0f10'),
    52: (675639796, '24ed0aeeb1c2e65b2a5df5bff61ba3c7e860a91dc5ce1a2063c84ec4e7d1fe39'),
    53: (676122430, '16a97263fc2e0ae7ce60aaad45111088489f8c01b4e69cd23aeea8027e09a94e'),
    54: (675551661, '637b13912168506cb029b38a016fbe588eb5c334cff58dc9fefe81dbc99f606b'),
    55: (674847205, 'b69d974ea4a89b787bf2143b0bb624c1c78dcdd411a12125aeed706eb138cf31'),
    56: (675492855, '8e35685f5a91458cea7e84858e6afbb41b656ec4e3faec71116cd1867dbf76f4'),
    57: (675814113, 'ba48ce78676450b4fe75b391e160d5a96c205bd1c600245573b98543b3a85d17'),
    58: (675744488, '18d1f7fc6ddc589c44b95f0eb0dd9286029be13db4c192ea08a569974f8c0614'),
    59: (674880554, 'ab94d1266b1bf5ffe9923fbf29c3684173b1aed58209a8605ba0d33ac491a3b9'),
    60: (675420312, 'c691152eb9e613cab5c8ecfb252f06e01a49a84d08e59be648175b192806965f'),
    61: (675852338, '7ed0953237dabad118e35dd077961a14a606138c7395175fd9e6ef01db4682f1'),
    62: (675944740, '5bfe8cdf6fcc2aa69e1300b48558ac0c84f6cfa4265c8aaac18aa74653556aa4'),
    63: (675066748, '02218af6db3e068a3d19d95a5cc49e3d73dc6377733ec55cc201a6744a3aeb7e'),
    64: (675591671, '6e3abb021fbf4fefad501c79925d95e7a6208c08eacea898fe38ea1faaa39ebe'),
    65: (675987873, '103ec706a857a7fcad85a53678252ff3da0ca125759fa163dd9790218e789953'),
    66: (675951668, '89f56844d73c822fd195e7617b6e0d357ad6d79ed11f3b43e2c15a4d02e3613a'),
    67: (675010882, '3514ddf4318903f1a6db42b82008329f400fbd17b01674f787d7c4a1241d986e'),
    68: (675304590, '7d1249a94154fe6613d85ca391a0ea6503f16f51c793de0cee71975131bd99e1'),
    69: (675726697, 'b5b7b3c819c15126539706692f1d8d4262cc506c7a0bf5abbfda4fbadd44900f'),
    70: (675868394, 'a4eb9ba105dbaba897edf96a7b25591708d5d75e6a1b469ea02753881039f4bd'),
    71: (675120616, '6c1daac12e6187079bc7eb90e5eba9711c7f057a695c8f6ccfffa06da9de0da5'),
    72: (675158384, 'cd5fdd6593b56e3b77a97137450ebddc3cfbcf6fff6a61787319c3f13fdd03b0'),
    73: (675618937, 'ee41c106bf391a389fe259a81a9de84b49d0d2096ef2cde78522e7d08e11d425'),
    74: (676006896, '5f5b589d2a24c23b038b6cdd91a21d4d6658b32f44f5eedb4b2605114cf99e3b'),
    75: (675303924, '94ce6df632077a5d41e3001127e23f6c11b722ae6ccd8286861ff0a7d43dc2e9'),
    76: (675086395, '02e5b2707319dcff00c528c5369146fda7dc63767d545789d025d2d7b41e0327'),
    77: (675582595, '3d20e7a414af90530b574a396683c3c15f66ba9e43d257519bbd226301c50950'),
    78: (675962872, 'e2e9316932a3ef07d8e99f7d194b2f7b358c426433f8a5a88b1dfc5012433415'),
    79: (675435816, 'cdc5b38f8f4882266b60a9ab114ea0dd0f0824d3d57b287540955861188eb3f2'),
    80: (675051562, '828df24309b3b9a1ff98918b62d33ada14025aa47bb8e5ebccc321e8473d4331'),
    81: (675523286, '48e5c9970a154656cbe1ea3c1f900a1aedd8da98ba2aca5898613587894c70a5'),
    82: (676098170, '4f161fcfa74ee46b5d3d319c03830b2669aab49812b09122806b3f53dd05d1d8'),
    83: (675904481, '45d0ec3b976e39c780de4743cfbbbe0b92ec8b3d3bb73c2f39e3e21f8e501d7c'),
    84: (674883613, '5b39c7bbcfb507de2690de42c1410001865d5688df05aa51834fbd9bdc1ec3c2'),
    85: (675388334, '662fb505b20adda7f6950f04fbdc3f4fb4b420be652a7256c8a96aaf93b2c992'),
    86: (675711343, '934e451a6cf24d332cc0baba6a0cf61c9859ac29de5333b71c80fa5477711f4b'),
    87: (675925452, '0b6b30c567286489a30c6676c7b4b57f48990f8afe18376820fc8bdbff2588ab'),
    88: (675063846, '310db1cc8fe4c1e697ba3fdc2c0985090c3b1f1dc764cfac5527c463bc6f3ad4'),
    89: (675280478, 'f768cadecb15f7db1ca167bc664b4c406176476d4bc59730a4e6c481cad73ac1'),
    90: (675921821, '7d756aceabb07d8deb386d35246e2f1615c65bc9e42f37b06514e1e4252b10a9'),
    91: (676190044, '9e7c5ae74d4d86420f63a7db6e82b6e10b31258058f9661cb8d71c91e74e6611'),
    92: (675261723, '2b08658f1d356ddeb1644b3fe67d798a49069895193846f0ba2c93954d56e370'),
    93: (675421928, 'ddcaa5522ff3988a8da5a63980411a0cd0007e5af77cb45e4f5c25221e2e2c6d'),
    94: (675782701, '7601272ef5ac711a97ade37473ee0ab618d4e0eb1ee3653ce1e206ff98f6a6cb'),
    95: (676149119, '0416715b750c457c75b7d2ae8eeea568cb583545fdd071bbebd8ea4906dff1f9'),
    96: (675353824, 'eb1c64e609731312b723aebfae5e32089006eb63378e7659de26ba6cc6d674ff'),
    97: (675435819, 'ba213140848a79411ff5a5c876bc5e8ace1c8c00395ac761211730229ea9a1d2'),
    98: (675903459, '5b3d1c0b5aebe2c3b227ff117221aaecd7ce77d4ef53aadc5f67c935bcd29881'),
    99: (676331704, 'ead5909042446cfb1f793fe54c3790565f3f8b44a42b37b0383a5f2e1f562d6c'),
    100: (675668881, '014f9c2f3610a654df2e435859ec68bb6887e61b793ceffc220c5b6b32d7cc08'),
    101: (675558298, 'dca26d8993bf38845b8f222f095edc4c2fcae588c67a78bf9cb72c63bbbd57e0'),
    102: (676073234, 'd62100f2e895ecc31d1e8e6eb149b9d3515aaacaa54d1c17f1a92448d31a5d3d'),
    103: (676546564, '4f2db1d2e87d6c8343709ba326e2b4957d2272a4fa0ba472912cfa91c2c6e8cb'),
    104: (675907389, '44d5697928c30b3ad6efa5f6303446af0b268db759bd91af1e2a4ba6ba218f67'),
    105: (675504640, '48fe1b12ba7391610a169a82a79049022a60e8a5e2ba7f61c93cfdb9e049c51a'),
    106: (675953900, '2497827962997904cc5c3ab869eebf539e08ca45df54f3e1f811f6c6335a6729'),
    107: (676584935, 'c6d4d85619b83e9af79a5d39b37c828f9a95e4ec67ad345a2eb419bcd51296c4'),
    108: (676261123, 'afece3bd3ef6e2bbea0ec858c9fa5b3c13ead26cc7929c7cdc249555d12eead6'),
    109: (675599297, '2381de46e456c41b609bf862d9385f338199c96f72e849f05d07a0d77f74f964'),
    110: (675856704, '8c4489a79200eec36c19bfd87439b26c2808f46c62a4b95976026fb36e901bc7'),
    111: (676253983, '8c8518c202884ddd55de61f60eb4c26a59ded19627456d24eccdf3fc9a4bbd18'),
    112: (676188987, 'cb48235b1fe043a0e015495a7ce32cdcfdc98d1a0258bbf732584bf3cff82c84'),
    113: (675305978, '71366eca4210e2e5ab46fd581a34659f13f7257ec3f83550a2d584c2b60f87ec'),
    114: (675708593, '485544ba40c6e745eb67723a9b62fe032efdb831954d57d1984472fba471ea22'),
    115: (676127737, '3ad31d23f5c4179debfc7fbcb066792a2703c9d26e256e229dacd78343f10ad9'),
    116: (676430694, '73355bbc9b012d5712472b1aaf6ef0c8f5826dd7d40877cbea245eda30f0a629'),
    117: (675561136, 'd84b2023ce67614e7fbe27a9b24af49584b984b389b0e0c49a65ccd81767bd29'),
    118: (675533080, 'd75cae491dfab66d53a5caa568070069aaf1629a02b1ef9f43bff39a1631fd34'),
    119: (676237457, '38a00a0d1958f85a1ecde2f81c4891b9925843fd0b55b60265d16d75911fecb7'),
    120: (676443857, 'f03f4b6674185efd3fd97d3c7ee1b3c99046b633471696f9d76f0416091a58ae'),
    121: (675708006, '4dc9af41a384f19ea3fc1bb150601f69332b7803291e0a0926a872e7b096cd70'),
    122: (675747881, '067f11445d83e067e7414fde4b0eb2dcd42fbf52c88b24ca9dc6a3a77efa79e9'),
    123: (676104039, '3ad1a810b71926c87060331619cfde7596d5901b476807cbc7b722cf6131fb20'),
    124: (676552943, 'ef0bb3d5309a97a8199b7bd3391e7eed9ac4b040cd1ddced34095f306002b7f9'),
    125: (442136907, '4bd79ebd2aaf201796021466386ff414371f072233a95e3f14032099cda1fde6'),
}

if __name__=="__main__":
    main()
