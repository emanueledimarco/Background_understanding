"""
Filtro sui run dei DATI (esclusione di run-range sospetti).

Configurazione in flow_configuration.yaml:

    data_inputs:
      run_filter:
        run_regex: 'run(\\d+)'        # applicata al basename del file ROOT
        exclude_runs:                 # intervalli inclusivi o run singoli
          - [43200, 43599]
          - "45010-45020"
          - 45047
        keep_runs: [43367]            # eccezioni dentro gli intervalli esclusi
        drop_unparsable: false        # se true, scarta i file senza numero di run

Senza blocco run_filter non viene escluso nulla.
Modulo senza dipendenze pesanti, per poterlo testare da solo.
"""

import os
import re
from collections import defaultdict

DEFAULT_RUN_REGEX = r"run(\d+)"


def parse_run_number(root_file, pattern=DEFAULT_RUN_REGEX):
    """Numero di run dal basename del file (o None se la regex non trova nulla)."""
    m = re.search(pattern, os.path.basename(str(root_file)), re.IGNORECASE)
    return int(m.group(1)) if m else None


def _parse_range(item):
    if isinstance(item, (list, tuple)):
        if len(item) != 2:
            raise ValueError(f"run_filter: intervallo non valido {item!r} (servono 2 estremi)")
        lo, hi = int(item[0]), int(item[1])
    elif isinstance(item, str) and "-" in item.strip()[1:]:
        lo, hi = (int(x) for x in item.split("-", 1))
    else:
        lo = hi = int(item)
    if lo > hi:
        raise ValueError(f"run_filter: intervallo invertito {item!r}")
    return lo, hi


def build_run_filter(cfg):
    cfg = cfg or {}
    return {
        "ranges": [_parse_range(x) for x in (cfg.get("exclude_runs") or [])],
        "keep": {int(r) for r in (cfg.get("keep_runs") or [])},
        "pattern": cfg.get("run_regex", DEFAULT_RUN_REGEX),
        "drop_unparsable": bool(cfg.get("drop_unparsable", False)),
    }


def is_active(run_filter):
    return bool(run_filter["ranges"]) or run_filter["drop_unparsable"]


def is_run_excluded(run, run_filter):
    if run is None:
        return run_filter["drop_unparsable"]
    if run in run_filter["keep"]:
        return False
    return any(lo <= run <= hi for lo, hi in run_filter["ranges"])


def filter_data_map(map_dic, run_filter):
    """
    map_dic: {key (z,P,T,H): [file, ...]}
    Ritorna (kept_map, report). kept_map ha solo i file accettati,
    le chiavi rimaste senza file vengono tolte.
    """
    kept = {}
    report = {
        "excluded": [],  # (key, run, file)
        "unparsable": [],  # (key, file), anche se tenuti
        "emptied_keys": [],  # chiavi rimaste senza file
        "runs_per_key": {},  # key -> sorted list of runs tenuti
    }
    for key, files in map_dic.items():
        kept_files = []
        runs = set()
        for f in files:
            run = parse_run_number(f, run_filter["pattern"])
            if run is None:
                report["unparsable"].append((key, f))
            if is_run_excluded(run, run_filter):
                report["excluded"].append((key, run, f))
                continue
            kept_files.append(f)
            if run is not None:
                runs.add(run)
        if kept_files:
            kept[key] = kept_files
            report["runs_per_key"][key] = sorted(runs)
        else:
            report["emptied_keys"].append(key)
    return kept, report


def print_run_filter_report(report, run_filter):
    print("\n===== RUN FILTER (DATA) =====")
    print(f"regex: {run_filter['pattern']!r}")
    print(f"intervalli esclusi: {run_filter['ranges']}")
    if run_filter["keep"]:
        print(f"eccezioni tenute: {sorted(run_filter['keep'])}")

    by_key = defaultdict(list)
    for key, run, _ in report["excluded"]:
        by_key[key].append(run)
    print(f"File esclusi: {len(report['excluded'])}")
    for key in sorted(by_key):
        print(f"   {key}: run {sorted(r for r in by_key[key] if r is not None)}")

    if report["unparsable"]:
        print(
            f"ATTENZIONE: {len(report['unparsable'])} file senza numero di run riconoscibile "
            f"({'scartati' if run_filter['drop_unparsable'] else 'tenuti'}). Primi 5:"
        )
        for key, f in report["unparsable"][:5]:
            print(f"   {key}: {f}")

    if report["emptied_keys"]:
        print(f"Chiavi rimaste senza run (spariscono dal dataset): {len(report['emptied_keys'])}")
        for key in sorted(report["emptied_keys"]):
            print(f"   {key}")

    single = sorted(k for k, r in report["runs_per_key"].items() if len(r) == 1)
    print(f"Chiavi con un solo run dopo il filtro: {len(single)}")
    for key in single:
        print(f"   {key}: run {report['runs_per_key'][key][0]}")
    print("=============================\n")
