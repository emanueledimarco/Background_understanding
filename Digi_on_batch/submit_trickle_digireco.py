#!/usr/bin/env python

# USAGE: ./Digi_on_batch/submit_trickle_digi.py -o fe_35cm -i /cnaf/cygno-sim/Users/dimarcoe/digitune/digi_giulia_zcone/LIME_Fe55_source_2 -s users/dimarcoe/digi/digi_giulia_fe_zcone_zsteps/z35cm -c config/ConfigFile_new_35cm.txt -f digi_1-3  $PWD

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ENDPOINT_URL = "https://s3.cr.cnaf.infn.it:7480/"
# Servizio che registra i presign su SQL e li "risolve" (rinnova) al momento dell'upload
PRESIGN_SERVICE_URL = "https://notebook.cygno.cloud.infn.it/presigned.php"

jobstring = """#!/bin/bash
ulimit -c 0 -S
ulimit -c 0 -H
set -e

# Pulizia della scratch dir del WN alla fine del job, anche in caso di errore,
# cosi' sul WN non resta nulla e condor non riporta indietro i file prodotti.
# Per sicurezza cancella solo se siamo davvero nella scratch dir di condor.
cleanup() {
    rc=$?
    set +e
    echo "=== CLEANUP (exit code $rc) ==="
    if [ -f .job.ad ] || [ -n "${_CONDOR_SCRATCH_DIR:-}" ]; then
        find . -mindepth 1 -maxdepth 1 ! -name '_condor_*' ! -name '.*' -exec rm -rf {} +
        echo "Rimossi i file prodotti in $(pwd). Restano:"
        ls -A
    else
        echo "WARNING: $(pwd) non sembra la scratch dir di condor: non cancello nulla"
    fi
    exit $rc
}
trap cleanup EXIT

# Experiment executable config
export CVMFS_PARENT_DIR=""
source /cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-ubuntu2204-gcc11-opt/setup.sh
source /cvmfs/sft-cygno.infn.it/config/setup_digi.sh

export PATH=$CVMFS_PARENT_DIR/cvmfs/sft-cygno.infn.it/script:$PATH
export PYTHONPATH="${PYTHONPATH}:$CVMFS_PARENT_DIR/cvmfs/sft-cygno.infn.it/packages/py/Ubuntu22.04_Py3.11.9/"

if [ ! -L /usr/include/numpy ]; then
   ln -s $CVMFS_PARENT_DIR/cvmfs/sft.cern.ch/lcg/views/LCG_105/x86_64-ubuntu2204-gcc11-opt/lib/python3.9/site-packages/numpy/core/include/numpy/ /usr/include/numpy
   echo "numpy link necessary. Done."
fi
echo "Untar the code:"
tar xzvf code.tgz
mkdir plots
echo "setup done, now the main program:"
"""

def makeRecoCodeTgz(recodir):
    filesToTransfer = [str(f) for f in Path(recodir).glob(f"*.py")]
    filesToTransfer.extend([str(f) for f in Path(recodir).glob(f"*.txt")])
    filesToTransfer = [os.path.basename(f) for f in filesToTransfer]
    filesToTransfer.extend(["cython_cygno.pyx","cythonize.sh","cython_cygno.c","cython_cygno.cpython-39-x86_64-linux-gnu.so"])
    pedestal_files = [str(p.relative_to(recodir)) for p in (Path(recodir) / "pedestals").glob("*.txt")]
    filesToTransfer.extend(pedestal_files)
    
    dirsToTransfer = ["data","debug_code","cluster","__pycache__","modules_config"]
    print(f"Making a tar.gz file to transfer only the necessary files: {filesToTransfer} and directories: {dirsToTransfer}...")
    os.system(f"tar -czf code.tgz -C {recodir} {' '.join(filesToTransfer)} {' '.join(dirsToTransfer)}")

def makeInputList(inputdir):
    inputcloud = re.sub(r"^.*?(?=cygno-)", "", inputdir)
    inputcloud = os.path.normpath(inputcloud)
    full_url = f"{ENDPOINT_URL}cygno:{inputcloud}"
    full_url = re.sub(
        r"(?<!:)/{2,}", "/", full_url
    )  # remove eventual last // which prevents wget from cloud
    wget_cmds = []
    for file in Path(inputdir).glob("*.root"):
        if file.is_file():
            # (nome del file di input, comando wget)
            wget_cmds.append((file.name, f"wget {full_url}/{file.name}"))
    return wget_cmds


def recoOutName(input_name, run):
    """Nome dell'output di ricostruzione sul cloud: ricorda l'input e lo spezzone,
    es. pippo.root, run 3 -> reco_pippo_run00003_3D.root"""
    return f"reco_{Path(input_name).stem}_run{run:05d}_3D.root"


def makePreSign(jobdir, presign_json, outfile, options):
    """Genera il json presigned per outfile e lo registra sul servizio presigned.php,
    cosi' che il job possa risolverlo (ottenendo un URL valido) al momento dell'upload,
    anche se e' passato piu' tempo della durata del presign originale."""
    BUCKET = options.bucket
    # Tutti gli output di una configurazione (digi_a-l) nella stessa directory:
    # il nome del file (outfile) distingue i diversi input
    TAG = f"{options.storagedir}/{Path(jobdir).name}"
    FILETOKEN = "/tmp/token"

    cmd = [
        "/cvmfs/sft-cygno.infn.it/config/lib/presigned.py",
        "-u", ENDPOINT_URL,
        "-b", BUCKET,
        "-t", TAG,
        outfile,
        "-f", FILETOKEN,
    ]
    with open(presign_json, "w") as fout:
        res = subprocess.run(cmd, stdout=fout, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"ERROR: presigned.py fallito per {outfile}:\n{res.stderr}"
        )

    # Registra il presign su SQL tramite il servizio php
    if options.dry_run:
        return
    reg = subprocess.run(
        [
            "curl", "-fsS", "-X", "POST", PRESIGN_SERVICE_URL,
            "-F", "action=register",
            "-F", "method=PUT",
            "-F", f"file=@{presign_json}",
        ],
        capture_output=True,
        text=True,
    )
    if reg.returncode != 0:
        raise RuntimeError(
            f"ERROR: registrazione del presign fallita per {outfile}:\n{reg.stderr}"
        )


def countGeantEvents(path, tree_name):
    """Numero di entries del TTree GEANT (es. nTuple) nel file di input.
    Prova con uproot, poi con PyROOT. Restituisce None se non riesce."""
    try:
        import uproot

        with uproot.open(path) as f:
            return int(f[tree_name].num_entries)
    except ImportError:
        pass
    except Exception as e:
        print(f"  [WARNING] uproot non riesce a leggere {tree_name} da {path}: {e}")
        return None
    try:
        import ROOT

        f = ROOT.TFile.Open(path)
        if not f or f.IsZombie():
            raise OSError("file non apribile")
        t = f.Get(tree_name)
        if not t:
            raise KeyError(f"TTree {tree_name} non trovato")
        n = int(t.GetEntries())
        f.Close()
        return n
    except Exception as e:
        print(f"  [WARNING] impossibile leggere {tree_name} da {path}: {e}")
        return None


def computeChunks(input_list, inputdir, options):
    """Per ogni input calcola quanti spezzoni histograms_RunNNNNN.root produrra'
    la digitizzazione: ceil(eventi GEANT / eventi per spezzone).
    Restituisce la lista di (nome, wget, n_spezzoni), senza gli input vuoti."""
    result = []
    print(
        f"==> Conto gli eventi nel TTree '{options.tree}' degli input "
        f"({options.events_per_chunk} eventi per spezzone)"
    )
    for input_name, wget in input_list:
        nev = countGeantEvents(os.path.join(inputdir, input_name), options.tree)
        if nev is None:
            nchunks = options.max_chunks
            print(
                f"  {input_name}: eventi sconosciuti -> uso --max-chunks = {nchunks} presign"
            )
        elif nev == 0:
            print(f"  [WARNING] {input_name}: 0 eventi, lo salto")
            continue
        else:
            nchunks = -(-nev // options.events_per_chunk)  # ceil
            print(f"  {input_name}: {nev} eventi -> {nchunks} spezzoni")
        result.append((input_name, wget, nchunks))
    return result


def makePreSignsForInput(jobdir, iw, input_name, nchunks, options):
    """Prepara in jobdir/presign_job{iw}/ i presign per gli OUTPUT DI RICOSTRUZIONE
    (reco_<input>_runNNNNN_3D.root) degli spezzoni first_run .. first_run+nchunks-1.
    Gli spezzoni della digitizzazione (histograms_Run*.root) non vengono mai caricati."""
    pdir = Path(jobdir) / f"presign_job{iw}"
    pdir.mkdir(parents=True, exist_ok=True)
    for old in pdir.glob("*.json"):  # eventuali residui di sottomissioni precedenti
        old.unlink()
    print(
        f"  [PRESIGN] {input_name}: genero{' (dry-run, senza registrare)' if options.dry_run else ' e registro'} "
        f"{nchunks} presign in {pdir}"
    )
    for run in range(options.first_run, options.first_run + nchunks):
        makePreSign(
            jobdir, str(pdir / f"run{run:05d}.json"), recoOutName(input_name, run), options
        )
    return str(pdir)


# Parte del job dopo la digitizzazione: ricostruisce TUTTI gli spezzoni
# histograms_RunNNNNN.root, rinomina ogni output in modo che ricordi l'input,
# risolve il presign e copia su cloud. Un errore su uno spezzone non ferma gli altri;
# il job esce con codice != 0 se qualcosa e' andato storto.
JOB_RECO_TEMPLATE = r"""
set +e
INPUT_STEM="@@STEM@@"
PRESIGN_DIR="@@PRESIGN_DIR@@"
MAX_CHUNKS=@@MAX_CHUNKS@@
THREADS=@@THREADS@@
PRESIGN_SERVICE_URL="@@SERVICE@@"
FAILED=0
NUPLOADED=0

shopt -s nullglob
DIGI_FILES=(histograms_Run*.root)
shopt -u nullglob
NDIGI=${#DIGI_FILES[@]}
echo "La digitizzazione ha prodotto $NDIGI spezzoni: ${DIGI_FILES[*]}"
if [ "$NDIGI" -eq 0 ]; then
    echo "ERROR: nessun file histograms_Run*.root prodotto dalla digitizzazione"
    exit 1
fi
if [ "$NDIGI" -gt "$MAX_CHUNKS" ]; then
    echo "ERROR: $NDIGI spezzoni ma solo $MAX_CHUNKS presign: controlla --events-per-chunk (o --max-chunks)"
    FAILED=1
fi

for f in "${DIGI_FILES[@]}"; do
    runstr=${f#histograms_Run}
    runstr=${runstr%.root}
    if ! [[ "$runstr" =~ ^[0-9]+$ ]]; then
        echo "WARNING: nome inatteso $f, salto"
        continue
    fi
    run=$((10#$runstr))
    run5=$(printf '%05d' "$run")
    json="$PRESIGN_DIR/run${run5}.json"
    if [ ! -f "$json" ]; then
        echo "ERROR: manca $json, il presign per l'output reco dello spezzone $f (run $run): spezzone non ricostruito. Presign disponibili: $(ls $PRESIGN_DIR | tr '\n' ' ')"
        FAILED=1
        continue
    fi

    echo "=== RECONSTRUCTION run $run ($f) ==="
    python3 reconstruction.py configFile_MC.txt --pdir plots --max-entries -1 -j$THREADS -r $run -t ./
    rc=$?
    recoout="reco_run${run5}_3D.root"
    if [ $rc -ne 0 ] || [ ! -f "$recoout" ]; then
        echo "ERROR: ricostruzione del run $run fallita (rc=$rc) o $recoout mancante"
        FAILED=1
        continue
    fi
    outname="reco_${INPUT_STEM}_run${run5}_3D.root"
    mv -f "$recoout" "$outname"

    # Rinnova il presign tramite il servizio php; se fallisce prova col json originale
    if curl -fsS -X POST "$PRESIGN_SERVICE_URL" -F 'action=resolve' -F "file=@$json" -o "$json.resolved"; then
        mv -f "$json.resolved" "$json"
    else
        echo "WARNING: resolve del presign fallito per $json, uso il json originale"
        rm -f "$json.resolved"
    fi

    ./s3upload_put.py "$json"
    rc=$?
    echo "copy file $outname: $rc"
    if [ $rc -ne 0 ]; then
        FAILED=1
    else
        NUPLOADED=$((NUPLOADED+1))
        rm -f "$outname" "$f"   # libera spazio subito
    fi
done

echo "Caricati su cloud $NUPLOADED / $NDIGI file di ricostruzione"
if [ $FAILED -ne 0 ]; then
    echo "ERROR: almeno uno spezzone non e' stato ricostruito o copiato"
    exit 1
fi
echo DONE.
"""


def makeJobRecoPart(input_name, presign_dir_name, nchunks, options):
    return (
        JOB_RECO_TEMPLATE.replace("@@STEM@@", Path(input_name).stem)
        .replace("@@PRESIGN_DIR@@", presign_dir_name)
        .replace("@@MAX_CHUNKS@@", str(nchunks))
        .replace("@@THREADS@@", str(options.threads))
        .replace("@@SERVICE@@", PRESIGN_SERVICE_URL)
    )


def makeCondorFile(condor_file_name, jobdir, srcFiles, cfgFile, options):
    dummy_exec = open(jobdir + "/dummy_exec.sh", "w")
    dummy_exec.write("#!/bin/bash\n")
    dummy_exec.write("bash $*\n")
    dummy_exec.close()

    condor_file = open(condor_file_name, "w")
    condor_file.write(
        """+SingularityImage = "/cvmfs/sft-cygno.infn.it/dockers/images/cygno-wn_v2.4.sif"
+SingularityBind = "/cvmfs/:/cvmfs/"
Requirements = HasSingularity

Executable = {de}
Log        = {ld}/$(ProcId).log
Output     = {od}/$(ProcId).out
Error      = {ed}/$(ProcId).error
getenv      = True
next_job_start_delay = 1
environment = "LS_SUBCWD={here}"
request_cpus = {cpu}
should_transfer_files   = YES
preserve_relative_paths = True
+CygnoUser = "{user}"\n
""".format(
            de=dummy_exec.name,
            ld=os.path.abspath(jobdir),
            od=os.path.abspath(jobdir),
            ed=os.path.abspath(jobdir),
            cpu=options.threads,
            user=os.environ.get("USER", os.environ.get("USERNAME", "cygno")),
            here=os.environ["PWD"],
        )
    )
    for isrc, src in enumerate(srcFiles):
        condor_file.write(
            f"transfer_input_files = {os.path.abspath(options.srcdir)}/build-dir, {os.path.abspath(options.srcdir)}/VignettingMap, {os.path.abspath(options.srcdir)}/pmt, {os.path.abspath(cfgFile)}, {os.path.abspath(src)}, code.tgz, /cvmfs/sft-cygno.infn.it/config/lib/s3upload_put.py, {os.path.abspath(jobdir)}/presign_job{isrc}\n"
        )
        condor_file.write(f"arguments = {os.path.basename(src)} \nqueue \n\n")

    condor_file.close()


def replaceParam(input_file, old_string, new_string, output_file=None):
    with open(input_file, "r", encoding="utf-8") as f:
        lines = f.readlines()
    new_lines = [line.replace(old_string, new_string) for line in lines]

    if not output_file:
        output_file = input_file
    with open(output_file, "w", encoding="utf-8") as f:
        f.writelines(new_lines)


def submit_condor_job(condor_file_path, ce, dry_run):
    """Esegue il comando cygno_htc risolvendo l'alias tramite la source diretta da CVMFS."""
    cmd = (
        f'bash -c "source $CVMFS_PARENT_DIR/cvmfs/sft-cygno.infn.it/config/cygno_htc '
        f'-s {condor_file_path} {ce}"'
    )
    print(f"  [SUBMIT] Invocazione: {cmd}")

    if dry_run == False:
        try:
            result = subprocess.run(
                cmd, shell=True, check=True, text=True, capture_output=True
            )
            print(f"  [OUTPUT] {result.stdout.strip()}")
        except subprocess.CalledProcessError as e:
            print(
                f"  [ERROR] Fallita sottomissione per {condor_file_path}:\n{e.stderr}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("srcdir", help="base directory where build-dir is")
    parser.add_argument(
        "-a",
        "--alphas",
        type=float,
        nargs="*",
        default=np.linspace(0.019, 0.023, 11),
        help="List of alpha values to scan",
    )
    parser.add_argument(
        "-l",
        "--lambdas",
        type=float,
        nargs="*",
        default=np.linspace(850, 1850, 11),
        help="List of absorption length values (in mm) to scan",
    )
    parser.add_argument(
        "-C",
        "--CE",
        type=int,
        default=2,
        help="Computing element in condor to use",
    )
    parser.add_argument(
        "-t",
        "--threads",
        type=int,
        default=8,
        help="Number of CPUs to request",
    )
    parser.add_argument(
        "-o", "--outdir", type=str, default=None, help="output directory"
    )
    parser.add_argument(
        "-i", "--inputdir", type=str, default=None, help="input directory"
    )
    parser.add_argument(
        "-R",
        "--recodir",
        type=str,
        default="/jupyter-workspace/private/reconstruction/",
        help="directory where the reconstruction code is"
    )
    parser.add_argument(
        "-b",
        "--bucket",
        type=str,
        default="cygno-analysis",
        help="bucket in the cloud where to store the output",
    )
    parser.add_argument(
        "-s",
        "--storagedir",
        type=str,
        default="users/dimarcoe/digi/fe_zcone",
        help="output directory in the cloud",
    )
    parser.add_argument(
        "-c",
        "--config",
        type=str,
        default="config/ConfigFile_new.txt",
        help="config file for DIGI to be used",
    )

    # Parametri aggiuntivi per il flusso a blocchi con wait
    parser.add_argument(
        "-B",
        "--batch-size",
        type=int,
        default=4,
        help="Numero di blocchi (file submit.condor) da sottomettere prima della pausa",
    )
    parser.add_argument(
        "-W",
        "--wait-minutes",
        type=float,
        default=120.0,
        help="Tempo di attesa in minuti tra una sottomissione a blocchi e la successiva",
    )

    # Parametro per specificare da quale directory riprendere la sottomissione
    parser.add_argument(
        "-f",
        "--start-from",
        type=str,
        default=None,
        help="Pattern della directory da cui ripartire (es. '1_2', '1-2' o 'digi_1-2')",
    )

    parser.add_argument(
        "-E",
        "--events-per-chunk",
        type=int,
        default=200,
        help="Eventi per spezzone histograms_RunNNNNN.root (hardcoded nella digitizzazione)",
    )
    parser.add_argument(
        "-T",
        "--tree",
        type=str,
        default="nTuple",
        help="Nome del TTree GEANT da cui contare gli eventi di ogni input",
    )
    parser.add_argument(
        "--first-run",
        type=int,
        default=0,
        help="Numero del primo spezzone prodotto dalla digitizzazione (histograms_Run00000.root -> 0)",
    )
    parser.add_argument(
        "-N",
        "--max-chunks",
        type=int,
        default=20,
        help="Numero di presign da preparare per un input di cui non si riesce "
        "a leggere il numero di eventi (ripiego)",
    )

    parser.add_argument(
        "-d",
        "--dry-run",
        action="store_true",
        help="only print the merge commands, do not execute",
    )

    args = parser.parse_args()

    print("=== SUBMIT DIGI (Sottomissione a Blocchi con Presign Live) ===")
    absopath = os.path.abspath(args.outdir)
    if not args.outdir:
        raise RuntimeError("ERROR: give at least an output directory.")
    else:
        if not os.path.isdir(absopath):
            print("making a directory and running in it")
            os.system(f"mkdir -p {absopath}")

    if not args.inputdir.startswith("/cnaf/cygno-"):
        raise RuntimeError(
            'ERROR: inputdir should start with "/cnaf/cygno-"'
        )

    if args.events_per_chunk <= 0:
        raise RuntimeError("ERROR: --events-per-chunk deve essere > 0")

    # (nome, wget, n_spezzoni) per ogni input, calcolato una volta sola
    input_wget_cmds = computeChunks(makeInputList(args.inputdir), args.inputdir, args)
    if len(input_wget_cmds) == 0:
        raise RuntimeError(
            f"ERROR: no (non-empty) input ROOT files found in {args.inputdir}. Exit."
        )

    # crea il tar.gz del codice per la ricostruzione
    makeRecoCodeTgz(args.recodir)

    print(
        f"==> Each condor cluster will run on {len(input_wget_cmds)} ROOT files"
    )

    jobdir = os.path.join(absopath, "jobs")
    if not os.path.isdir(jobdir):
        os.system(f"mkdir -m 777 -p {jobdir}")

    # Costruiamo l'elenco di tutte le combinazioni di parametri
    param_grid = [
        (a, alpha, l, Lambda)
        for a, alpha in enumerate(args.alphas)
        for l, Lambda in enumerate(args.lambdas)
    ]

    # Gestione della partenza da uno specifico punto (--start-from)
    if args.start_from:
        target_indices = re.sub(r"^digi_", "", args.start_from)
        target_indices = target_indices.replace("_", "-")

        try:
            target_a, target_l = map(int, target_indices.split("-"))
        except ValueError:
            raise RuntimeError(
                f"ERROR: Formato non valido per --start-from '{args.start_from}'. "
                f"Usa formati come '1_2', '1-2' oppure 'digi_1-2'."
            )

        start_index = None
        for idx, (a, alpha, l, Lambda) in enumerate(param_grid):
            if a == target_a and l == target_l:
                start_index = idx
                break

        if start_index is None:
            raise RuntimeError(
                f"ERROR: La combinazione di indici ({target_a}, {target_l}) "
                f"non è presente nei valori di alpha e lambda correnti."
            )

        param_grid = param_grid[start_index:]
        print(
            f"[INFO] Ripresa sottomissione a partire da digi_{target_a}-{target_l} (index {start_index})"
        )

    total_tasks = len(param_grid)
    print(
        f"Totale configurazioni da inviare: {total_tasks} a blocchi di {args.batch_size}"
    )

    # Ciclo di creazione e sottomissione a blocchi
    for idx in range(0, total_tasks, args.batch_size):
        batch = param_grid[idx : idx + args.batch_size]
        batch_num = (idx // args.batch_size) + 1
        total_batches = (total_tasks + args.batch_size - 1) // args.batch_size

        print(
            f"\n======================================================="
        )
        print(
            f"  INIZIO BLOCCO {batch_num}/{total_batches} (Job {idx+1} -> {min(idx+args.batch_size, total_tasks)})"
        )
        print(
            f"======================================================="
        )

        for a, alpha, l, Lambda in batch:
            print(f"\n---> Preparazione per (alpha={alpha:.3f}, Lambda={Lambda:.0f})")
            con_file_name = f"{jobdir}/conf_{a}-{l}.txt"
            os.system(f"cp {args.srcdir}/{args.config} {con_file_name}")

            replaceParam(
                con_file_name,
                "'queue'                 : 0",
                "'queue'                 : 1",
            )
            replaceParam(
                con_file_name,
                "'absorption_l'          : 1350.",
                f"'absorption_l'          : {Lambda:.0f}",
            )
            replaceParam(
                con_file_name,
                "'alpha_G'               : 0.0209",
                f"'alpha_G'               : {alpha:.3f}",
            )

            ijobdir = f"{jobdir}/digi_{a}-{l}"
            os.system(f"mkdir -m 777 -p {ijobdir}")

            digi_cmd = f"\n./build-dir/digitizationpp ./{os.path.basename(con_file_name)} -I ./ -O ./"

            srcfiles = []
            for iw, (input_name, wget, nchunks) in enumerate(input_wget_cmds):
                job_file_name = f"{ijobdir}/job_{a}-{l}_job{iw}.sh"

                # Un presign per ciascuno degli nchunks spezzoni di questo input
                presign_dir = makePreSignsForInput(ijobdir, iw, input_name, nchunks, args)

                with open(job_file_name, "w") as tmp_file:
                    tmp_filecont = jobstring
                    tmp_filecont += f"\n{wget}"
                    tmp_filecont += digi_cmd
                    tmp_filecont += f'\necho "DIGITIZATION DONE. NOW RUNNING RECONSTRUCTION..."\n'
                    tmp_filecont += makeJobRecoPart(
                        input_name, os.path.basename(presign_dir), nchunks, args
                    )
                    tmp_file.write(tmp_filecont)

                srcfiles.append(job_file_name)

            # Crea il file submit.condor per questo blocco specifico
            condor_fname = f"{ijobdir}/submit.condor"
            makeCondorFile(
                condor_fname, ijobdir, srcfiles, con_file_name, args
            )

            # Sottomette subito il file .condor tramite cygno_htc
            submit_condor_job(condor_fname, args.CE, args.dry_run)

        # Attesa tra i blocchi (tranne dopo l'ultimo)
        if idx + args.batch_size < total_tasks:
            print(
                f"\n[WAIT] In attesa di {args.wait_minutes} minuti prima di preparare e sottomettere il prossimo blocco..."
            )
            time.sleep(args.wait_minutes * 60)

    print("\nTutti i blocchi sono stati completati.")
    sys.exit(0)
