"""New regions: Fig. 4, Supplementary Tables 5, 6 and 8 and Supplementary Data 1 (the Netherlands, Sweden and Melbourne,
Australia; 13 region-pollutant pairs).

The scripts of this folder run in a run folder, <OUTPUT_ROOT>/new_regions, which this script fills first:
  country/   the scripts of country/ and the literature compilation (data/new_regions/country)
  regions/   the Swedish and Australian inputs (data/new_regions/regions; the Dandenong Creek tables from data/melbourne)
  si_plan/   build_tables_v2.py
  fig4_pack_B/  the Fig. 4 data pack (written by step 'pack')
Steps
  levels                  national levels of the literature compilation (tau_random_effects.py -> re_v5_levels.csv)
  tau, tau_us             country term: REML fit over the other countries, then the variance around the US level, and
                          the leave-one-country-out check (Supplementary Note 2)
  tau_swe, tau_us_swe     the same for the Swedish test (Swedish values overlapping the test sites left out)
  melb_priors, swe_base   site-information priors of the Australian and Swedish sites
  nl_B ... nl_B3          the three regions with all priors (run side by side)
  lc, site                Fig. 4c (prior as local sites are added) and Fig. 4b (single TSS sites)
  pack, model_family, tables   Fig. 4 data pack; US-model prior check; Supplementary Tables 5, 6 and 8
  supp_data1              Supplementary Data 1 -> <OUTPUT_ROOT>/supplementary_data/Supplementary_Data_1.xlsx
Needs README steps 1, 2, 11, 12, 16 and 17, and the Melbourne tables in data/melbourne (not public; data/README.md).
The scripts use Windows path separators. About 1.5 h (the regions side by side).
Usage: python scripts/4_new_regions/run_new_regions.py [first step]"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
import config                                                    # noqa: E402

WORK = Path(config.OUTPUT_ROOT) / "new_regions"
CO, RG = WORK / "country", WORK / "regions"
PY = sys.executable
SEQ1 = [("levels", ["tau_random_effects.py", "clean_levels_v5.csv", "re_v5"]),
        ("tau", ["make_reml_point.py", "clean_levels_v5.csv", "re_v5_reml_point.csv"]),
        ("tau_us", ["tau_us.py", "clean_levels_v5.csv", "re_v5_reml_point.csv", "re_v5_tauUS_point.csv", "loo_country_v5_B.csv"]),
        ("tau_swe", ["make_reml_point.py", str(RG / "clean_levels_v5_test_sweden.csv"), str(RG / "tau_test_sweden.csv")]),
        ("tau_us_swe", ["tau_us.py", str(RG / "clean_levels_v5_test_sweden.csv"), str(RG / "tau_test_sweden.csv"),
                        str(RG / "tau_test_sweden_tauUS.csv")]),
        ("melb_priors", ["melb_aug_priors.py", str(RG / "rgoj_site_rows.csv"), str(RG / "melb_aug_priors.pkl")]),
        ("swe_base", ["sweden_prior2.py", str(RG / "sweden_site_rows.csv"), str(RG / "sweden_p2")])]
PAR1 = [("nl_B", ["run_B.py", "nl"]), ("melb_B", ["run_B.py", "melb"]), ("swe_B", ["run_B.py", "swe"]),
        ("nl_B2", ["run_B2.py", "nl"]), ("melb_B2", ["run_B2.py", "melb"]), ("swe_B2", ["run_B2.py", "swe"]),
        ("nl_B3", ["run_B3.py"])]
PAR2 = [("lc", ["run_B.py", "lc"]), ("site", ["run_B.py", "site"])]
SEQ2 = [("pack", ["run_B.py", "pack"]), ("model_family", ["model_family.py"]),
        ("tables", [str(WORK / "si_plan" / "build_tables_v2.py")])]
ORDER = [n for n, _ in SEQ1] + ["regions", "local", "pack", "model_family", "tables", "supp_data1"]


def prepare():
    for d in (CO, RG, WORK / "si_plan", WORK / "fig4_pack_B"):
        d.mkdir(parents=True, exist_ok=True)
    for f in (HERE / "country").glob("*.py"):
        shutil.copy2(f, CO / f.name)
    shutil.copy2(HERE / "si_plan" / "build_tables_v2.py", WORK / "si_plan" / "build_tables_v2.py")
    data = Path(config.DATA_ROOT) / "new_regions"
    for sub_, dst in (("country", CO), ("regions", RG)):
        for f in (data / sub_).iterdir():
            shutil.copy2(f, dst / f.name)
    for f in ("rgoj_site_rows.csv", "dandenong_events.csv"):
        src = Path(config.MELB_DIR) / f
        if not src.exists():
            sys.exit(f"missing {src}: the Melbourne tables are not public (data/README.md, section 3)")
        shutil.copy2(src, RG / f)


def env(threads=None):
    e = dict(os.environ, SIP_REPO=str(REPO), SIP_OUTPUT=str(config.OUTPUT_ROOT), SIP_NEW_REGIONS=str(WORK),
             SIP_MELB=str(config.MELB_DIR), PYTHONIOENCODING="utf-8")
    if threads:
        e["OMP_NUM_THREADS"] = str(threads)
    return e


def note(msg):
    msg = time.strftime("%H:%M:%S ") + msg
    print(msg, flush=True)
    with open(WORK / "_run_log.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def run_seq(steps):
    for name, a in steps:
        t0 = time.time()
        r = subprocess.run([PY] + a, cwd=CO, env=env(), capture_output=True, text=True, encoding="utf-8", errors="replace")
        (WORK / f"_log_{name}.txt").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
        note(f"{name} rc={r.returncode} {time.time() - t0:.0f}s")
        if r.returncode != 0:
            note("FAILED " + name + "\n" + r.stderr[-3000:])
            sys.exit(1)


def run_par(steps, threads):
    procs = {}
    for name, a in steps:
        f = open(WORK / f"_log_{name}.txt", "w", encoding="utf-8")
        procs[name] = (subprocess.Popen([PY] + a, cwd=CO, env=env(threads), stdout=f, stderr=subprocess.STDOUT), f, time.time())
    note("side by side: " + ", ".join(procs))
    bad = []
    for name, (p, f, t0) in procs.items():
        p.wait(); f.close()
        note(f"{name} rc={p.returncode} {time.time() - t0:.0f}s")
        if p.returncode != 0:
            bad.append(name)
    if bad:
        note("FAILED " + ", ".join(bad))
        sys.exit(1)


if __name__ == "__main__":
    first = sys.argv[1] if len(sys.argv) > 1 else ORDER[0]
    assert first in ORDER, ORDER
    go = lambda n: ORDER.index(n) >= ORDER.index(first)            # noqa: E731
    prepare()
    note(f"=== new regions, from step {first} ===")
    run_seq([s for s in SEQ1 if go(s[0])])
    if go("regions"):
        run_par(PAR1, 2)
    if go("local"):
        run_par(PAR2, 4)
    run_seq([s for s in SEQ2 if go(s[0])])
    for src, dst in ((RG / "learning_curve_B.csv", "learning_curve.csv"), (RG / "per_site_needed_B.csv", "per_site.csv")):
        shutil.copy2(src, WORK / "fig4_pack_B" / dst)             # the two curves files the Fig. 4 script reads from the pack
    if go("supp_data1"):
        out = Path(config.OUTPUT_ROOT) / "supplementary_data"
        out.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([PY, str(HERE / "build_supp_data1.py"), str(out / "Supplementary_Data_1.xlsx")], cwd=REPO, env=env(),
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        (WORK / "_log_supp_data1.txt").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
        note(f"supp_data1 rc={r.returncode}")
        if r.returncode != 0:
            sys.exit(1)
    note("=== NEW REGIONS DONE ===")
