"""Run the README steps in order (python run_all.py all), or chosen steps (python run_all.py 1 2 5 ...).
Inputs are read from DATA_ROOT and outputs written to OUTPUT_ROOT (config.py; environment variables override them).
A failing step stops the run unless --keep-going is given. Step logs: <OUTPUT_ROOT>/_step_<name>.log."""
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
import config                                                    # noqa: E402

PY = sys.executable
OUT = Path(config.OUTPUT_ROOT)
S = lambda *a: list(a)                                           # noqa: E731
STEPS = dict([
    ('1', S('scripts/1_prior/part1_mccarthy_threshold.py')),
    ('2', S('scripts/1_prior/part1_geo_smc.py')),
    ('3', S('scripts/1_prior/part1_information_groups.py')),
    ('4', S('scripts/1_prior/part1_within_group_shapley.py', '--jobs=12')),
    ('5', S('scripts/1_prior/part1_prior_equivalent_events.py')),
    ('6', S('scripts/1_prior/part1_prior_equivalent_events_ci.py')),
    ('7', S('scripts/2_monitoring/part2_full_record.py')),
    ('7b', S('scripts/2_monitoring/part2_prior_worth_ci.py')),
    ('7c', S('scripts/2_monitoring/part2_saved_ci.py', '--jobs=6')),
    ('7d', S('scripts/2_monitoring/part2_grouped_cv.py')),
    ('7e', S('scripts/2_monitoring/part2_pooled_ci.py', '--jobs=8')),
    ('8a', S('scripts/2_monitoring/part2_multipollutant.py')),
    ('8b', S('scripts/2_monitoring/part2_multipollutant.py', '--national')),
    ('9', S('scripts/2_monitoring/part2_kalman_drift.py')),
    ('10', S('scripts/2_monitoring/part2_accuracy_crps.py')),
    ('11', S('scripts/3_transfer/part3_generalization.py')),
    ('12', S('scripts/3_transfer/p0_reference_nsqd.py')),
    ('13', S('scripts/2_monitoring/part2_p0_scaling_nsqd.py')),
    ('14', S('scripts/3_transfer/part3_initial_smc_nl.py', 'city')),
    ('15', S('scripts/3_transfer/part3_local_sites_crossover.py')),
    ('16a', S('scripts/3_transfer/part3_transfer_priors.py')),
    ('16b', S('scripts/3_transfer/part3_transfer_events.py')),
    ('16c', S('scripts/3_transfer/part3_transfer_prior_error.py')),
    ('17', S('scripts/supplementary/plot_si_transfer_five_approaches.py')),
    ('18', S('scripts/supplementary/plot_si_prior_error_new_regions.py')),
    ('19', S('scripts/supplementary/plot_si_saving_factors_us.py')),
    ('20', S('scripts/supplementary/plot_si_what_sets_saving.py')),
    ('21', S('scripts/figures/plot_information_groups_rmse.py', '--nse')),
    ('22a', S('scripts/figures/plot_fig3_prior_then_assimilation.py', '--f90', '--nofill', '--cd', '--ticks1', '--dots', '--shade=inside', '--stated0')),
    ('22b', S('scripts/figures/plot_fig3_prior_then_assimilation.py', '--nofill', '--worth')),
    ('22c', S('scripts/supplementary/plot_si_prior_worth_six.py')),
    ('23', S('scripts/figures/plot_fig4_transfer_events.py', '--two', '--box', '--plain')),
    ('28', S('scripts/4_new_regions/run_new_regions.py')),
    ('29a', S('scripts/supplementary/prior3/rank_prior3_current.py', str(OUT / 'prior3'), '10')),
    ('29b', S('scripts/supplementary/prior3/rank_prior3.py', str(OUT / 'prior3'), '3', '3', '10')),
    ('29c', S('scripts/supplementary/prior3/nse_earlier.py', str(OUT / 'prior3'))),
    ('29d', S('scripts/supplementary/prior3/p3_savings_earlier.py', str(OUT / 'prior3'))),
    ('30a', S('scripts/figures/fig4_new_regions/fig4_v43.py')),
    ('30b', S('scripts/figures/fig4_new_regions/make_source_data_fig4.py')),
    ('24', S('scripts/supplementary/plot_within_group_bubbles.py', '--all')),
    ('25', S('scripts/supplementary/make_si.py')),
    ('26a', S('scripts/figures/fig1_scatter_inset.py')),
    ('26b', S('scripts/figures/fig1_curves_panel_b.py')),
    ('26c', S('scripts/figures/fig1_curves_panel_c.py')),
    ('27', S('scripts/figures/make_source_data.py')),
])

if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    keep = '--keep-going' in sys.argv
    names = list(STEPS) if args == ['all'] else args
    OUT.mkdir(parents=True, exist_ok=True); (OUT / 'prior3').mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    log = open(OUT / '_run_log.txt', 'a', encoding='utf-8')
    for name in names:
        t0 = time.time(); a = STEPS[name]
        e = dict(env, OMP_NUM_THREADS='1') if name == '4' else env
        r = subprocess.run([PY] + a, cwd=REPO, env=e, capture_output=True, text=True, encoding='utf-8', errors='replace')
        msg = f'step {name:>3} rc={r.returncode} {time.time() - t0:7.1f}s  {" ".join(a)}'
        print(msg, flush=True); log.write(msg + '\n'); log.flush()
        (OUT / f'_step_{name}.log').write_text(r.stdout + '\n--- stderr ---\n' + r.stderr, encoding='utf-8')
        if r.returncode != 0:
            print('FAILED at step', name, '\n', r.stderr[-2500:], flush=True)
            if not keep:
                sys.exit(1)
    print('RUN DONE:', ' '.join(names), flush=True)
