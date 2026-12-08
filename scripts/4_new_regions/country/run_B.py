# Option B rerun: the reported scripts, unchanged except for the between-country variance file (tau2 around the US
# level, tau_us.py) and the output names (suffix _B), so that nothing reported so far is overwritten.
# Usage (from the country folder): python run_B.py STEP      STEP = nl | melb | swe | lc | site | pack
import os
import sys, os
STEP = sys.argv[1]
SP = os.environ['SIP_NEW_REGIONS']                 # run folder, set by run_new_regions.py
RG = SP + r'\regions'


def sub(s, pairs):
    for a, b, n in pairs:
        assert s.count(a) == n, (a, s.count(a), n)
        s = s.replace(a, b)
    return s


if STEP == 'nl':
    w = sub(open('item2_weighted.py', encoding='utf-8').read(), [("+ '_weighted'\")", "+ '_weighted_B'\")", 1)])
    src = sub(open('nl_tkn_check.py', encoding='utf-8').read(),
              [("'re_v5_reml_point.csv', 'nosamp']", "'re_v5_tauUS_point.csv', 'nosamp']", 1),
               ("exec(open('item2_weighted.py', encoding='utf-8').read())", 'exec(W_SRC)', 1)])
    W_SRC = w
    sys.argv = ['nl_tkn_check.py', RG + r'\nl_tkn_check_B.csv']
elif STEP == 'melb':
    src = sub(open('melb_aug2.py', encoding='utf-8').read(), [("'re_v5_reml_point.csv'", "'re_v5_tauUS_point.csv'", 1)])
    sys.argv = ['melb_aug2.py', RG + r'\melb_aug_priors.pkl', RG + r'\melb_aug2_B.csv']
elif STEP == 'swe':
    src = sub(open('sweden_prior2.py', encoding='utf-8').read(), [(r"\regions\tau_test_sweden.csv", r"\regions\tau_test_sweden_tauUS.csv", 1)])
    sys.argv = ['sweden_prior2.py', RG + r'\sweden_site_rows.csv', RG + r'\sweden_p2_B']
elif STEP == 'lc':
    src = sub(open('learning_curve.py', encoding='utf-8').read(),
              [("'re_v5_reml_point.csv', 'nosamp']", "'re_v5_tauUS_point.csv', 'nosamp']", 1),
               (r"\tau_test_sweden.csv", r"\tau_test_sweden_tauUS.csv", 1),
               (r"\nl_tkn_check.csv", r"\nl_tkn_check_B.csv", 1), (r"\melb_aug2.csv", r"\melb_aug2_B.csv", 1),
               (r"\sweden_p2_eval.csv", r"\sweden_p2_B_eval.csv", 1)])
    sys.argv = ['learning_curve.py', RG + r'\learning_curve_B.csv']
elif STEP == 'site':
    src = sub(open('per_site_needed.py', encoding='utf-8').read(),
              [("'re_v5_reml_point.csv', 'nosamp']", "'re_v5_tauUS_point.csv', 'nosamp']", 1),
               (r"\tau_test_sweden.csv", r"\tau_test_sweden_tauUS.csv", 1)])
    sys.argv = ['per_site_needed.py', RG + r'\per_site_needed_B.csv']
elif STEP == 'pack':
    src = sub(open('build_fig4_pack.py', encoding='utf-8').read(),
              [(r"\nl_tkn_check.csv", r"\nl_tkn_check_B.csv", 1), (r"\melb_aug2.csv", r"\melb_aug2_B.csv", 1),
               (r"\sweden_p2_eval.csv", r"\sweden_p2_B_eval.csv", 1), (r"\country\loo_country_v5.csv", r"\country\loo_country_v5_B.csv", 1),
               (r"\country\re_v5_reml_point.csv", r"\country\re_v5_tauUS_point.csv", 1)])
    sys.argv = ['build_fig4_pack.py', SP + r'\fig4_pack_B']
else:
    raise SystemExit('unknown step ' + STEP)
exec(compile(src, STEP + '_B', 'exec'))
