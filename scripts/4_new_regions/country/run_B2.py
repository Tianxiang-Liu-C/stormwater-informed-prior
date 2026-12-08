# Option B runs with one more approach, 'Prior 2 + country term' (the site-information model trained on the NSQD, used
# without local data, with the country term added to its prior variance; for Dutch TN, which is Kjeldahl N, the
# prediction is shifted by the NSQD difference ln(TKN level) - ln(TN level) and R is the NSQD TKN value, as for the
# US level). Everything else as run_B.py; outputs get the suffix _B2 so that nothing is overwritten.
# Usage (from the country folder): python run_B2.py STEP      STEP = nl | melb | swe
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
    W_SRC = sub(open('item2_weighted.py', encoding='utf-8').read(), [("+ '_weighted'\")", "+ '_weighted_B2'\")", 1)])
    old = "        prs['No local data'] = T.fixed_prior(c, c.us, p0ref[(p, 'Regional model (new state)')], R_nsqd[p])\n"
    new = old + ("        tk_ = ds == 'Netherlands' and p == 'TN'\n"
                 "        prs['Prior 2 + country term'] = T.fixed_prior(c, np.asarray(c.us, float) + ((NAT_TKN - c.nat) if tk_ else 0.0),\n"
                 "                                                      p0ref[(p, 'Regional model (new state)')] + tau2[p], R_TKN if tk_ else R_nsqd[p])\n")
    src = sub(open('nl_tkn_check.py', encoding='utf-8').read(),
              [("'re_v5_reml_point.csv', 'nosamp']", "'re_v5_tauUS_point.csv', 'nosamp']", 1),
               ("exec(open('item2_weighted.py', encoding='utf-8').read())", 'exec(W_SRC)', 1), (old, new, 1)])
    sys.argv = ['nl_tkn_check.py', RG + r'\nl_tkn_check_B2.csv']
elif STEP == 'melb':
    old = "            'No local data': T.fixed_prior(c, c.us, ref[(p, 'Regional model (new state)')], R0),\n"
    new = old + "            'Prior 2 + country term': T.fixed_prior(c, c.us, ref[(p, 'Regional model (new state)')] + t2, R0),\n"
    src = sub(open('melb_aug2.py', encoding='utf-8').read(), [("'re_v5_reml_point.csv'", "'re_v5_tauUS_point.csv'", 1), (old, new, 1)])
    sys.argv = ['melb_aug2.py', RG + r'\melb_aug_priors.pkl', RG + r'\melb_aug2_B2.csv']
elif STEP == 'swe':
    old = "           'No local data': T.fixed_prior(c, c.us, ref[(p, 'Regional model (new state)')], R0),\n"
    new = old + "           'Prior 2 + country term': T.fixed_prior(c, c.us, ref[(p, 'Regional model (new state)')] + t2, R0),\n"
    src = sub(open('sweden_prior2.py', encoding='utf-8').read(),
              [(r"\regions\tau_test_sweden.csv", r"\regions\tau_test_sweden_tauUS.csv", 1), (old, new, 1)])
    sys.argv = ['sweden_prior2.py', RG + r'\sweden_site_rows.csv', RG + r'\sweden_p2_B2']
else:
    raise SystemExit('unknown step ' + STEP)
exec(compile(src, STEP + '_B2', 'exec'))
