# Netherlands only: as run_B2.py, plus 'Prior 2 alone' on the same basis as 'Prior 2 + country term' (for Dutch TN the
# prediction shifted to Kjeldahl N and the NSQD TKN value of R), i.e. the site model without the country term. For the
# other regions and pollutants this equals the reported 'No local data'. Output nl_tkn_check_B3.csv.
# Usage (from the country folder): python run_B3.py
import os
import sys, os
SP = os.environ['SIP_NEW_REGIONS']                 # run folder, set by run_new_regions.py
RG = SP + r'\regions'
NL = chr(10)


def sub(s, pairs):
    for a, b, n in pairs:
        assert s.count(a) == n, (a, s.count(a), n)
        s = s.replace(a, b)
    return s


W_SRC = sub(open('item2_weighted.py', encoding='utf-8').read(), [("+ '_weighted'\")", "+ '_weighted_B3'\")", 1)])
old = "        prs['No local data'] = T.fixed_prior(c, c.us, p0ref[(p, 'Regional model (new state)')], R_nsqd[p])" + NL
new = old + NL.join([
    "        tk_ = ds == 'Netherlands' and p == 'TN'",
    "        us_ = np.asarray(c.us, float) + ((NAT_TKN - c.nat) if tk_ else 0.0)",
    "        prs['Prior 2 + country term'] = T.fixed_prior(c, us_, p0ref[(p, 'Regional model (new state)')] + tau2[p], R_TKN if tk_ else R_nsqd[p])",
    "        prs['Prior 2 alone'] = T.fixed_prior(c, us_, p0ref[(p, 'Regional model (new state)')], R_TKN if tk_ else R_nsqd[p])", ""])
src = sub(open('nl_tkn_check.py', encoding='utf-8').read(),
          [("'re_v5_reml_point.csv', 'nosamp']", "'re_v5_tauUS_point.csv', 'nosamp']", 1),
           ("exec(open('item2_weighted.py', encoding='utf-8').read())", 'exec(W_SRC)', 1), (old, new, 1)])
sys.argv = ['nl_tkn_check.py', RG + r'\nl_tkn_check_B3.csv']
exec(compile(src, 'nl_B3', 'exec'))
