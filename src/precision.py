"""Precision of an SMC estimate and the target precision (Methods, 'Target precision').

e = ln(estimate / observed SMC). The spread of a set of estimates is the 90th percentile of |e|: 90% of the estimates
lie within a factor exp(spread) of the observed SMC. The target precision is met when this factor is below
FACTOR = exp(TARGET) = 1.62, with TARGET = asinh(0.5) (0.62-1.62, an interval 1.0 wide centred on 1 on a log scale).
For estimates centred on the observed SMC this is the criterion of McCarthy et al. (2018), a 90% interval of the ratio
narrower than 1.0; unlike the width, it also counts a shifted estimate as imprecise."""
import numpy as np

TARGET = float(np.arcsinh(0.5))
FACTOR = float(np.exp(TARGET))


def spread(e, axis=None):
    """90th percentile of |ln error| (ln of the factor within which 90% of the estimates lie)."""
    return np.quantile(np.abs(np.asarray(e, float)), 0.90, axis=axis)
