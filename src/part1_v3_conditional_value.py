"""Background variables of the socioeconomic and river information groups.

Import-only: trimmed from the authors' part1_v3_conditional_value.py to the group definitions the release uses.
  SES  socioeconomic (information group G2)
  RF   nearby river, field measurements (G3)
  RL   nearby river, laboratory analyses (G4)
The landscape group (G1) is part1_layers_landuse_pct.CAT_NEW.
"""
SES = ["tract_population_density", "tract_poverty_rate", "tract_mean_commute_time", "county_population_density",
       "county_poverty_rate", "county_mean_commute_time"]
RF = ["ref_river_flow_value", "ref_river_conductance_value", "ref_river_do_value", "ref_river_ph_value",
      "ref_river_turbidity_value"]
RL = ["ref_river_tss_value", "ref_river_TN_value", "ref_river_TP_value", "ref_river_Cu_value",
      "ref_river_Pb_value", "ref_river_Zn_value"]
