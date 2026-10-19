"""Background variables of the prior SMC model.

Import-only: trimmed from the authors' part1_layers_landuse_pct.py to the variable lists the release uses.
  CAT_NEW   landscape group (G1): the eight NSQD land-use percentages, drainage area, hydrologic soil group, tree
            canopy, catchment slope (gNATSGO) and traffic density (log1p AADT x road length per area)
  FEAT_NEW  all background variables: G1 + socioeconomic (G2) + river field (G3) + river laboratory (G4)
  V3        module with the G2-G4 lists (part1_v3_conditional_value: SES, RF, RL)
"""
import part1_v3_conditional_value as V3

CAT_NEW = ["Percentage_Residential", "Percentage_Institutional", "Percentage_Commercial", "Percentage_Industrial",
           "Percentage_Open_Space", "Percentage_Freeway", "Percentage_Water", "Percentage_Unkown",
           "Drainage_Area_Acres", "hsg_runoff_score_catchment", "nlcd_tree_canopy_mean_catchment",
           "slope_mean_deg_catchment_gnatsgo", "log1p_aadt_len_density_catchment"]
FEAT_NEW = CAT_NEW + V3.SES + V3.RF + V3.RL
