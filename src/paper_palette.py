"""Paper-wide colour roles (validated with the dataviz validate_palette.js, light mode, per-figure colour sets:
assimilation {monitoring, background, co-pollutant}, events-by-method {monitoring, model, local mean, offset+retraining}
and adaptation {model, local mean, offset+retraining} all pass lightness, chroma, CVD and normal-vision checks;
sky blue has contrast 2.25:1 on white, so its marks keep a dark outline and every figure keeps a legend).
The NSQD national mean is a neutral reference (grey), not a categorical hue. Local offset and retraining alone are
components of 'offset and retraining' and share its violet, distinguished by hatching."""
MONITORING = "#3A3A3A"      # monitoring only: the baseline, neutral dark grey
NATIONAL = "#9E9E9E"        # NSQD national mean, neutral reference
BACKGROUND = "#2C7FB8"      # background prior (blue)
COPOLLUTANT = "#009E73"     # background and co-pollutant prior (green); 'model, no local data' in the transfer figures
# transfer figures: sky-blue family = no local monitoring, pink family = uses monitoring at other local
# sites (CVD and normal-vision checks pass; tints keep dark outlines). Alternatives kept as *_bluered / *_bluegreen.
TR_NONE_REF = "#B5D8F0"     # NSQD national mean in the transfer figures (light sky blue)
TR_NONE_MODEL = "#2A75B3"   # background and co-pollutant model, no local data (blue)
LOCAL_MEAN = "#E79AC6"      # mean of other local sites (pink)
ADAPTED = "#A3407D"         # model with offset and retraining (deep pink)
HATCH = {"Model with local offset": "////", "Model, retrained": "\\\\\\\\"}   # components share ADAPTED

# light fills for interval bands, drawn opaque from widest to narrowest
FILL = {MONITORING: "#EFEFEF", BACKGROUND: "#DCEAF5", COPOLLUTANT: "#D6F0E7", ADAPTED: "#F6DDEB",
        LOCAL_MEAN: "#F8E3EF", NATIONAL: "#EEEEEE"}
TEXT, TEXT2, GRID = "#222222", "#555555", "#E6E6E6"

# target-precision (McCarthy criterion) markers: the one red in the paper, used for the reference point, never a method
TARGET = "#C0392B"
BAND_MONITORING = "#D9D9D9"   # monitoring-only interval band (grey), edged in black
# target interval lines in Fig. 3 and the SI: purple, a hue no method or estimate uses. Green was dropped
# because Fig. 1 draws the updated SMC estimate in green and it separated poorly from blue and grey under CVD
# (min OKLab dE 5-6); amber was too faint on white (contrast 2.3:1). Purple: contrast 7.7:1, min CVD dE 11 against
# the Fig. 3 colours. Labels stay in text ink.
TARGET_LINE = "#7B3294"
