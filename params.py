from pathlib import Path
from utils.fnames import FileNames


# ------------------------------------------------------------------
# PREPROCESSING PARAMETERS
# ------------------------------------------------------------------

## list of bad channels for each subject
BAD_CHANNELS = {
    "0188": ["MEG0541", "MEG0922"],
    "0189": ["MEG2132", "MEG2142"],
    "0190": ["MEG0922"],
    "0191": [],
    "0192": [],
    "0193": ["MEG1933"],
    "0194": [],
    "0195": ["MEG0722"],
}

DATES = {
    "0188": "20260908_000000",
    "0189": "20260908_000000",
    "0190": "20260909_000000",
    "0191": "20260909_000000",
    "0192": "20260909_000000",
    "0193": "20260910_000000",
    "0194": "20260910_000000",
    "0195": "20260910_000000"
}

EVENT_ID = {
    'stimulus/0': 1,
    'stimulus/1': 3,
    'mask': 4,
    'response_stimulus/0': 6,
    'response_stimulus/1': 8,
    'response_PAS/1': 10,
    'response_PAS/2': 12,
    'response_PAS/3': 14,
    'response_PAS/4': 16,
    'response_auto': 32,
    'response_PAS_auto': 64
}

#PHOTODIODE CH NAME
PHOTODIODE_CH_NAME = "MISC002"

## Filtering
L_FREQ = 0.1
H_FREQ = 40
ICA_L_FREQ = 1
FILT_METHOD = "fir"

## Epoching
EPOCHS_TMIN = -0.2
EPOCHS_TMAX = 0.7
BASELINE = (None, 0) # from tmin to time of stimulation
DOWNSAMPLE_RATE = 250
EVENTS_MIN_DURATION = 0.002


# ICA
N_ICA_COMPONENTS = 0.99
ICA_METHOD = "fastica"
RANDOM_STATE = 42
ICA_DECIM = 10

# Minimum norm method for source space
MINIMUM_NORM_METHOD = "MNE"


# ------------------------------------------------------------------
# SOURCE MODELLING
# ------------------------------------------------------------------
SRC_SPACING = "oct6"
VOL_SPACING = 10

# Three-layer BEM (brain, skull, scalp conductivities)
BEM_CONDUCTIVITY = (0.3, 0.006, 0.3)

# Resolutions to try for the BEM. 4 is the MNE default.
# If the surfaces overlap at one resolution (e.g. 0190 and 0191 at 4), the next one is tried. (This is because I had errors with 190 and 191)
BEM_ICO = [4, 5, 3]

## 190 and 191 cannot build a three layer bem, so have to go with single layer (ask Laura!)
SINGLE_LAYER_BEM_SUBJECTS = ["0190", "0191"]
SINGLE_LAYER_CONDUCTIVITY = (0.3,)

# Epoch rejection thresholds, ADDED HERE SINCE WE USE IN BOTH 06 AND 07
REJECT = {
    "grad": 4000e-13,  # T / m (gradiometers)
    "mag": 4e-12,      # T (magnetometers)
}


# ------------------------------------------------------------------
# DECODING (07_decoding.py)
# ------------------------------------------------------------------
# Posterior (early visual) ROI on fsaverage, aparc (Desikan-Killiany) parcellation
DECODING_PARC = "aparc"
DECODING_ROI_LABELS = [
    f"{name}-{hemi}"
    for name in ["lateraloccipital", "cuneus", "pericalcarine", "lingual"]
    for hemi in ["lh", "rh"]
]

# Window (s) used to summarise / test "early" decoding (H3 and H4).
# The full epoch (-0.2 to 0.7 s) is still decoded; the pre-stimulus part is a
# sanity check that should sit at chance.
DECODING_TEST_WINDOW = (0.0, 0.3)

DECODING_N_CV = 10

# PAS grouping for H4: 1+2 --> low (0), 3+4 --> high (1)
PAS_LOW = [1, 2]
PAS_HIGH = [3, 4]

# Minimum trials per (PAS group * orientation) cell needed to run H4
MIN_TRIALS_PER_CELL = 20


# ------------------------------------------------------------------
# PATHS
# ------------------------------------------------------------------
# determining the user to find a nice place to save derivatives 
p = Path(__file__)

uCloud_user = next(
    part for part in p.parts
    if "#" in part and part.split("#")[1].isdigit()
)


fnames = FileNames()
fnames.add('root', '/work')
fnames.add('raw', '{root}/raw')


fnames.add('subjects_dir', '{root}/freesurfer')
fnames.add('ucloud_memberfiles', '{root}'+f'/{uCloud_user}')
fnames.add('derivatives', '{ucloud_memberfiles}/derivatives')
fnames.add('meg_derivatives', '{derivatives}/MEG')


fnames.add('sub_meg_derivatives', '{meg_derivatives}/{subject}')
fnames.add('sub_raw', '{raw}/{subject}/{date}/workshop_2026_raw.fif')

# subject level derivatives
fnames.add('sub_filtered', '{sub_meg_derivatives}/{subject}_filtered_{l_freq}-{h_freq}_{method}_meg.fif')
fnames.add('sub_filtered_ica', '{sub_meg_derivatives}/{subject}_filtered_{l_freq}-{h_freq}_{method}_ICA_meg.fif')
fnames.add('sub_ica', '{sub_meg_derivatives}/{subject}_ica.fif')
fnames.add('sub_filtered_ica_epochs', '{sub_meg_derivatives}/{subject}_filtered_{l_freq}-{h_freq}_{method}_ICA-epo.fif')
fnames.add('sub_behav', '{root}/behav/{subject}_experiment_data.csv')

# reports
fnames.add('reports', '{derivatives}/reports')
fnames.add('anatomy_report', '{reports}/{subject}/{subject}_anatomy_report.h5')
fnames.add('preproc_report', '{reports}/{subject}/{subject}_preproc_report.h5')
fnames.add('src_space_report', '{reports}/{subject}/{subject}_stcs_report.h5')

# bem
fnames.add('bem_model', '{sub_meg_derivatives}/{subject}_bem.fif')
fnames.add('bem_sol', '{sub_meg_derivatives}/{subject}_bem_solution.fif')

# source spaces
fnames.add('src_surface', '{sub_meg_derivatives}/{subject}_surface-spacing-{surf_spacing}-src.fif')
fnames.add('src_volume', '{sub_meg_derivatives}/{subject}_volume-spacing-{vol_spacing}mm-src.fif')
fnames.add('src_combined', '{sub_meg_derivatives}/{subject}_combined-surface-spacing-{surf_spacing}-volume-spacing-{vol_spacing}mm-src.fif')

#morph
fnames.add('src_morph', '{sub_meg_derivatives}/{subject}_fsaverage_morph.h5')

#trans
fnames.add('head_mri_t', '{root}/freesurfer/trans/{subject}_head_mri-trans.fif')

#forward solution
fnames.add('fwd_surf', '{sub_meg_derivatives}/{subject}_forward_sol_surface-fwd.fif')

#stc saving pickle
fnames.add('stc', '{sub_meg_derivatives}/{subject}_stcs.pkl')

# decoding
fnames.add('decoding_results', '{sub_meg_derivatives}/{subject}_decoding_orientation.npz')
fnames.add('decoding_report', '{reports}/{subject}/{subject}_decoding_report.h5')

# group level figures
fnames.add('figures', '{derivatives}/figures')

