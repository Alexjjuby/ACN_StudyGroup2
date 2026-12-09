import mne
from pathlib import Path
import pickle
import pandas as pd

from params import SRC_SPACING, VOL_SPACING, L_FREQ, H_FREQ, FILT_METHOD, MINIMUM_NORM_METHOD, fnames, REJECT
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report


if __name__ == "__main__":
    parser = setup_argparser(description="Compute source time courses from epochs", subject=True)
    args = parser.parse_args()
    subject = args.subject


    # ------------------------------------------------------------------
    # Prepare to load all the needed elements
    # ------------------------------------------------------------------
    
    src_path = fnames.src_surface(subject=subject, surf_spacing=SRC_SPACING)
    fwd_path = fnames.fwd_surf(subject=subject)
    morph_path = fnames.src_morph(subject=subject)
    epochs_path = fnames.sub_filtered_ica_epochs(subject=subject, l_freq = L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)
    behav_path = fnames.sub_behav(subject=subject) # behavioural data path

    # ------------------------------------------------------------------
    # Load epochs, and choose a subset of them (all targets for example as you may run into memory problems otherwise)
    # Adding behav data aswell in this step.
    # ------------------------------------------------------------------
    epochs = mne.read_epochs(epochs_path)
    behav_data = pd.read_csv(behav_path)



    # Repeat each behavioral row 4 times
    behav_data_expanded = behav_data.loc[
    behav_data.index.repeat(4)
    ].reset_index(drop=True)

    # Add epoch type, repeating for every trial
    behav_data_expanded["epoch_type"] = [
        epoch_type
        for _ in range(len(behav_data))
        for epoch_type in ["target", "mask", "response", "PAS_rating"]
    ]
    # add information to epochs
    epochs.metadata = behav_data_expanded

    #dropping any bad epochs
    epochs.drop_bad(
    reject=REJECT)

    # relevant epochs, we are interested in stimulus since decoding orientation
    epochs = epochs["stimulus"]


    # ------------------------------------------------------------------
    # Open a report
    # ------------------------------------------------------------------
    report_path = fnames.src_space_report(subject=subject)
    report = setup_report(report_path, title=f"STCS Report | {subject} ")


    # ------------------------------------------------------------------
    # Compute covariance between sensors for whitening and add to report
    # ------------------------------------------------------------------    
    # Compute noise covariance
    noise_cov = mne.compute_covariance(inst=epochs, tmin=None, tmax=0)

    # add covariance to report
    report.add_covariance(noise_cov, 
    info=epochs.info, 
    title=f"Noise covariance for {subject}",
    replace=True)

    # ------------------------------------------------------------------
    # Inverse
    # ------------------------------------------------------------------    
    fwd = mne.read_forward_solution(fwd_path)

    # TODO: make inverse operator
    inv = mne.minimum_norm.make_inverse_operator(
    epochs.info, 
    fwd,
    noise_cov
    )

    # ------------------------------------------------------------------
    # Get source time courses
    # ------------------------------------------------------------------ 
    stcs = mne.minimum_norm.apply_inverse_epochs(
        epochs, inv,
        method=MINIMUM_NORM_METHOD,
        lambda2=1.0 / 9.0
    )

    # ------------------------------------------------------------------
    # Morph to fsaverage to we can analyse at group level
    # ------------------------------------------------------------------ 
    morph = mne.read_source_morph(morph_path)
    stcs_morphed = [morph.apply(stc) for stc in stcs]

    # ------------------------------------------------------------------
    # Save morphed source time courses
    # ------------------------------------------------------------------ 
    # TODO: DEFINE WHERE YOU WANT TO SAVE THE STCS. We'll save them using pickle, so use .pkl as file ending
    stcs_path = fnames.stc(subject=subject)

    with open(stcs_path, "wb") as f:
        pickle.dump(stcs_morphed, f)

    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------ 
    save_report(report, report_path)