import mne
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from params import fnames, L_FREQ, H_FREQ, FILT_METHOD, REJECT, RANDOM_STATE, DECODING_PARC, DECODING_ROI_LABELS, DECODING_TEST_WINDOW, DECODING_N_CV, PAS_LOW, PAS_HIGH, MIN_TRIALS_PER_CELL
from utils.argparser import setup_argparser
from utils.logger import setup_report, save_report


# Removes the effect of contrast. Contrast is added as the last column of X,
# the regression is fitted on the training data only (from regress_out_effect_of_contrast_MVPA.ipynb)
class RegressOutContrast(BaseEstimator, TransformerMixin):

    def __init__(self, n_vertices):
        self.n_vertices = n_vertices

    def fit(self, X, y=None):
        data = X[:, :self.n_vertices]
        contrast = X[:, self.n_vertices]

        X_design = np.column_stack([np.ones(len(contrast)), contrast])
        self.beta_ = np.linalg.lstsq(X_design, data, rcond=None)[0]

        return self

    def transform(self, X):
        data = X[:, :self.n_vertices]
        contrast = X[:, self.n_vertices]

        X_design = np.column_stack([np.ones(len(contrast)), contrast])
        data_residuals = data - X_design @ self.beta_

        return data_residuals


if __name__ == "__main__":
    parser = setup_argparser(description="Decode target orientation in source space", subject=True)
    args = parser.parse_args()
    subject = args.subject


    # ------------------------------------------------------------------
    # Open a report
    # ------------------------------------------------------------------
    report_path = fnames.decoding_report(subject=subject)
    report = setup_report(report_path, title=f"Decoding Report | {subject} ")


    # ------------------------------------------------------------------
    # Load the stcs from 06
    # ------------------------------------------------------------------
    with open(fnames.stc(subject=subject), "rb") as f:
        stcs = pickle.load(f)


    # ------------------------------------------------------------------
    # Rebuild the metadata of the target epochs, same steps as in 06
    # ------------------------------------------------------------------
    epochs_path = fnames.sub_filtered_ica_epochs(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)
    epochs = mne.read_epochs(epochs_path)
    behav_data = pd.read_csv(fnames.sub_behav(subject=subject))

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
    epochs.metadata = behav_data_expanded

    # same rejection as in 06, so the epochs match the stcs
    epochs.drop_bad(reject=REJECT)
    epochs = epochs["stimulus"]

    metadata = epochs.metadata.reset_index(drop=True)
    times = epochs.times

    # check that the number of epochs matches the number of stcs
    if len(metadata) != len(stcs):
        raise RuntimeError(f"{len(stcs)} stcs but {len(metadata)} target epochs")

    # check that the trigger (stimulus/0 or stimulus/1) matches target_type from the behavioural file
    trigger_codes = epochs.events[:, 2]
    behav_triggers = np.where(metadata["target_type"] == "stimulus_0", epochs.event_id["stimulus/0"], epochs.event_id["stimulus/1"])
    if np.any(trigger_codes != behav_triggers):
        raise RuntimeError("Triggers and behavioural data do not match")

    # orientation: 0 = stimulus_0 (45 deg), 1 = stimulus_1 (135 deg)
    metadata["orientation"] = np.where(metadata["target_type"] == "stimulus_0", 0, 1)

    # combine PAS 1+2 (0) and PAS 3+4 (1) to have more trials
    metadata["pas_combined"] = np.where(metadata["subjective_response"].isin(PAS_LOW), 0, 1)

    # keep track of which stc belongs to which row
    metadata["index"] = range(len(metadata))


    # ------------------------------------------------------------------
    # Get the posterior ROI from the labels
    # ------------------------------------------------------------------
    labels = mne.read_labels_from_annot("fsaverage", parc=DECODING_PARC, subjects_dir=fnames.subjects_dir)
    roi_labels = [label for label in labels if label.name in DECODING_ROI_LABELS]

    # combine the labels into one ROI
    roi = roi_labels[0]
    for label in roi_labels[1:]:
        roi = roi + label

    # extract data in the ROI for every trial
    n_trials = len(stcs)
    roi_stc = stcs[0].in_label(roi)
    n_vertices, n_samples = roi_stc.data.shape

    X = np.empty((n_trials, n_vertices, n_samples))
    for i, stc in enumerate(tqdm(stcs, desc="Extracting ROI")):
        X[i] = stc.in_label(roi).data

    # free up memory
    del stcs

    print(f"ROI data shape: {X.shape}") # trials, vertices, timepoints


    # ------------------------------------------------------------------
    # Set up the classifier
    # ------------------------------------------------------------------
    ncv = DECODING_N_CV
    kfold = StratifiedKFold(ncv, shuffle=True, random_state=RANDOM_STATE)

    pipeline = Pipeline([
        ("regress_out_contrast", RegressOutContrast(n_vertices=n_vertices)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(random_state=99, C=1.0, max_iter=1000))
    ])

    # time points in the test window and before stimulus onset
    window = (times >= DECODING_TEST_WINDOW[0]) & (times <= DECODING_TEST_WINDOW[1])
    pre_stim = times < 0


    # ------------------------------------------------------------------
    # H3: Decode orientation from all target trials
    # ------------------------------------------------------------------
    # same number of trials for each orientation
    counts = metadata["orientation"].value_counts()
    print(counts)
    metadata_h3 = metadata.groupby("orientation").sample(n=counts.min(), random_state=RANDOM_STATE)

    idx = metadata_h3["index"].to_numpy()
    X_h3 = X[idx]
    y_h3 = metadata_h3["orientation"].to_numpy()
    contrast_h3 = metadata_h3["target_contrast"].to_numpy()

    scores_h3 = np.empty((ncv, n_samples))

    for t in tqdm(range(n_samples), desc="H3"): # loop over time points
        X_with_contrast = np.column_stack([X_h3[:, :, t], contrast_h3])

        scores_t = cross_val_score(pipeline, X_with_contrast, y_h3, cv=kfold)
        scores_h3[:, t] = scores_t

    print(f"H3 mean accuracy in test window: {scores_h3[:, window].mean():.3f}")
    print(f"H3 mean accuracy before stimulus: {scores_h3[:, pre_stim].mean():.3f}")

    # plot
    fig, ax = plt.subplots(1, 1, figsize=(10, 6), dpi=300)

    for score_cv in scores_h3:
        ax.plot(times, score_cv*100, alpha=0.1, linewidth=1, color="darkgreen")

    ax.plot(times, scores_h3.mean(axis=0)*100, linewidth=2, color="darkgreen", label="Decoding accuracy\nacross CV folds")

    ax.set_ylabel("Accuracy (%)")
    ax.set_xlabel("Time (s)")
    ax.axhline(50, color="black", linewidth=1, label="Chance")
    ax.axvline(0, color="grey", linestyle="--", label="Stimulus presentation")
    ax.axvspan(*DECODING_TEST_WINDOW, color="grey", alpha=0.25, label="Test window")
    ax.set_title(f"H3 | {subject} | Orientation decoding")

    for spine_label in ["top", "right"]:
        ax.spines[spine_label].set_visible(False)

    ax.legend(frameon=False, loc="upper left")
    plt.tight_layout()

    report.add_figure(fig, title="H3: Orientation decoding", replace=True)
    plt.close(fig)


    # ------------------------------------------------------------------
    # H4: Decode orientation, and compare accuracy for low vs high PAS
    # ------------------------------------------------------------------
    # one decoder is trained on both PAS groups, and the test trials are scored for each group separately
    counts = metadata.groupby(["pas_combined", "orientation"]).size()
    print(counts)

    results = {
        "times": times,
        "h3_scores": scores_h3,
        "h4_done": False
    }

    if counts.min() < MIN_TRIALS_PER_CELL:
        print(f"Skipping H4, too few trials ({counts.min()})")

    else:
        # same number of trials for each combination of PAS group and orientation
        metadata_h4 = metadata.groupby(["pas_combined", "orientation"]).sample(n=counts.min(), random_state=RANDOM_STATE)

        idx = metadata_h4["index"].to_numpy()
        X_h4 = X[idx]
        y_h4 = metadata_h4["orientation"].to_numpy()
        pas_h4 = metadata_h4["pas_combined"].to_numpy()
        contrast_h4 = metadata_h4["target_contrast"].to_numpy()

        # split on PAS group and orientation, so every fold has both PAS groups
        groups = pas_h4 * 2 + y_h4

        scores_low = np.empty((ncv, n_samples))
        scores_high = np.empty((ncv, n_samples))

        # loop over the splits
        for i, (train_inds, test_inds) in enumerate(kfold.split(X_h4[:, :, 0], groups)):

            # loop over the time points
            for t in tqdm(range(n_samples), desc=f"H4 split {i+1}/{ncv}"):
                X_with_contrast = np.column_stack([X_h4[:, :, t], contrast_h4])

                # train on all training trials
                pipeline.fit(X_with_contrast[train_inds], y_h4[train_inds])

                # test on low and high PAS trials separately
                test_low = test_inds[pas_h4[test_inds] == 0]
                test_high = test_inds[pas_h4[test_inds] == 1]

                scores_low[i, t] = pipeline.score(X_with_contrast[test_low], y_h4[test_low])
                scores_high[i, t] = pipeline.score(X_with_contrast[test_high], y_h4[test_high])

        print(f"H4 accuracy in test window, low PAS: {scores_low[:, window].mean():.3f}")
        print(f"H4 accuracy in test window, high PAS: {scores_high[:, window].mean():.3f}")

        # contrast is higher for high PAS, so we save it to report it
        contrast_low = contrast_h4[pas_h4 == 0].mean()
        contrast_high = contrast_h4[pas_h4 == 1].mean()
        print(f"Mean contrast, low PAS: {contrast_low:.3f}, high PAS: {contrast_high:.3f}")

        # plot
        fig, ax = plt.subplots(1, 1, figsize=(10, 6), dpi=300)

        ax.plot(times, scores_low.mean(axis=0)*100, linewidth=2, color="tab:blue", label="PAS 1+2")
        ax.plot(times, scores_high.mean(axis=0)*100, linewidth=2, color="tab:red", label="PAS 3+4")

        ax.set_ylabel("Accuracy (%)")
        ax.set_xlabel("Time (s)")
        ax.axhline(50, color="black", linewidth=1, label="Chance")
        ax.axvline(0, color="grey", linestyle="--", label="Stimulus presentation")
        ax.axvspan(*DECODING_TEST_WINDOW, color="grey", alpha=0.25, label="Test window")
        ax.set_title(f"H4 | {subject} | Orientation decoding by PAS")

        for spine_label in ["top", "right"]:
            ax.spines[spine_label].set_visible(False)

        ax.legend(frameon=False, loc="upper left")
        plt.tight_layout()

        report.add_figure(fig, title="H4: Orientation decoding by PAS", replace=True)
        plt.close(fig)

        results["h4_done"] = True
        results["h4_scores_low"] = scores_low
        results["h4_scores_high"] = scores_high
        results["h4_contrast_low"] = contrast_low
        results["h4_contrast_high"] = contrast_high


    # ------------------------------------------------------------------
    # Save results for the group analysis
    # ------------------------------------------------------------------
    results_path = fnames.decoding_results(subject=subject)
    np.savez(results_path, **results)


    # ------------------------------------------------------------------
    # Save report
    # ------------------------------------------------------------------
    save_report(report, report_path)
