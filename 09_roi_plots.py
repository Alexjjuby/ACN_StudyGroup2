import mne
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from pathlib import Path
from params import fnames, DATES, L_FREQ, H_FREQ, FILT_METHOD, REJECT, DECODING_PARC, DECODING_ROI_LABELS, DECODING_TEST_WINDOW, PAS_LOW


def load_metadata(subject):
    # rebuild the metadata of the target epochs, same steps as in 06 and 07
    epochs_path = fnames.sub_filtered_ica_epochs(subject=subject, l_freq=L_FREQ, h_freq=H_FREQ, method=FILT_METHOD)
    epochs = mne.read_epochs(epochs_path, verbose=False)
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

    epochs.drop_bad(reject=REJECT, verbose=False)
    epochs = epochs["stimulus"]

    return epochs.metadata.reset_index(drop=True), epochs.times


def plot_roi(labels, savepath=None):
    # plot the ROI labels on the fsaverage inflated surface, lateral and medial views of each hemisphere
    views = [
        ("lh", "lateral", -1, -1),
        ("lh", "medial", 1, 1),
        ("rh", "lateral", 1, 1),
        ("rh", "medial", -1, -1),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), dpi=300)

    for ax, (hemi, view, facing, anterior) in zip(axes.flatten(), views):
        surf_path = Path(fnames.subjects_dir) / "fsaverage" / "surf" / f"{hemi}.inflated"
        coords, _ = mne.read_surface(surf_path)

        # grey brain, coloured ROI vertices
        colours = np.full((len(coords), 4), 0.0)
        colours[:, :3] = 0.8
        colours[:, 3] = 1

        for label in labels:
            if label.hemi == hemi:
                colours[label.vertices] = label.color

        # depth towards the viewer, only keep the half of the brain facing the viewer
        depth = coords[:, 0] * facing
        keep = depth > np.median(depth)

        # shade the grey vertices by depth to give a 3D look
        shade = (depth - depth.min()) / (depth.max() - depth.min())
        is_grey = np.all(colours[:, :3] == 0.8, axis=1)
        colours[is_grey, :3] = 0.55 + 0.35 * shade[is_grey, None]

        # draw the furthest vertices first
        order = np.argsort(depth[keep])
        x = coords[keep, 1][order] * anterior
        y = coords[keep, 2][order]

        ax.scatter(x, y, c=colours[keep][order], s=0.3, linewidths=0)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{hemi.upper()} {view}")

    # legend with one entry per label name
    handles = []
    for name in sorted({label.name.rsplit("-", 1)[0] for label in labels}):
        colour = [label.color for label in labels if label.name.startswith(name)][0]
        handles.append(Patch(color=colour, label=name))

    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.suptitle("Posterior ROI")
    fig.tight_layout(rect=[0, 0.05, 1, 1])

    if savepath is not None:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")

    plt.show()

    return fig, axes


def plot_grand_average(times, data, tmin_stats, tmax_stats, savepath=None):
    # data: subjects x time points, average over all target trials for each subject
    fig, ax = plt.subplots(1, 1, figsize=(10, 6), dpi=300)

    # data in Am, plot in pAm
    mean = data.mean(axis=0) * 1e12
    sem = data.std(axis=0, ddof=1) / np.sqrt(len(data)) * 1e12

    ax.axvspan(tmin_stats, tmax_stats, color="grey", alpha=0.25, label="Test window")
    ax.plot(times, mean, color="darkgreen", linewidth=2, label="Grand average")
    ax.fill_between(times, mean - sem, mean + sem, color="darkgreen", alpha=0.2, label="SEM")
    ax.axvline(0, color="grey", linestyle="--", linewidth=0.8, label="Stimulus presentation")

    ax.set(
        xlabel="Time (s)",
        ylabel="Source amplitude (pAm)",
        title=f"Grand-average source activity in the posterior ROI (n = {len(data)})"
    )
    ax.legend(frameon=False, loc="upper left")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    if savepath is not None:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")

    plt.show()

    return fig, ax


if __name__ == "__main__":

    figure_path = Path(fnames.figures)
    figure_path.mkdir(exist_ok=True, parents=True)

    tmin_stats, tmax_stats = DECODING_TEST_WINDOW


    # ------------------------------------------------------------------
    # Get the posterior ROI from the labels (same as 07)
    # ------------------------------------------------------------------
    labels = mne.read_labels_from_annot("fsaverage", parc=DECODING_PARC, subjects_dir=fnames.subjects_dir, verbose=False)
    roi_labels = [label for label in labels if label.name in DECODING_ROI_LABELS]

    # combine the labels into one ROI
    roi = roi_labels[0]
    for label in roi_labels[1:]:
        roi = roi + label


    plot_roi(roi_labels, savepath=figure_path / "roi_labels.png")
   


    # ------------------------------------------------------------------
    # Average ROI activity per condition for every subject
    # ------------------------------------------------------------------
    roi_all = []
    roi_45, roi_135 = [], []
    roi_low, roi_high = [], []

    for subject in DATES.keys():
        stcs_path = fnames.stc(subject=subject)

        if not stcs_path.exists():
            print(f"No stcs for {subject}, skipping")
            continue

        print(f"Loading {subject}")
        metadata, times = load_metadata(subject)

        with open(stcs_path, "rb") as f:
            stcs = pickle.load(f)

        if len(metadata) != len(stcs):
            raise RuntimeError(f"{subject}: {len(stcs)} stcs but {len(metadata)} target epochs")

        # mean over the vertices in the ROI, for every trial -> trials x time points
        roi_data = np.array([stc.in_label(roi).data.mean(axis=0) for stc in stcs])

        # free up memory before loading the next subject
        del stcs

        orientation = metadata["target_type"].to_numpy()
        pas_low = metadata["subjective_response"].isin(PAS_LOW).to_numpy()

        # average over all trials, and within each condition
        roi_all.append(roi_data.mean(axis=0))
        roi_45.append(roi_data[orientation == "stimulus_0"].mean(axis=0))
        roi_135.append(roi_data[orientation == "stimulus_1"].mean(axis=0))
        roi_low.append(roi_data[pas_low].mean(axis=0))
        roi_high.append(roi_data[~pas_low].mean(axis=0))

    roi_all = np.array(roi_all)    # subjects x time points
    roi_45 = np.array(roi_45)
    roi_135 = np.array(roi_135)
    roi_low = np.array(roi_low)
    roi_high = np.array(roi_high)

    # save, so the plot can be remade without loading the stcs again
    np.savez(figure_path / "roi_timecourses.npz", times=times, roi_all=roi_all, roi_45=roi_45, roi_135=roi_135, roi_low=roi_low, roi_high=roi_high)


    # ------------------------------------------------------------------
    # Plot the grand average with SEM across subjects
    # ------------------------------------------------------------------
    plot_grand_average(times, roi_all, tmin_stats, tmax_stats, savepath=figure_path / "roi_grand_average.png")
