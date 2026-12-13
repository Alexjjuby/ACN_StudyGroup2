import numpy as np
from scipy.stats import ttest_1samp, ttest_rel
import matplotlib.pyplot as plt

from pathlib import Path
from params import fnames, DATES, DECODING_TEST_WINDOW


def stats_h3(window_acc):
    # one-sided one-sample t-test: is accuracy above chance (0.5)?
    window_acc = np.asarray(window_acc, dtype=float)

    t_stat, p_value = ttest_1samp(window_acc, 0.5, alternative="greater")
    cohens_d = (window_acc.mean() - 0.5) / window_acc.std(ddof=1)

    print("H3: One-sample t-test, accuracy > 0.5")
    print(f"t({len(window_acc) - 1}) = {t_stat:.3f}, p = {p_value:.5f}, d = {cohens_d:.3f}")
    print(f"Mean accuracy = {window_acc.mean():.3f}")

    return t_stat, p_value


def stats_h4(window_acc_high, window_acc_low):
    # one-sided paired t-test: is accuracy higher for high PAS than for low PAS?
    window_acc_high = np.asarray(window_acc_high, dtype=float)
    window_acc_low = np.asarray(window_acc_low, dtype=float)

    t_stat, p_value = ttest_rel(window_acc_high, window_acc_low, alternative="greater")
    diff = window_acc_high - window_acc_low
    cohens_d = diff.mean() / diff.std(ddof=1)

    print("H4: Paired t-test, accuracy PAS 3+4 > PAS 1+2")
    print(f"t({len(diff) - 1}) = {t_stat:.3f}, p = {p_value:.5f}, d = {cohens_d:.3f}")
    print(f"Mean difference = {diff.mean():.3f}")

    return t_stat, p_value


def plot_h3(times, acc, window_acc, tmin_stats, tmax_stats, savepath=None):

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300, width_ratios=[2, 1])

    # Plot group average decoding accuracy over time
    mean = acc.mean(axis=0) * 100
    sem = acc.std(axis=0, ddof=1) / np.sqrt(len(acc)) * 100

    axes[0].axvspan(tmin_stats, tmax_stats, color="grey", alpha=0.25, label="Test window")
    axes[0].plot(times, mean, color="darkgreen", linewidth=2, label="Group mean")
    axes[0].fill_between(times, mean - sem, mean + sem, color="darkgreen", alpha=0.2)

    axes[0].axhline(50, color="black", linewidth=1, label="Chance")
    axes[0].axvline(0, color="grey", linestyle="--", linewidth=0.8)
    axes[0].set(
        xlabel="Time (s)",
        ylabel="Accuracy (%)",
        title=f"Orientation decoding"
    )
    axes[0].legend(frameon=False, loc="upper left")

    # Plot each participants mean accuracy in the test window
    x = np.zeros(len(window_acc))
    axes[1].scatter(x, np.array(window_acc) * 100, color="grey", alpha=0.7, zorder=3)
    axes[1].scatter(0, np.mean(window_acc) * 100, color="darkgreen", edgecolor="black", s=80, zorder=2, label="Group mean")

    axes[1].axhline(50, color="black", linewidth=1, label="Chance")
    axes[1].set_xticks([0])
    axes[1].set_xticklabels(["Participants"])
    axes[1].set_xlim([-0.5, 0.5])
    axes[1].set(
        ylabel="Mean accuracy (%)",
        title=f"Mean accuracy: 0.0–0.3 s"
    )
    axes[1].legend(frameon=False)

    # Aesthetics: remove top and right spines
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()

    if savepath is not None:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")

    plt.show()

    return fig, axes


def plot_h4(times, acc_low, acc_high, window_acc_low, window_acc_high, tmin_stats, tmax_stats, savepath=None):

    colours = ["tab:blue", "tab:red"]
    conditions = ["PAS 1+2", "PAS 3+4"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300, width_ratios=[2, 1])

    # Plot group average decoding accuracy over time for each PAS group
    axes[0].axvspan(tmin_stats, tmax_stats, color="grey", alpha=0.25, label="Test window")

    for i, acc in enumerate([acc_low, acc_high]):
        mean = acc.mean(axis=0) * 100
        sem = acc.std(axis=0, ddof=1) / np.sqrt(len(acc)) * 100

        axes[0].plot(times, mean, color=colours[i], linewidth=2, label=conditions[i])
        axes[0].fill_between(times, mean - sem, mean + sem, color=colours[i], alpha=0.2)

    axes[0].axhline(50, color="black", linewidth=1, label="Chance")
    axes[0].axvline(0, color="grey", linestyle="--", linewidth=0.8)
    axes[0].set(
        xlabel="Time (s)",
        ylabel="Accuracy (%)",
        title=f"Orientation decoding by PAS"
    )
    axes[0].legend(frameon=False, loc="upper left")

    # Paired participant-level plot
    x = np.array([0, 1])

    for low, high in zip(window_acc_low, window_acc_high):
        axes[1].plot(x, [low * 100, high * 100], marker="o", color="grey", alpha=0.7, linewidth=1, zorder=3)

    # Overlay condition means
    for i, window_acc in enumerate([window_acc_low, window_acc_high]):
        axes[1].scatter(i, np.mean(window_acc) * 100, color=colours[i], edgecolor="black", s=80, zorder=2, label=f"{conditions[i]} mean")

    axes[1].axhline(50, color="black", linewidth=1, label="Chance")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(conditions)
    axes[1].set_xlim([-0.5, 1.5])
    axes[1].set(
        ylabel="Mean accuracy (%)",
        title=f"Mean accuracy: 0.0–0.3 s"
    )
    axes[1].legend(frameon=False)

    # Aesthetics: remove top and right spines
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()

    if savepath is not None:
        fig.savefig(savepath, dpi=300, bbox_inches="tight")

    plt.show()

    return fig, axes


if __name__ == "__main__":

    figure_path = Path(fnames.figures)
    figure_path.mkdir(exist_ok=True, parents=True)

    tmin_stats, tmax_stats = DECODING_TEST_WINDOW

    # ------------------------------------------------------------------
    # Load the decoding results from 07 for every subject
    # ------------------------------------------------------------------
    acc_h3 = []
    acc_low = []
    acc_high = []
    contrast_low = []
    contrast_high = []

    for subject in DATES.keys():
        results_path = fnames.decoding_results(subject=subject)

        if not results_path.exists():
            print(f"No decoding results for {subject}, skipping")
            continue

        results = np.load(results_path)
        times = results["times"]

        # average over CV folds
        acc_h3.append(results["h3_scores"].mean(axis=0))

        # H4 is only included if the subject had enough trials in 07
        if results["h4_done"]:
            acc_low.append(results["h4_scores_low"].mean(axis=0))
            acc_high.append(results["h4_scores_high"].mean(axis=0))
            contrast_low.append(results["h4_contrast_low"])
            contrast_high.append(results["h4_contrast_high"])
        else:
            print(f"{subject} has no H4 results, skipping for H4")

    acc_h3 = np.array(acc_h3)    # subjects x time points
    acc_low = np.array(acc_low)
    acc_high = np.array(acc_high)

    print(f"H3: {len(acc_h3)} subjects, H4: {len(acc_low)} subjects")

    # Find samples within the test window
    time_mask = (times >= tmin_stats) & (times <= tmax_stats)


    # ------------------------------------------------------------------
    # H3: Orientation decoding above chance
    # ------------------------------------------------------------------
    window_acc_h3 = acc_h3[:, time_mask].mean(axis=1)

    stats_h3(window_acc_h3)

    plot_h3(times, acc_h3, window_acc_h3, tmin_stats, tmax_stats, savepath=figure_path / "decoding_H3_results.png")


    # ------------------------------------------------------------------
    # H4: Higher decoding accuracy for high PAS than low PAS
    # ------------------------------------------------------------------
    window_acc_low = acc_low[:, time_mask].mean(axis=1)
    window_acc_high = acc_high[:, time_mask].mean(axis=1)

    stats_h4(window_acc_high, window_acc_low)

    plot_h4(times, acc_low, acc_high, window_acc_low, window_acc_high, tmin_stats, tmax_stats, savepath=figure_path / "decoding_H4_results.png")

    # contrast is higher for high PAS trials, which could explain a difference in H4
    print(f"Mean contrast, PAS 1+2: {np.mean(contrast_low):.3f}, PAS 3+4: {np.mean(contrast_high):.3f}")
