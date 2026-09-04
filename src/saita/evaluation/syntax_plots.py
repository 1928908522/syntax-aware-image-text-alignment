"""Plot the structural-interference correlation result."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from saita.evaluation.syntax_analysis import SyntaxInterferenceResult


def plot_syntax_interference(
    result: SyntaxInterferenceResult,
    output_path: Path,
    language: str = "en",
    font_family: str | None = None,
    dpi: int = 300,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError("Install the project 'figures' extra") from error
    if font_family:
        plt.rcParams["font.family"] = font_family
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        }
    )
    if language == "zh":
        x_label = "句法结构相似度区间"
        y_label = "平均特征相似度（图像-负文本）"
    elif language == "en":
        x_label = "Syntactic similarity interval"
        y_label = "Mean image-negative similarity"
    else:
        raise ValueError("language must be 'en' or 'zh'")

    intervals = [item.interval for item in result.bins]
    counts = [item.sample_count for item in result.bins]
    means = [item.mean_image_text_similarity for item in result.bins]
    x = np.arange(len(intervals))
    figure, axis = plt.subplots(figsize=(3.35, 2.75))
    axis.plot(x, means, linewidth=1.8, marker="o", markersize=5, color="#4C78A8")
    axis.fill_between(x, means, alpha=0.16, color="#4C78A8")
    span = max(means) - min(means) if len(means) > 1 else 0.1
    axis.set_ylim(min(means) - span * 0.30, max(means) + span * 0.25)
    for index, (mean, count) in enumerate(zip(means, counts)):
        axis.text(index, mean + span * 0.055, f"{mean:.3f}", ha="center", fontsize=9, fontweight="bold")
        axis.text(index, mean - span * 0.22, f"n={count}", ha="center", fontsize=9, color="#555555")
    p_value = min(result.spearman_p_value, result.pearson_p_value)
    p_text = "< 0.001" if p_value < 0.001 else f"= {p_value:.3f}"
    statistics = (
        f"Spearman rho = {result.spearman_correlation:.4f}\n"
        f"Pearson r = {result.pearson_correlation:.4f}\n"
        f"p {p_text}"
    )
    axis.text(
        0.04,
        0.95,
        statistics,
        transform=axis.transAxes,
        va="top",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.5", "facecolor": "white", "edgecolor": "#555555", "alpha": 0.95},
    )
    axis.set_xticks(x[::2], intervals[::2])
    from matplotlib.ticker import MaxNLocator

    axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
    axis.tick_params(axis="both", which="major", labelsize=9, width=0.8, length=3.5)
    axis.set_xlabel(x_label, fontsize=11, labelpad=4)
    axis.set_ylabel(y_label, fontsize=11, labelpad=4)
    axis.grid(linestyle=":", alpha=0.4)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout(pad=0.4)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
