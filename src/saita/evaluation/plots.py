"""Publication-oriented plots for the evaluation analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from saita.evaluation.feature_analysis import (
    DEFAULT_NEGATIVE_KEYS,
    DEFAULT_PERTURBATION_NAMES,
    PerturbationTriplets,
    collect_perturbation_triplets,
    collect_kde_similarity_samples,
    collect_similarity_by_type,
    compute_distribution_overlap,
    compute_margin_statistics,
    sample_triplet_distances,
    shared_bin_edges,
)


def _pyplot(font_family: str | None):
    try:
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError("Install the project 'figures' extra") from error
    if font_family:
        plt.rcParams["font.family"] = font_family
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "lines.linewidth": 1.6,
        }
    )
    return plt


def _limit_numeric_ticks(axis, x_ticks: int = 5, y_ticks: int = 5) -> None:
    """Keep large numeric tick labels readable without changing axis limits."""
    from matplotlib.ticker import MaxNLocator

    axis.xaxis.set_major_locator(MaxNLocator(nbins=x_ticks))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=y_ticks))
    axis.tick_params(axis="both", which="major", labelsize=8.5, width=0.8, length=3.5)


def _limit_numeric_x_ticks(axis, x_ticks: int = 5) -> None:
    """Reduce horizontal numeric ticks while preserving categorical y ticks."""
    from matplotlib.ticker import MaxNLocator

    axis.xaxis.set_major_locator(MaxNLocator(nbins=x_ticks))
    axis.tick_params(axis="x", labelsize=8.5, width=0.8, length=3.5)


def _labels(language: str) -> dict[str, str]:
    if language == "zh":
        return {
            "baseline": "对比模型",
            "method": "本文模型",
            "histogram": "直方图",
            "positive": "正文本",
            "negative": "负文本",
            "anchor": "图像锚点",
            "margin_x": "判别间隔（正文本相似度 - 负文本相似度）",
            "margin_y": "密度 / 累积分布",
            "margin_title": "判别间隔分布与累积分布对比",
            "similarity": "相似度",
            "density": "密度",
            "overlap": "重叠区域",
            "dor_types": "各类扰动 DOR 对比",
            "dor_title": "扰动测试集下表征分布分析",
            "syntax_x": "句法结构相似度区间",
            "syntax_y": "平均特征相似度（图像-负文本）",
        }
    if language != "en":
        raise ValueError("language must be 'en' or 'zh'")
    return {
        "baseline": "Baseline",
        "method": "Ours",
        "histogram": "histogram",
        "positive": "Positive caption",
        "negative": "Negative caption",
        "anchor": "Image anchor",
        "margin_x": "Discrimination margin (positive - negative similarity)",
        "margin_y": "Density / cumulative probability",
        "margin_title": "Discrimination Margin Distribution",
        "similarity": "Cosine similarity",
        "density": "Density",
        "overlap": "Overlap",
        "dor_types": "DOR by Perturbation Type",
        "dor_title": "Representation Distribution Analysis",
        "syntax_x": "Syntactic similarity interval",
        "syntax_y": "Mean image-negative similarity",
    }


def _finish_figure(plt, figure, output_path: Path, dpi: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(figure)


def plot_margin_distribution(
    baseline: PerturbationTriplets,
    method: PerturbationTriplets,
    output_path: Path,
    bins: int = 30,
    language: str = "en",
    font_family: str | None = None,
    dpi: int = 300,
) -> dict[str, float]:
    plt = _pyplot(font_family)
    text = _labels(language)
    baseline_stats = compute_margin_statistics(baseline)
    method_stats = compute_margin_statistics(method)

    figure, axis = plt.subplots(figsize=(3.35, 2.45))
    axis.hist(
        baseline_stats.margins,
        bins=bins,
        alpha=0.38,
        density=True,
        color="#4C78A8",
        label=f"{text['baseline']} {text['histogram']}",
    )
    axis.hist(
        method_stats.margins,
        bins=bins,
        alpha=0.38,
        density=True,
        color="#E45756",
        label=f"{text['method']} {text['histogram']}",
    )
    for stats, color, label in (
        (baseline_stats, "#4C78A8", text["baseline"]),
        (method_stats, "#E45756", text["method"]),
    ):
        sorted_margin = np.sort(stats.margins)
        cdf = np.arange(1, len(sorted_margin) + 1) / len(sorted_margin)
        axis.plot(sorted_margin, cdf, color=color, linewidth=1.8, label=f"{label} CDF")
    axis.axvline(0, color="#333333", linestyle="--", linewidth=1.0)

    axis.set_xlabel(text["margin_x"], fontsize=10.5, labelpad=3)
    axis.set_ylabel(text["margin_y"], fontsize=10.5, labelpad=3)
    axis.legend(frameon=False, fontsize=8.5, ncol=2)
    _limit_numeric_ticks(axis, x_ticks=4, y_ticks=4)
    axis.grid(axis="y", linestyle=":", alpha=0.35)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout(pad=0.35)
    _finish_figure(plt, figure, output_path, dpi)
    return {
        "baseline_hn_accuracy": baseline_stats.accuracy,
        "method_hn_accuracy": method_stats.accuracy,
        "baseline_mean_margin": baseline_stats.mean,
        "method_mean_margin": method_stats.mean,
    }


def plot_similarity_kde(
    baseline_records,
    method_records,
    output_path: Path,
    max_negative_samples: int = 30_000,
    seed: int = 42,
    negative_keys: Sequence[str] = DEFAULT_NEGATIVE_KEYS,
    dataset_name: str = "Flickr30k",
    language: str = "en",
    font_family: str | None = None,
    dpi: int = 300,
) -> dict[str, float]:
    """Plot positive and global/local negative cosine-similarity KDE curves."""
    try:
        from scipy.stats import gaussian_kde
    except ImportError as error:
        raise ImportError("Install the project 'figures' extra") from error

    plt = _pyplot(font_family)
    text = _labels(language)
    baseline = collect_kde_similarity_samples(
        baseline_records, max_negative_samples, seed, negative_keys
    )
    method = collect_kde_similarity_samples(
        method_records, max_negative_samples, seed, negative_keys
    )
    grid = np.linspace(-0.5, 1.0, 700)

    figure, axis = plt.subplots(figsize=(3.35, 2.55))
    for samples, color, label in (
        (method, "#FF7F0E", text["method"]),
        (baseline, "#7F7F7F", text["baseline"]),
    ):
        positive_kde = gaussian_kde(samples.positive)
        positive_kde.set_bandwidth(positive_kde.factor * 0.9)
        negative_kde = gaussian_kde(samples.negative)
        negative_kde.set_bandwidth(negative_kde.factor * 0.9)
        positive_density = positive_kde(grid)
        negative_density = negative_kde(grid)
        axis.fill_between(grid, positive_density, color=color, alpha=0.38)
        axis.plot(
            grid,
            positive_density,
            color=color,
            linewidth=2.0,
            label=f"{label} {text['positive']}",
        )
        axis.plot(
            grid,
            negative_density,
            color=color,
            linewidth=2.0,
            linestyle="--",
            label=f"{label} {text['negative']}",
        )
        axis.axvline(
            samples.positive.mean(), color=color, linewidth=1.2, alpha=0.72
        )

    title = (
        f"{dataset_name}扰动测试集\n模型特征向量相似度KDE分布"
        if language == "zh"
        else f"{dataset_name} Perturbation Test Set\nFeature Similarity KDE"
    )
    axis.set_title(title, fontsize=10.5, pad=5)
    axis.set_xlabel(text["similarity"], fontsize=10.5, labelpad=3)
    axis.set_ylabel(text["density"], fontsize=10.5, labelpad=3)
    axis.set_xlim(-0.5, 1.0)
    axis.legend(
        frameon=True,
        fancybox=False,
        fontsize=7.8,
        ncol=2,
        loc="upper left",
        borderpad=0.35,
        handlelength=2.5,
        columnspacing=0.8,
    )
    _limit_numeric_ticks(axis, x_ticks=5, y_ticks=4)
    axis.grid(color="#C7C7C7", linewidth=0.6, alpha=0.65)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout(pad=0.4)
    _finish_figure(plt, figure, output_path, dpi)
    return {
        "baseline_positive_mean": float(baseline.positive.mean()),
        "baseline_negative_mean": float(baseline.negative.mean()),
        "method_positive_mean": float(method.positive.mean()),
        "method_negative_mean": float(method.negative.mean()),
        "negative_samples_per_model": float(len(method.negative)),
    }

def _shared_relative_projection(
    baseline: PerturbationTriplets,
    method: PerturbationTriplets,
    sample_count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    try:
        from sklearn.decomposition import PCA
    except ImportError as error:
        raise ImportError("scikit-learn is required for PCA figures") from error
    count = min(len(baseline.image), len(method.image), sample_count)
    if baseline.image.shape[1] != method.image.shape[1]:
        raise ValueError("Shared PCA requires baseline and method feature dimensions to match")
    rng = np.random.default_rng(seed)
    indices = rng.choice(min(len(baseline.image), len(method.image)), count, replace=False)
    arrays = (
        baseline.positive[indices] - baseline.image[indices],
        baseline.negative[indices] - baseline.image[indices],
        method.positive[indices] - method.image[indices],
        method.negative[indices] - method.image[indices],
    )
    reduced = PCA(n_components=2, random_state=seed).fit_transform(np.concatenate(arrays))
    split = tuple(np.split(reduced, 4))
    return (*split, float(count))


def _style_pca_axis(axis, title: str, text: dict[str, str]) -> None:
    axis.scatter(0, 0, marker="*", s=90, color="#F2CF5B", edgecolor="black", linewidth=0.6, label=text["anchor"], zorder=5)
    axis.set_title(title, fontsize=10.5, pad=3)
    axis.set_xlabel("PC1", fontsize=9.5, labelpad=2)
    axis.set_ylabel("PC2", fontsize=9.5, labelpad=2)
    axis.axhline(0, color="#999999", linestyle=":", linewidth=0.7)
    axis.axvline(0, color="#999999", linestyle=":", linewidth=0.7)
    axis.tick_params(axis="both", labelbottom=False, labelleft=False, length=0)
    axis.spines[["top", "right"]].set_visible(False)


def _set_pca_limits(axis, positive: np.ndarray, negative: np.ndarray) -> None:
    """Zoom each panel around its projected points while retaining the anchor."""
    points = np.vstack((positive, negative, np.zeros((1, 2))))
    lower = points.min(axis=0)
    upper = points.max(axis=0)
    padding = np.maximum((upper - lower) * np.array([0.06, 0.08]), 0.01)
    axis.set_xlim(lower[0] - padding[0], upper[0] + padding[0])
    axis.set_ylim(lower[1] - padding[1], upper[1] + padding[1])


def _pca_legend_handles(text: dict[str, str]):
    """Create prominent legend markers without changing scatter collections."""
    from matplotlib.lines import Line2D

    handles = (
        Line2D([], [], linestyle="none", marker="o", markersize=6.5, markerfacecolor="#2E8B57", markeredgecolor="none"),
        Line2D([], [], linestyle="none", marker="x", markersize=7.5, markeredgewidth=1.0, color="#F28E2B"),
        Line2D([], [], linestyle="none", marker="*", markersize=10, markerfacecolor="#F2CF5B", markeredgecolor="black"),
    )
    return handles, (text["positive"], text["negative"], text["anchor"])


def plot_anchor_relative_pca(
    baseline: PerturbationTriplets,
    method: PerturbationTriplets,
    output_path: Path,
    sample_count: int = 1500,
    seed: int = 42,
    language: str = "en",
    font_family: str | None = None,
    dpi: int = 300,
) -> None:
    plt = _pyplot(font_family)
    text = _labels(language)
    baseline_pos, baseline_neg, method_pos, method_neg, _ = _shared_relative_projection(
        baseline, method, sample_count, seed
    )
    figure, axes = plt.subplots(1, 2, figsize=(3.35, 1.85))
    for axis, positive, negative, title in (
        (axes[0], baseline_pos, baseline_neg, text["baseline"]),
        (axes[1], method_pos, method_neg, text["method"]),
    ):
        axis.scatter(positive[:, 0], positive[:, 1], s=4, alpha=0.62, marker="o", color="#2E8B57", edgecolors="none", label=text["positive"], zorder=3)
        axis.scatter(negative[:, 0], negative[:, 1], s=6, alpha=0.45, marker="x", color="#F28E2B", linewidths=0.35, label=text["negative"], zorder=2)
        _style_pca_axis(axis, title, text)
        _set_pca_limits(axis, positive, negative)
    handles, labels = _pca_legend_handles(text)
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0, 1, 0.80))
    _finish_figure(plt, figure, output_path, dpi)


def plot_structure_pca(
    baseline: PerturbationTriplets,
    method: PerturbationTriplets,
    output_path: Path,
    sample_count: int = 1500,
    seed: int = 42,
    language: str = "en",
    font_family: str | None = None,
    dpi: int = 300,
) -> dict[str, dict[str, float]]:
    plt = _pyplot(font_family)
    text = _labels(language)
    baseline_pos, baseline_neg, method_pos, method_neg, _ = _shared_relative_projection(
        baseline, method, sample_count, seed
    )
    figure, axes = plt.subplots(1, 2, figsize=(3.35, 1.85))
    statistics = {}
    for axis, positive, negative, key, title in (
        (axes[0], baseline_pos, baseline_neg, "baseline", text["baseline"]),
        (axes[1], method_pos, method_neg, "method", text["method"]),
    ):
        axis.scatter(positive[:, 0], positive[:, 1], s=4, alpha=0.58, marker="o", color="#2E8B57", edgecolors="none", label=text["positive"], zorder=3)
        axis.scatter(negative[:, 0], negative[:, 1], s=6, alpha=0.42, marker="x", color="#F28E2B", linewidths=0.35, label=text["negative"], zorder=2)
        _style_pca_axis(axis, title, text)
        _set_pca_limits(axis, positive, negative)
        centers = []
        radii = []
        for points, color, linestyle in (
            (positive, "#0072B2", "-"),
            (negative, "#D55E00", "--"),
        ):
            center = points.mean(axis=0)
            radius = float(np.mean(np.linalg.norm(points - center, axis=1)))
            centers.append(center)
            radii.append(radius)
            axis.add_patch(plt.Circle(center, radius, fill=False, color=color, linewidth=0.9, linestyle=linestyle, zorder=5))
        statistics[key] = {
            "center_distance": float(np.linalg.norm(centers[0] - centers[1])),
            "positive_radius": radii[0],
            "negative_radius": radii[1],
        }
    handles, labels = _pca_legend_handles(text)
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0, 1, 0.80))
    _finish_figure(plt, figure, output_path, dpi)
    return statistics


def plot_triplet_distances(
    baseline_records,
    method_records,
    output_path: Path,
    sample_count: int = 5000,
    seed: int = 42,
    dataset_name: str = "Flickr30k",
    language: str = "en",
    font_family: str | None = None,
    dpi: int = 300,
) -> dict[str, float]:
    plt = _pyplot(font_family)
    text = _labels(language)
    distances = sample_triplet_distances(
        baseline_records, method_records, sample_count, seed
    )
    figure, axes = plt.subplots(1, 2, figsize=(3.35, 2.0), sharex=True, sharey=True)
    colors = {"baseline": "#4C78A8", "method": "#E45756"}
    statistics = {}
    for axis, key in zip(axes, ("baseline", "method")):
        positive_distance, negative_distance = distances[key]
        axis.scatter(positive_distance, negative_distance, s=8, alpha=0.52, color=colors[key], edgecolors="none")
        limits = [min(positive_distance.min(), negative_distance.min()), max(positive_distance.max(), negative_distance.max())]
        axis.plot(limits, limits, color="#333333", linestyle="--", linewidth=1.0)
        axis.set_title(text[key], fontsize=10.5, pad=3)
        axis.set_xlabel(r"$d^{+}$", fontsize=10.5, labelpad=2)
        _limit_numeric_ticks(axis, x_ticks=3, y_ticks=3)
        axis.grid(linestyle=":", alpha=0.4)
        axis.spines[["top", "right"]].set_visible(False)
        statistics[key] = float(np.mean(negative_distance > positive_distance))
    axes[0].set_ylabel(r"$d^{-}$", fontsize=10.5, labelpad=2)

    figure.tight_layout(pad=0.4)
    _finish_figure(plt, figure, output_path, dpi)
    return statistics


def plot_distribution_overlap(
    baseline: PerturbationTriplets,
    method: PerturbationTriplets,
    output_path: Path,
    bins: int = 40,
    perturbation_names: Sequence[str] = DEFAULT_PERTURBATION_NAMES,
    language: str = "en",
    font_family: str | None = None,
    dpi: int = 300,
) -> dict[str, object]:
    plt = _pyplot(font_family)
    text = _labels(language)
    count = len(perturbation_names)
    baseline_pos, baseline_negatives = collect_similarity_by_type(baseline, count)
    method_pos, method_negatives = collect_similarity_by_type(method, count)
    baseline_all_neg = np.concatenate(baseline_negatives)
    method_all_neg = np.concatenate(method_negatives)
    overall_edges = shared_bin_edges(
        [baseline_pos, baseline_all_neg, method_pos, method_all_neg], bins
    )
    baseline_overlap = compute_distribution_overlap(
        baseline_pos, baseline_all_neg, overall_edges
    )
    method_overlap = compute_distribution_overlap(method_pos, method_all_neg, overall_edges)
    baseline_per_type = []
    method_per_type = []
    for baseline_negative, method_negative in zip(baseline_negatives, method_negatives):
        edges = shared_bin_edges(
            [baseline_pos, baseline_negative, method_pos, method_negative], bins
        )
        baseline_per_type.append(
            compute_distribution_overlap(baseline_pos, baseline_negative, edges).value
        )
        method_per_type.append(
            compute_distribution_overlap(method_pos, method_negative, edges).value
        )

    figure = plt.figure(figsize=(3.35, 6.4))
    grid = figure.add_gridspec(3, 1, height_ratios=(1.0, 1.0, 1.35), hspace=0.62)
    distribution_axes = (figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[1, 0]))
    for axis, overlap, title in (
        (distribution_axes[0], baseline_overlap, text["baseline"]),
        (distribution_axes[1], method_overlap, text["method"]),
    ):
        centers = (overlap.bin_edges[:-1] + overlap.bin_edges[1:]) / 2
        widths = np.diff(overlap.bin_edges)
        common = np.minimum(overlap.positive_histogram, overlap.negative_histogram)
        axis.bar(centers, overlap.positive_histogram, width=widths, alpha=0.28, color="#54A24B", label=text["positive"])
        axis.bar(centers, overlap.negative_histogram, width=widths, alpha=0.28, color="#F58518", label=text["negative"])
        axis.bar(centers, common, width=widths, alpha=0.72, color="#B279A2", label=text["overlap"])
        axis.set_title(f"{title} (DOR={overlap.value:.3f})", fontsize=11, pad=4)
        axis.set_xlabel(text["similarity"], fontsize=10, labelpad=3)
        axis.set_ylabel(text["density"], fontsize=10, labelpad=3)
        axis.legend(frameon=False, ncol=3, fontsize=9)
        _limit_numeric_ticks(axis, x_ticks=5, y_ticks=4)
        axis.spines[["top", "right"]].set_visible(False)
    axis = figure.add_subplot(grid[2, 0])
    positions = np.arange(count)
    axis.barh(positions + 0.17, baseline_per_type, height=0.32, color="#4C78A8", label=text["baseline"])
    axis.barh(positions - 0.17, method_per_type, height=0.32, color="#E45756", label=text["method"])
    axis.set_yticks(positions, perturbation_names)
    axis.set_ylim(count - 0.55, -1.6)
    axis.set_xlabel("DOR", fontsize=10.5, labelpad=3)
    axis.set_title(text["dor_types"], fontsize=11, pad=4)
    axis.tick_params(axis="y", labelsize=9)
    _limit_numeric_x_ticks(axis, x_ticks=5)
    axis.legend(frameon=False, fontsize=9, ncol=2, loc="upper center")
    for index, (baseline_value, method_value) in enumerate(zip(baseline_per_type, method_per_type)):
        axis.text(baseline_value + 0.008, index + 0.17, f"{baseline_value:.3f}", va="center", fontsize=9)
        axis.text(method_value + 0.008, index - 0.17, f"{method_value:.3f}", va="center", fontsize=9)
    axis.spines[["top", "right"]].set_visible(False)

    figure.subplots_adjust(left=0.18, right=0.96, bottom=0.07, top=0.98, hspace=0.62)
    _finish_figure(plt, figure, output_path, dpi)
    return {
        "baseline_overall_dor": baseline_overlap.value,
        "method_overall_dor": method_overlap.value,
        "baseline_per_type_dor": baseline_per_type,
        "method_per_type_dor": method_per_type,
    }


def triplets_from_records(records, negative_keys=DEFAULT_NEGATIVE_KEYS):
    return collect_perturbation_triplets(records, negative_keys)
