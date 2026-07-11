import json
import pathlib
from argparse import ArgumentParser
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import wilcoxon, friedmanchisquare
import itertools
import warnings

warnings.filterwarnings("ignore")

# Set style
plt.style.use("seaborn-v0_8-darkgrid")
sns.set_palette("husl")

# Y-axis range configuration for each metric
# Format: {'metric_name': (ymin, ymax)}
# Use None for auto-scaling
Y_AXIS_RANGES = {
    "diagrams": (0, 1.2),  # Example: diagrams from 0 to 1
    "nedit": (0, 5.0),  # Example: nedit from 0 to 2
    "fscore": (0, 1.2),  # Example: fscore from 0 to 1
    "texture": (0, 10.0),  # Example: texture from 0 to 0.8
    # If you don't want to limit a metric, use None:
    # 'texture': None,           # Will auto-scale
}


def load_paired_json_files(file_pattern):
    """
    Load JSON files and align metric values by shared sample identifiers.

    Diagram-conditioning errors are converted to out-of-distribution ratios
    so that lower values have the same interpretation as the other metrics.
    """
    files = file_pattern.glob("*.json")

    # First, load all data to determine common samples
    all_raw_data = {}
    metrics_of_interest = ["diagrams", "nedit", "fscore", "texture"]

    for file in files:
        file = str(file)
        with open(file, "r") as f:
            data = json.load(f)

        filename = file.split("/")[-1].replace(".json", "")
        all_raw_data[filename] = {}

        for sample_key, metrics in data.items():
            if sample_key in ["average", "stdev"]:
                continue

            for metric_name in metrics_of_interest:
                if metric_name in metrics:
                    if metric_name not in all_raw_data[filename]:
                        all_raw_data[filename][metric_name] = {}

                    all_raw_data[filename][metric_name][sample_key] = metrics[
                        metric_name
                    ]

    # Verify all models have the same samples
    if len(all_raw_data) > 1:
        models = list(all_raw_data.keys())
        reference_samples = set()
        for metric in metrics_of_interest:
            if metric in all_raw_data[models[0]]:
                reference_samples = set(all_raw_data[models[0]][metric].keys())
                break

        for model in models[1:]:
            for metric in metrics_of_interest:
                if metric in all_raw_data[model]:
                    current_samples = set(all_raw_data[model][metric].keys())
                    if current_samples != reference_samples:
                        print(f"WARNING: {model} has different samples for {metric}")
                        print(
                            f"  Expected {len(reference_samples)} but got {len(current_samples)}"
                        )

    # Convert to format needed for analysis (preserving pairing)
    paired_data = {}
    for metric in metrics_of_interest:
        paired_data[metric] = {}
        for model in all_raw_data.keys():
            if metric in all_raw_data[model]:
                # Sort by sample name to maintain consistent ordering
                samples = sorted(all_raw_data[model][metric].items())

                # Transform diagrams metric: use 1 - value (error instead of accuracy)
                if metric == "diagrams":
                    values = [1.0 - s[1] for s in samples]
                else:
                    values = [s[1] for s in samples]

                paired_data[metric][model] = {
                    "sample_names": [s[0] for s in samples],
                    "values": values,
                }

    return paired_data, all_raw_data


def plot_all_metrics_paired_grid(
    paired_data, y_ranges=None, figsize=(18, 6), add_brackets: bool = True
):
    """Create metric boxplots with optional significance brackets."""
    metrics = ["diagrams", "nedit", "texture"]

    # Use GridSpec to create space below each subplot for brackets
    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=figsize)
    outer_grid = gridspec.GridSpec(1, 3, figure=fig, hspace=0.3, wspace=0.3)
    axes = []

    if y_ranges is None:
        y_ranges = {}

    for idx, metric in enumerate(metrics):
        if metric not in paired_data:
            ax = fig.add_subplot(outer_grid[idx])
            ax.text(0.5, 0.5, f"No data for {metric}", ha="center", va="center")
            ax.set_title(metric.upper())
            axes.append(ax)
            continue

        if add_brackets:
            # Create a subplot with extra space at the bottom (height ratio 10:1.5)
            gs_inner = gridspec.GridSpecFromSubplotSpec(
                2, 1, subplot_spec=outer_grid[idx], height_ratios=[10, 2.5], hspace=0.1
            )

            ax_main = fig.add_subplot(gs_inner[0])  # Main plot
            ax_bracket = fig.add_subplot(gs_inner[1])  # Bracket area
        else:
            ax_main = fig.add_subplot(outer_grid[idx])

        models = list(paired_data[metric].keys())
        all_values = [paired_data[metric][model]["values"] for model in models]

        # Create boxplot on main axis
        bp = ax_main.boxplot(
            all_values,
            labels=models,
            patch_artist=True,
            showmeans=True,
            meanline=True,
            meanprops={"linestyle": "--", "color": "red", "linewidth": 1.5},
            medianprops={"linewidth": 2, "color": "darkblue"},
            whiskerprops={"linewidth": 1},
            capprops={"linewidth": 1},
            flierprops={
                "marker": "o",
                "markerfacecolor": "gray",
                "markersize": 3,
                "alpha": 0.5,
            },
        )

        # Color the boxes
        colors = sns.color_palette("Set2", len(models))
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        # Set y-axis limits
        all_vals_flat = [val for sublist in all_values for val in sublist]
        data_max = max(all_vals_flat)
        data_min = min(all_vals_flat)
        data_range = data_max - data_min

        if metric in y_ranges and y_ranges[metric] is not None:
            y_min, y_max = y_ranges[metric]
            ax_main.set_ylim(y_min, y_max)
        else:
            y_min, y_max = data_min - data_range * 0.05, data_max + data_range * 0.1
            ax_main.set_ylim(y_min, y_max)

        # Perform significance tests
        significant_pairs, overall_sig = perform_paired_significance_tests(
            paired_data, metric, verbose=False
        )

        if add_brackets:
            # Draw brackets in the bracket axis (below x-axis)
            if significant_pairs:
                # Hide x-axis for bracket axis, remove spines
                ax_bracket.spines["top"].set_visible(False)
                ax_bracket.spines["right"].set_visible(False)
                ax_bracket.spines["left"].set_visible(False)
                ax_bracket.spines["bottom"].set_visible(False)
                ax_bracket.set_xticks([])
                ax_bracket.set_yticks([])

                # Set x-axis limits to match main plot
                ax_bracket.set_xlim(0.5, len(models) + 0.5)
                ax_bracket.set_ylim(-0.5, 0.5)

            # Prepare bracket list
            bracket_list = []
            for model1, model2, p_value, stat, effect_size in significant_pairs:
                idx1 = models.index(model1)
                idx2 = models.index(model2)
                x1, x2 = min(idx1 + 1, idx2 + 1), max(idx1 + 1, idx2 + 1)
                if p_value < 0.001:
                    sig_text = "***"
                elif p_value < 0.01:
                    sig_text = "**"
                else:
                    sig_text = "*"
                bracket_list.append((x1, x2, sig_text))

            # Sort brackets by width (shortest first for better stacking)
            bracket_list.sort(key=lambda x: (x[1] - x[0], x[0]))

            # Assign levels to avoid overlap
            levels = []
            for x1, x2, sig_text in bracket_list:
                level = 0
                while any(
                    not (x2 < ex1 or x1 > ex2) and lvl == level
                    for ex1, ex2, _, lvl in levels
                ):
                    level += 1
                levels.append((x1, x2, sig_text, level))

            # Draw brackets
            bracket_height = 0.15
            level_spacing = 0.2
            for x1, x2, sig_text, level in levels:
                y_pos = 0.1 - (level * level_spacing)
                # Draw horizontal line
                ax_bracket.plot([x1, x2], [y_pos, y_pos], "k-", linewidth=1.2)
                # Draw vertical ticks
                ax_bracket.plot(
                    [x1, x1], [y_pos, y_pos + bracket_height], "k-", linewidth=1.2
                )
                ax_bracket.plot(
                    [x2, x2], [y_pos, y_pos + bracket_height], "k-", linewidth=1.2
                )
                # Add significance text
                mid_x = (x1 + x2) / 2
                ax_bracket.text(
                    mid_x,
                    y_pos + bracket_height * 0.1,
                    sig_text,
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )

        # Customize main subplot
        metric_title = metric.upper()
        if metric == "nedit":
            metric_title = "Edit Distance"
        if metric == "diagrams":
            metric_title = "OOD Notes Ratio"
        if metric == "texture":
            metric_title = "Texture Distance"
        elif metric == "fscore":
            metric_title = "F-Score"

        ax_main.set_title(metric_title, fontsize=12, fontweight="bold")
        ax_main.set_ylabel(metric, fontsize=10)

        # Enhanced grid for clarity
        ax_main.grid(
            True, alpha=0.4, axis="y", linestyle="-", linewidth=0.8, color="gray"
        )
        ax_main.grid(True, alpha=0.2, axis="x", linestyle="--", linewidth=0.5)
        ax_main.set_axisbelow(True)

        # Add light horizontal line at y=0 if it's within range
        if y_min <= 0 <= y_max:
            ax_main.axhline(
                y=0, color="black", linestyle=":", linewidth=0.8, alpha=0.5, zorder=1
            )

        # Remove x-axis label from main plot (bracket axis will handle the space)
        ax_main.set_xlabel("")

        axes.append(ax_main)

    return fig


def perform_paired_significance_tests(paired_data, metric_name, verbose=True):
    """
    Run Friedman and Bonferroni-corrected Wilcoxon tests for one metric.
    """
    models = list(paired_data[metric_name].keys())
    model_values = [paired_data[metric_name][model]["values"] for model in models]
    n_models = len(models)
    n_samples = len(model_values[0])

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"{metric_name.upper()} - PAIRED ANALYSIS (n={n_samples} paired samples)")
        print(f"{'=' * 60}")

    # Overall test: Friedman test
    if n_models >= 3:
        friedman_stat, friedman_p = friedmanchisquare(*model_values)
        if verbose:
            print(f"\nOverall Friedman test:")
            print(f"  χ² = {friedman_stat:.4f}, p = {friedman_p:.6e}")
            print(
                f"  Significant difference across models: {'✓ YES' if friedman_p < 0.05 else '✗ NO'}"
            )

        overall_sig = friedman_p < 0.05
    else:
        overall_sig = None

    # Pairwise comparisons with Wilcoxon signed-rank test
    if verbose:
        print(f"\nPairwise comparisons (Wilcoxon signed-rank test):")
        print(
            f"  {'Comparison':<30} {'W statistic':<12} {'p-value':<12} {'Significant':<10} {'Effect size r':<12}"
        )
        print(f"  {'-' * 70}")

    significant_pairs = []
    n_comparisons = len(list(itertools.combinations(models, 2)))
    bonferroni_alpha = 0.05 / n_comparisons if n_comparisons > 0 else 0.05

    for model1, model2 in itertools.combinations(models, 2):
        values1 = paired_data[metric_name][model1]["values"]
        values2 = paired_data[metric_name][model2]["values"]

        try:
            stat, p_value = wilcoxon(values1, values2)

            # Calculate effect size r = |Z| / sqrt(n)
            n = len(values1)
            expected_w = n * (n + 1) / 4
            var_w = n * (n + 1) * (2 * n + 1) / 24
            z_score = (stat - expected_w) / np.sqrt(var_w)
            effect_size = abs(z_score) / np.sqrt(n)

            is_significant = p_value < bonferroni_alpha

            significance_marker = ""
            if is_significant:
                if p_value < 0.001:
                    significance_marker = "***"
                elif p_value < 0.01:
                    significance_marker = "**"
                else:
                    significance_marker = "*"
                significant_pairs.append((model1, model2, p_value, stat, effect_size))

            if verbose:
                print(
                    f"  {model1:<12} vs {model2:<12} {stat:<12.2f} {p_value:<12.4e} {significance_marker:<10} {effect_size:<12.3f}"
                )
        except Exception as e:
            if verbose:
                print(f"  {model1} vs {model2}: Error - {e}")

    if verbose and n_models >= 3:
        print(f"\n  Bonferroni-corrected α = {bonferroni_alpha:.6f}")

    return significant_pairs, overall_sig


def main():
    """Load paired metric files, print tests, and save the comparison outputs."""
    parser = ArgumentParser()
    parser.add_argument("--no-bracket", action="store_false")
    parser.add_argument("-w", "--width", type=int, default=18)
    parser.add_argument("-H", "--height", type=int, default=6)
    parser.add_argument("path", type=str)

    args = parser.parse_args()
    PATH = pathlib.Path(args.path)

    print("=" * 70)
    print("LOADING PAIRED DATA (Same Test Set Across Models)")
    print("=" * 70)

    paired_data, raw_data = load_paired_json_files(PATH)

    if not paired_data:
        print("No data loaded. Check file pattern.")
        return

    # Print dataset info
    first_metric = list(paired_data.keys())[0]
    first_model = list(paired_data[first_metric].keys())[0]
    n_samples = len(paired_data[first_metric][first_model]["values"])
    n_models = len(paired_data[first_metric])

    print(f"\n✓ Data loaded successfully!")
    print(f"  - {n_models} model configurations")
    print(f"  - {n_samples} paired samples per model")
    print(f"  - Design: 100% paired (identical test set)")

    # Generate significance report for all metrics
    metrics = ["diagrams", "nedit", "fscore", "texture"]
    for metric in metrics:
        if metric in paired_data:
            perform_paired_significance_tests(paired_data, metric, verbose=True)

    # Create the configured metric grid.
    print("\n" + "=" * 70)
    print("CREATING VISUALIZATION")
    print("=" * 70)

    fig = plot_all_metrics_paired_grid(
        paired_data,
        y_ranges=Y_AXIS_RANGES,
        figsize=(args.width, args.height),
        add_brackets=args.no_bracket,
    )
    plt.savefig(
        "paired_comparison_all_metrics.pdf",
        dpi=300,
        bbox_inches="tight",
        transparent=True,
    )
    print("✓ Saved paired_comparison_all_metrics.pdf")

    # Save data for reference
    rows = []
    for metric in metrics:
        if metric in paired_data:
            for model in paired_data[metric].keys():
                for sample_name, value in zip(
                    paired_data[metric][model]["sample_names"],
                    paired_data[metric][model]["values"],
                ):
                    rows.append(
                        {
                            "model": model,
                            "metric": metric,
                            "sample": sample_name,
                            "value": value,
                        }
                    )

    df = pd.DataFrame(rows)
    df.to_csv("paired_analysis_data.csv", index=False)
    print("✓ Saved paired_analysis_data.csv")

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE!")
    print("=" * 70)
    print("\nOutput files:")
    print("  - paired_comparison_all_metrics.pdf (main figure with metric subplots)")
    print("  - paired_analysis_data.csv (raw data)")

    plt.show()


if __name__ == "__main__":
    main()
