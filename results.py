#!/usr/bin/env python3
"""Create CSV exports and labelled comparison grids for ALDP and Mueller–Brown runs."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
import yaml


ALDP_ROOT = Path("outputs/aldp")
MUELLER_BROWN_ROOT = Path("outputs/mueller_brown")
COMPARISON_FILE = Path("comparison.json")
ALDP_CSV_FILE = Path("results.csv")
MUELLER_BROWN_CSV_FILE = Path("mueller_brown_results.csv")
PADDING = 12
LABEL_WIDTH = 220
HEADER_HEIGHT = 58
METRIC_HEIGHT = 30
TITLE_HEIGHT = 24
ALDP_SUMMARY_METRICS = [
    "eval/aldp_langevin_js_divergence",
    "eval/aldp_langevin_rms_fe_sq_error",
    "eval/aldp_iid_js_divergence",
]


def loss_options(config: dict[str, Any]) -> dict[str, Any]:
    schedule = config.get("training_schedule", {})
    loss = schedule.get("loss", {})
    if not loss:
        losses = schedule.get("losses", [])
        loss = losses[0].get("loss", {}) if losses else {}
    return loss


def value_for_csv(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


def loss_settings(config: dict[str, Any]) -> tuple[str, str, str]:
    loss = loss_options(config)
    return (
        str(loss.get("loss_type", "")),
        str(loss.get("tsm_type", "")),
        str(loss.get("sg_type", "")),
    )


def computed_mode_sigma(run_dir: Path) -> str | None:
    """Return the normalized mode variance used at runtime, when it was logged."""
    mode_pattern = re.compile(r"normalized sigma_mode_sq=([^;\s]+)")
    log_paths = [run_dir / "train.log"]
    for log_path in log_paths:
        if log_path.is_file():
            match = mode_pattern.search(log_path.read_text(errors="replace"))
            if match:
                return match.group(1)

    # Some older runs wrote to the repository-level train.log.  Match the
    # mode computation immediately after this run's date/time directory.
    try:
        run_started = datetime.strptime(
            f"{run_dir.parent.name} {run_dir.name}", "%Y-%m-%d %H-%M-%S"
        )
    except ValueError:
        return None
    timestamp_pattern = re.compile(
        r"\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),\d+\].*?"
        r"normalized sigma_mode_sq=([^;\s]+)"
    )
    repository_log = Path("train.log")
    if repository_log.is_file():
        for match in timestamp_pattern.finditer(repository_log.read_text(errors="replace")):
            logged_at = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
            if run_started <= logged_at <= run_started + timedelta(minutes=15):
                return match.group(2)
    return None


def plot_label(run_dir: Path, config: dict[str, Any], run: str) -> str:
    loss = loss_options(config)
    configured_loss_type = str(loss.get("loss_type", ""))
    alpha = float(loss.get("alpha", 0.0) or 0.0)
    beta = float(loss.get("beta", 0.0) or 0.0)
    loss_type = "fp" if configured_loss_type == "dsm" and (alpha > 0 or beta > 0) else configured_loss_type
    evaluation = config.get("evaluation", {})
    lines = [
        run,
        f"loss_type={loss_type}",
        f"coarse_graining_level={config.get('dataset', {}).get('coarse_graining_level', '')}",
        f"num_langevin_samples={evaluation.get('num_langevin_samples', '')}",
        f"parallel_trajectories={evaluation.get('num_parallel_langevin_samples', '')}",
    ]

    if configured_loss_type == "tsm":
        lines.extend(
            f"{key}={loss.get(key, '')}"
            for key in ("tsm_type", "tsm_lambda", "tsm_sigma_max")
        )
        matching_type = str(loss.get("tsm_type", ""))
    elif configured_loss_type == "sc":
        lines.extend(
            f"{key}={loss.get(key, '')}"
            for key in ("sg_type", "sg_lambda", "sg_sigma_max", "t_0_lambda")
        )
        matching_type = str(loss.get("sg_type", ""))
    else:
        matching_type = ""

    if "force_sigma_max" in loss:
        lines.append(f"force_sigma_max={loss.get('force_sigma_max', '')}")

    if matching_type == "mode_mixture":
        lines.append(
            "mode_var_computation="
            f"{config.get('dataset', {}).get('mode_var_computation', 'data_hessian')}"
        )
        if sigma_mode_sq := computed_mode_sigma(run_dir):
            lines.append(f"computed sigma_mode_sq={sigma_mode_sq}")
    return "\n".join(lines)


def run_details(root: Path, folder: str) -> tuple[Path, dict[str, str], dict[str, Any]]:
    run_dir = root / folder.strip()
    config_path = run_dir / ".hydra" / "config.yaml"
    if config_path.is_file():
        with config_path.open() as file:
            config = yaml.safe_load(file) or {}
    else:
        config = {}
    loss_type, tsm_type, sg_type = loss_settings(config)
    evaluation = config.get("evaluation", {})
    missing_value = "?" if not config else ""
    details = {
        "folder": run_dir.name,
        "run": str(run_dir.relative_to(root)),
        "coarse graining level": str(config.get("dataset", {}).get("coarse_graining_level", missing_value)),
        "loss type": loss_type or missing_value,
        "tsm type": tsm_type or missing_value,
        "sg type": sg_type or missing_value,
        "num langevin samples": str(evaluation.get("num_langevin_samples", missing_value)),
        "parallel trajectories": str(evaluation.get("num_parallel_langevin_samples", missing_value)),
        "_plot_label": plot_label(run_dir, config, str(run_dir.relative_to(root))),
    }
    metric_path = next(
        (run_dir / "out" / name for name in ("metric.json", "metrics.json")
         if (run_dir / "out" / name).is_file()),
        None,
    )
    metrics: dict[str, Any] = {}
    if metric_path:
        with metric_path.open() as file:
            metrics = json.load(file)
    return run_dir, details, metrics


def load_image(path: Path, metric: str) -> Image.Image:
    if path.is_file():
        with Image.open(path) as image:
            return image.convert("RGB")
    image = Image.new("RGB", (640, 480), "white")
    draw = ImageDraw.Draw(image)
    draw.text((PADDING, PADDING), f"Missing:\n{metric}", fill="black", font=ImageFont.load_default())
    return image


def free_energy_title(metric: str) -> str | None:
    """Return a human-readable title for a free-energy plot row, or None if not one."""
    if "free_energy" not in metric:
        return None
    angle = "phi" if "_phi_" in metric else "psi" if "_psi_" in metric else ""
    mode = "Langevin" if "_langevin_" in metric else "IID" if "_iid_" in metric else ""
    label = f"{angle} Free Energy".strip() if angle else "Free Energy"
    return " ".join(part for part in (mode, label) if part)


def draw_text_centered(draw: ImageDraw.ImageDraw, box: tuple[int, int, int, int], text: str, font: ImageFont.ImageFont) -> None:
    left, top, right, bottom = box
    text_box = draw.multiline_textbbox((0, 0), text, font=font, align="center")
    width, height = text_box[2] - text_box[0], text_box[3] - text_box[1]
    draw.multiline_text(
        (left + (right - left - width) // 2, top + (bottom - top - height) // 2),
        text,
        fill="black",
        font=font,
        align="center",
    )


def write_csv(
    csv_file: Path,
    details: list[dict[str, str]],
    metrics: list[dict[str, Any]],
) -> None:
    metric_columns = sorted({key for run_metrics in metrics for key in run_metrics})
    headers = [
        "folder",
        "run",
        "coarse graining level",
        "loss type",
        "tsm type",
        "sg type",
        "num langevin samples",
        "parallel trajectories",
        *metric_columns,
    ]
    with csv_file.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=headers)
        writer.writeheader()
        for run_details, run_metrics in zip(details, metrics):
            row = run_details | {key: value_for_csv(run_metrics.get(key, "")) for key in metric_columns}
            writer.writerow({header: row.get(header, "") for header in headers})


def write_comparison_image(
    image_file: Path,
    run_dirs: list[Path],
    details: list[dict[str, str]],
    metrics: list[dict[str, Any]],
    image_metrics: list[str],
    extra_columns: dict[str, str],
    summary_metrics: list[str] | None = None,
) -> None:
    image_names = [metric if metric.endswith(".png") else f"{metric}.png" for metric in image_metrics]
    extra_images = [(title, load_image(Path(path), title)) for title, path in extra_columns.items()]
    run_images = [[load_image(run_dir / "out" / image_name, image_name) for run_dir in run_dirs] for image_name in image_names]
    images = [[image for _, image in extra_images] + row for row in run_images]
    cell_width = max(image.width for row in images for image in row)
    cell_height = max(image.height for row in images for image in row)
    column_count = len(extra_images) + len(run_dirs)
    header_height = max(
        HEADER_HEIGHT,
        max(
            ImageDraw.Draw(Image.new("RGB", (1, 1))).multiline_textbbox(
                (0, 0), detail["_plot_label"], font=ImageFont.load_default(), align="center"
            )[3]
            for detail in details
        ) + 2 * PADDING,
    )
    width = LABEL_WIDTH + column_count * (cell_width + PADDING) + PADDING
    metric_block_height = METRIC_HEIGHT * len(summary_metrics) if summary_metrics else 0
    row_titles = [free_energy_title(metric) for metric in image_metrics]
    row_height = cell_height + TITLE_HEIGHT
    height = header_height + len(image_names) * (row_height + PADDING) + metric_block_height + PADDING
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    for column, (title, _) in enumerate(extra_images):
        left = LABEL_WIDTH + PADDING + column * (cell_width + PADDING)
        draw_text_centered(draw, (left, 0, left + cell_width, HEADER_HEIGHT), title, font)

    for run_column, detail in enumerate(details, start=len(extra_images)):
        left = LABEL_WIDTH + PADDING + run_column * (cell_width + PADDING)
        draw_text_centered(draw, (left, 0, left + cell_width, header_height), detail["_plot_label"], font)

    for row, (metric, image_row) in enumerate(zip(image_metrics, images)):
        top = header_height + row * (row_height + PADDING)
        draw_text_centered(draw, (0, top, LABEL_WIDTH, top + row_height), metric, font)
        row_title = row_titles[row]
        image_top = top + TITLE_HEIGHT
        for column, image in enumerate(image_row):
            left = LABEL_WIDTH + PADDING + column * (cell_width + PADDING)
            if row_title:
                draw_text_centered(draw, (left, top, left + cell_width, image_top), row_title, font)
            canvas.paste(image, (left + (cell_width - image.width) // 2, image_top + (cell_height - image.height) // 2))

    if summary_metrics:
        for row, summary_metric in enumerate(summary_metrics):
            top = header_height + len(image_names) * (row_height + PADDING) + row * METRIC_HEIGHT
            metric_label = summary_metric.removeprefix("eval/")
            draw_text_centered(draw, (0, top, LABEL_WIDTH, top + METRIC_HEIGHT), metric_label, font)
            for run_column, run_metrics in enumerate(metrics, start=len(extra_images)):
                left = LABEL_WIDTH + PADDING + run_column * (cell_width + PADDING)
                value = value_for_csv(run_metrics.get(summary_metric, ""))
                draw_text_centered(draw, (left, top, left + cell_width, top + METRIC_HEIGHT), value, font)

    canvas.save(image_file)


def main() -> None:
    with COMPARISON_FILE.open() as file:
        comparison = json.load(file)
    csv_run_data = [
        run_details(ALDP_ROOT, str(run_dir.relative_to(ALDP_ROOT)))
        for run_dir in sorted(ALDP_ROOT.glob("*/*"))
        if run_dir.is_dir() and (run_dir / "out").is_dir() and any((run_dir / "out").iterdir())
    ]
    if csv_run_data:
        _, csv_details, csv_metrics = map(list, zip(*csv_run_data))
        write_csv(ALDP_CSV_FILE, csv_details, csv_metrics)
    else:
        print("Skipping ALDP CSV: no runs with output found.")
    mueller_brown_csv_run_data = [
        run_details(MUELLER_BROWN_ROOT, str(run_dir.relative_to(MUELLER_BROWN_ROOT)))
        for run_dir in sorted(MUELLER_BROWN_ROOT.glob("*/*"))
        if run_dir.is_dir() and (run_dir / "out").is_dir() and any((run_dir / "out").iterdir())
    ]
    if mueller_brown_csv_run_data:
        _, mueller_brown_csv_details, mueller_brown_csv_metrics = map(
            list, zip(*mueller_brown_csv_run_data)
        )
        write_csv(
            MUELLER_BROWN_CSV_FILE,
            mueller_brown_csv_details,
            mueller_brown_csv_metrics,
        )
    else:
        print("Skipping Mueller-Brown CSV: no completed runs found.")

    for _, image_comparison in sorted(comparison.items(), key=lambda item: int(item[0])):
        name = str(image_comparison["name"])
        display = str(image_comparison["display"])
        root = Path("outputs") / name
        image_file = Path(f"comparison_{display}.png")
        folders = image_comparison.get("folders", [])
        image_metrics = image_comparison.get("metrics", [])
        extra_columns = image_comparison.get("extra_col", {})
        summary_metrics = ALDP_SUMMARY_METRICS if name == "aldp" else None
        if folders and image_metrics:
            image_run_data = [run_details(root, folder) for folder in folders]
            image_run_dirs, image_details, image_run_metrics = map(list, zip(*image_run_data))
            write_comparison_image(
                image_file,
                image_run_dirs,
                image_details,
                image_run_metrics,
                image_metrics,
                extra_columns,
                summary_metrics,
            )


if __name__ == "__main__":
    main()
