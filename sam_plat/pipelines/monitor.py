"""Is the app being used on images unlike the ones the detector was built on?

    production_detector -> profile_reference (held-out split, cached per detector version)
    load_live_rows (the app's log of uploads) -> drift_report

Writes a report page and the numbers to the run; it never retrains or promotes anything. See
sam_plat/monitoring.py for what a shift does and doesn't mean, and the README, "Monitoring".
"""

from typing import Optional

from zenml import pipeline

from sam_plat.steps.monitor import drift_report, load_live_rows, production_detector, profile_reference


@pipeline
def monitor_pipeline(
    detector: str,
    dataset_name: Optional[str] = None,
    split: str = "validation",
    image_column: str = "image",
    monitor_dir: str = ".local/monitor",
    n_reference: int = 150,
    min_live: int = 30,
    window_days: Optional[int] = 30,
    seed: int = 0,
    device: str = "auto",
) -> None:
    label, threshold = production_detector(detector=detector)
    reference = profile_reference(
        detector=detector, detector_label=label, threshold=threshold, dataset_name=dataset_name, split=split,
        image_column=image_column, n_images=n_reference, seed=seed, device=device,
    )  # fmt: skip
    live = load_live_rows(monitor_dir=monitor_dir, detector_label=label, window_days=window_days)
    drift_report(reference_rows=reference, live_rows=live, detector_label=label, min_live=min_live)
