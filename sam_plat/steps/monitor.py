"""Steps for the drift-monitoring pipeline: a reference profile, the live profile, and the comparison."""

from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Dict, List, Optional, Tuple

from zenml import log_metadata, step
from zenml.client import Client
from zenml.config import CachePolicy
from zenml.types import MarkdownString

from sam_plat import monitoring

# Editing any of these changes the reference, so it invalidates the cached one.
CODE = ["sam_plat.monitoring", "sam_plat.detection", "sam_plat.segment"]


# Never cached: what is in production can change without any input changing.
@step(enable_cache=False)
def production_detector(detector: str) -> Tuple[Annotated[str, "detector_label"], Annotated[float, "operating_threshold"]]:
    """The production detector's label ("name vN", as the app logs it) and the confidence the app reports at."""
    try:
        version = Client().get_model_version(detector, "production")
    except KeyError:
        raise ValueError(f"'{detector}' has no production version, so there is nothing to monitor.")
    threshold = version.run_metadata.get("confidence_threshold")
    return f"{detector} v{version.number}", float(threshold) if threshold else 0.5


# Keyed on the detector's label, so a new production version gets a new reference.
@step(cache_policy=CachePolicy(source_dependencies=CODE))
def profile_reference(
    detector: str,
    detector_label: str,
    threshold: float,
    dataset_name: Optional[str],
    split: str,
    image_column: str,
    n_images: int,
    seed: int,
    device: str,
) -> Annotated[List[Dict[str, Any]], "reference_rows"]:
    """The monitored numbers for a held-out sample, as measured by the production detector.

    A detector promoted to the cluster carries its reference with it (`reference_profile`, see
    infra/promote_models.py), because the cluster has no dataset. Otherwise it is measured here.
    """
    from sam_plat import detection, modeling

    version = Client().get_model_version(detector, "production")
    stored = version.get_artifact("reference_profile")
    if stored is not None:
        rows = stored.load()
        log_metadata(metadata={"reference_images": len(rows), "reference_source": "registry", "reference_detector": detector_label})
        return rows
    if not dataset_name:
        raise ValueError(f"'{detector}' has no stored reference profile and no dataset_name was given to measure one from")
    model = detection.load_detector(version.get_artifact("detector_weights").load()).to(modeling.pick_device(device))
    rows = monitoring.reference_rows(model, dataset_name, split, image_column, n_images, seed, threshold)
    log_metadata(metadata={"reference_images": len(rows), "reference_source": f"{dataset_name}:{split}", "reference_detector": detector_label})
    return rows


# Never cached: the log grows between runs.
@step(enable_cache=False)
def load_live_rows(monitor_dir: str, detector_label: str, window_days: Optional[int]) -> Annotated[List[Dict[str, Any]], "live_rows"]:
    """What people uploaded and what this detector version found in it, over the last `window_days` (all of it if None)."""
    since = datetime.now(timezone.utc) - timedelta(days=window_days) if window_days else None
    return monitoring.Log(monitor_dir).rows(source="upload", detector=detector_label, since=since)


@step(enable_cache=False)
def drift_report(
    reference_rows: List[Dict[str, Any]], live_rows: List[Dict[str, Any]], detector_label: str, min_live: int
) -> Tuple[Annotated[Dict[str, Any], "drift_report"], Annotated[MarkdownString, "drift_report_page"]]:
    report = monitoring.compare(reference_rows, live_rows, min_live=min_live)
    metadata: Dict[str, Any] = {
        "drift_status": report["status"], "n_live": report["n_live"], "n_reference": report["n_reference"], "detector": detector_label,
    }  # fmt: skip
    metadata.update({f"ks_{f['name']}": round(f["ks"], 4) for f in report["features"] if f["ks"] is not None})
    log_metadata(metadata=metadata)
    print(f"{detector_label}: {report['status']} ({report['n_live']} upload(s) against {report['n_reference']} reference image(s))")
    for note in report["notes"]:
        print(f"  - {note}")
    return report, MarkdownString(monitoring.report_markdown(report, detector_label))
