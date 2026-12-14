"""The monitor pipeline: a reference for the production detector, the app's log, and a report. It changes nothing."""

import pytest
import yaml
from zenml import Model, link_artifact_to_model, save_artifact

from sam_plat.cli import main
from sam_plat.monitoring import FEATURES, Log
from tests.test_detector import dataset_dir  # noqa: F401  (the fixture)

NAME = "test-monitor-detector"


def stats(**overrides):
    return {name: 0.5 for name in FEATURES} | overrides


@pytest.fixture(scope="module")
def trained(zenml_client, local_stack, tiny_detector, dataset_dir, tmp_path_factory):  # noqa: F811
    config = tmp_path_factory.mktemp("monitor-train") / "detector.yaml"
    config.write_text(yaml.safe_dump({
        "model": {"name": NAME},
        "parameters": {
            "dataset_name": dataset_dir, "model_name": tiny_detector, "class_id": 255, "val_split": "validation",
            "n_train": 4, "n_val": 2, "epochs": 1, "batch_size": 2, "eval_every": 1, "min_f1": 0.0, "device": "cpu",
        },
    }))  # fmt: skip
    main(["detector", "--stack", local_stack, "--config", str(config)])
    return zenml_client.get_model_version(NAME, "production")


def monitor_config(path, dataset_dir, logs, detector=NAME):  # noqa: F811
    parameters = {"detector": detector, "monitor_dir": str(logs), "min_live": 3, "window_days": 30, "device": "cpu"}
    if dataset_dir:  # n_reference asks for more images than the dataset has: all 8 are used
        parameters |= {"dataset_name": dataset_dir, "split": "train", "image_column": "image", "n_reference": 20}
    path.write_text(yaml.safe_dump({"parameters": parameters}))
    return path


def last_run(zenml_client):
    return zenml_client.get_pipeline("monitor_pipeline").last_run


def test_monitor_reports_nothing_to_judge_then_a_shift_and_reuses_the_reference(zenml_client, local_stack, trained, dataset_dir, tmp_path):  # noqa: F811
    logs = tmp_path / "logs"
    cfg = monitor_config(tmp_path / "monitor.yaml", dataset_dir, logs)
    argv = ["monitor", "--stack", local_stack, "--config", str(cfg)]
    label = f"{NAME} v{trained.number}"

    main(argv)  # no uploads yet
    run = last_run(zenml_client)
    assert run.status == "completed"
    report = run.steps["drift_report"].outputs["drift_report"][0].load()
    assert report["status"] == "insufficient" and report["n_live"] == 0 and report["n_reference"] == 8
    assert run.steps["drift_report"].run_metadata["drift_status"] == "insufficient"

    log = Log(logs)
    for _ in range(5):  # uploads this detector handled, unlike anything in the reference
        log.append("upload", label, 0.5, stats(brightness=0.01, density=5000.0, megapixels=40.0))
    log.append("upload", f"{NAME} v999", 0.5, stats(brightness=0.9))  # another version's: not this report's business
    log.append("sample", label, 0.5, stats(brightness=0.9))  # the app's built-in samples: not use

    main(argv)
    run = last_run(zenml_client)
    assert run.steps["production_detector"].status == "completed" and run.steps["profile_reference"].status == "cached"
    report = run.steps["drift_report"].outputs["drift_report"][0].load()
    assert report["n_live"] == 5 and report["status"] == "drift"
    by_name = {f["name"]: f for f in report["features"]}
    assert by_name["brightness"]["level"] == "drift" and by_name["megapixels"]["level"] == "drift"
    page = str(run.steps["drift_report"].outputs["drift_report_page"][0].load())
    assert "Status: drift" in page and label in page
    assert run.steps["drift_report"].run_metadata["drift_status"] == "drift"

    # monitoring only reports: the production version is the one it started with
    assert zenml_client.get_model_version(NAME, "production").number == trained.number


def test_a_reference_stored_with_the_detector_is_used_and_needs_no_dataset(zenml_client, local_stack, trained, tmp_path):
    """This is how a detector promoted to the cluster is monitored there: the cluster has no dataset."""
    zenml_client.activate_stack(local_stack)
    stored = [{"stats": stats(brightness=0.30 + 0.01 * k)} for k in range(7)]
    link_artifact_to_model(save_artifact(stored, name="reference_profile"), Model(name=NAME, version=trained.number))

    cfg = monitor_config(tmp_path / "monitor.yaml", None, tmp_path / "logs")  # no dataset_name at all
    main(["monitor", "--stack", local_stack, "--config", str(cfg)])
    run = last_run(zenml_client)
    assert run.status == "completed"
    assert run.steps["profile_reference"].run_metadata["reference_source"] == "registry"
    assert run.steps["drift_report"].outputs["drift_report"][0].load()["n_reference"] == 7


def test_a_detector_with_no_production_version_stops_with_a_clear_reason(zenml_client, local_stack, dataset_dir, tmp_path, caplog):  # noqa: F811
    cfg = monitor_config(tmp_path / "monitor.yaml", dataset_dir, tmp_path / "logs", detector="test-monitor-never-trained")
    with pytest.raises(Exception):
        main(["monitor", "--stack", local_stack, "--config", str(cfg)])
    assert "has no production version" in caplog.text
