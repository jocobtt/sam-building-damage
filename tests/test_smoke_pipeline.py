"""End-to-end through the CLI on a local stack, proving the package, CLI, config and
steps wire together."""

from sam_plat.cli import main


def test_smoke_pipeline_via_cli(zenml_client, local_stack):
    main(["smoke", "--stack", local_stack, "--no-cache"])

    run = zenml_client.get_pipeline("smoke_pipeline").last_run
    assert run.status == "completed"
    report = run.steps["inspect_environment"].outputs["smoke_report"][0].load()
    assert report["hf_token_present"] == "True"
    assert report["array_shape"] == "(64, 64)"  # from configs/smoke.yaml
