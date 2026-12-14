"""Copy the production models the app serves from this Mac's ZenML registry into the cluster's.

    uv run python infra/promote_models.py export    # read them from the local registry (this is where the datasets are)
    uv run python infra/promote_models.py import    # write them to the cluster's registry, then reconnect to the local one
    uv run python infra/promote_models.py           # both (make promote-models)

Why it is two steps: a client talks to one registry at a time, and the weights, their run metadata
and the detector's monitoring reference all have to come from the local one before the cluster's can
take them. `export` stages them under .local/promote/.

Which models: the ones infra/app/app.yaml tells the app to serve (--detector, --decoder, --damage), so
the two can't disagree. Each arrives as a new version of the same name, marked production, with its
original run metadata plus `promoted_from` ("name vN"). A model already promoted from that same local
version is skipped, so running this again changes nothing.

The detector also carries a `reference_profile` (its monitoring reference, measured on the dataset in
configs/monitor.yaml), because the cluster has no dataset to measure one from.

This copies models, it doesn't judge them: whatever is production locally becomes production in the cluster.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "infra"))

from sam_plat.platform import get_platform  # noqa: E402

STAGING = ROOT / ".local" / "promote"
APP = ROOT / "infra" / "app" / "app.yaml"
ARTIFACT = {"detector": "detector_weights", "decoder": "decoder_weights", "damage": "classifier_weights"}


def served() -> List[Dict[str, str]]:
    """The registry names the deployed app loads, read from its manifest: [{role, name, artifact}]."""
    deployment = next(d for d in yaml.safe_load_all(APP.read_text()) if d and d["kind"] == "Deployment")
    args = dict(a.lstrip("-").split("=", 1) for a in deployment["spec"]["template"]["spec"]["containers"][0]["args"] if "=" in a)
    return [{"role": role, "name": args[role], "artifact": ARTIFACT[role]} for role in ARTIFACT if role in args]


def export() -> None:
    from zenml.client import Client

    from sam_plat import detection, modeling, monitoring

    client = Client()
    if not client.zen_store.is_local_store():
        raise SystemExit("ZenML is connected to a remote server. Run `uv run zenml logout` so the local registry can be read.")
    shutil.rmtree(STAGING, ignore_errors=True)
    for item in served():
        try:
            version = client.get_model_version(item["name"], "production")
        except KeyError:
            raise SystemExit(f"'{item['name']}' has no production version locally, so there is nothing to promote.")
        found = version.get_artifact(item["artifact"])
        if found is None:
            raise SystemExit(f"version {version.number} of '{item['name']}' has no '{item['artifact']}' artifact")
        folder = STAGING / item["name"]
        folder.mkdir(parents=True)
        weights = found.load()
        (folder / "weights.bin").write_bytes(weights)
        metadata = dict(version.run_metadata)
        (folder / "meta.json").write_text(json.dumps({**item, "number": version.number, "metadata": metadata}, default=str))
        print(f"  {item['name']} v{version.number}: {len(weights) / 2**20:.0f} MB")

        if item["role"] == "detector":
            config = yaml.safe_load((ROOT / "configs" / "monitor.yaml").read_text())["parameters"]
            threshold = float(metadata.get("confidence_threshold") or 0.5)
            model = detection.load_detector(weights).to(modeling.pick_device("auto"))
            rows = monitoring.reference_rows(
                model, config["dataset_name"], config.get("split", "validation"), config.get("image_column", "image"),
                config.get("n_reference", 150), config.get("seed", 0), threshold,
            )  # fmt: skip
            (folder / "reference.json").write_text(json.dumps(rows))
            print(f"    monitoring reference: {len(rows)} images")


def promoted(client: Any, name: str) -> Dict[str, Any]:
    try:
        return dict(client.get_model_version(name, "production").run_metadata)
    except KeyError:
        return {}


def s3_answers(url: str) -> None:
    """The weights are written straight to the cluster's S3, which refuses an anonymous request (403): that still means it is up."""
    import urllib.error
    import urllib.request

    try:
        urllib.request.urlopen(url, timeout=5)
    except urllib.error.HTTPError:
        return
    except OSError as error:
        raise SystemExit(f"{url} not reachable ({error}). Run `make up` and add the /etc/hosts line it prints.")


def import_() -> None:
    from zenml import Model, link_artifact_to_model, log_metadata, save_artifact
    from zenml.client import Client
    from zenml.config.global_config import GlobalConfiguration

    from register_stack import check_reachable, connect_cluster

    staged = sorted(STAGING.glob("*/meta.json"))
    if not staged:
        raise SystemExit("nothing staged: run `export` first")
    p = get_platform()
    check_reachable(f"{p.server_url}/health")
    s3_answers(p.s3_endpoint)
    connect_cluster(p.server_url)
    try:
        client = Client()
        client.activate_stack(p.stack_k8s)  # its S3 artifact store is where the weights go
        for path in staged:
            meta = json.loads(path.read_text())
            name, origin = meta["name"], f"{meta['name']} v{meta['number']}"
            if promoted(client, name).get("promoted_from") == origin:
                print(f"  {name}: {origin} is already there")
                continue
            try:
                client.get_model(name)
            except KeyError:
                client.create_model(name=name, description="Promoted from the local registry (infra/promote_models.py)")
            version = client.create_model_version(model_name_or_id=name)
            target = Model(name=name, version=version.number)
            link_artifact_to_model(save_artifact((path.parent / "weights.bin").read_bytes(), name=meta["artifact"]), target)
            if (path.parent / "reference.json").exists():
                link_artifact_to_model(save_artifact(json.loads((path.parent / "reference.json").read_text()), name="reference_profile"), target)
            log_metadata(metadata={**meta["metadata"], "promoted_from": origin}, model_name=name, model_version=version.number)
            client.update_model_version(model_name_or_id=name, version_name_or_id=version.number, stage="production", force=True)
            print(f"  {name}: {origin} -> cluster v{version.number} (production)")
    finally:
        GlobalConfiguration().set_default_store()  # back to the local registry, as before
        Client().activate_stack(p.stack_local)
        print("client reconnected to the local registry")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", nargs="?", choices=["export", "import"], help="default: both")
    args = parser.parse_args()
    if args.phase in (None, "export"):
        print("==> export from the local registry")
        export()
    if args.phase in (None, "import"):
        print("==> import into the cluster's registry")
        import_()


if __name__ == "__main__":
    main()
