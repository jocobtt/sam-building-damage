#!/usr/bin/env bash
# Delete the whole platform: helm release, namespaces (PVCs, secrets), DNS rules, registry.
# To just stop it and keep the data, quit Rancher Desktop; `make up` converges it again.
source "$(dirname "$0")/lib.sh"
require_tools kubectl helm docker
require_cluster
require_own_dns_config

say "Purge"
echo "Deletes the ZenML server DB, all artifacts, MLflow runs, generated credentials and images."
read -rp "Type 'purge' to continue: " answer
[[ "$answer" == purge ]] || die "aborted"
helm uninstall zenml --kube-context "$KUBE_CONTEXT" -n "$ZENML_NAMESPACE" --ignore-not-found --wait
"${K[@]}" delete -k "$INFRA_DIR/k8s" --ignore-not-found --wait
"${K[@]}" -n kube-system rollout restart deploy/coredns >/dev/null
docker rm -f sam-registry >/dev/null 2>&1 || true
ok "purged. The ZenML client still points at the old server: \`uv run zenml logout\`, or make up && make stack-k8s"
