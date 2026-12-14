# Shared helpers for infra/*.sh. Source it; don't run it.
set -euo pipefail

INFRA_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(dirname "$INFRA_DIR")"
# shellcheck source=platform.env
source "$INFRA_DIR/platform.env"

K=(kubectl --context "$KUBE_CONTEXT")
HOSTS=("$ZENML_HOST" "$S3_HOST" "$MLFLOW_HOST")

say()  { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
ok()   { printf '  \033[32mok\033[0m   %s\n' "$*"; }
warn() { printf '  \033[33mwarn\033[0m %s\n' "$*"; }
die()  { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }

require_tools() {
  local t
  for t in "$@"; do command -v "$t" >/dev/null || die "$t not found"; done
}

require_cluster() {
  docker info >/dev/null 2>&1 || die "docker daemon not reachable: start Rancher Desktop (engine: dockerd/moby)"
  "${K[@]}" get nodes >/dev/null 2>&1 || die "kube context '$KUBE_CONTEXT' not reachable: enable Kubernetes in Rancher Desktop"
}

# The ZenML server (helm chart) and client (uv.lock) must be the same version.
require_version_match() {
  local locked
  locked="$(awk '/^name = "zenml"$/ {getline; gsub(/version = |"/, ""); print; exit}' "$ROOT_DIR/uv.lock")"
  [[ "$locked" == "$ZENML_VERSION" ]] \
    || die "uv.lock has zenml $locked but platform.env has ZENML_VERSION=$ZENML_VERSION; align them"
}

hosts_missing() {
  local h
  for h in "${HOSTS[@]}"; do
    grep -Eq "^[[:space:]]*127\.0\.0\.1([[:space:]].*)?[[:space:]]$h([[:space:]]|$)" /etc/hosts || echo "$h"
  done
}

# coredns-custom is a single, shared k3s ConfigMap. Never overwrite or delete one we didn't create.
require_own_dns_config() {
  local owner
  if owner="$("${K[@]}" -n kube-system get configmap coredns-custom \
      -o jsonpath='{.metadata.labels.app\.kubernetes\.io/part-of}' 2>/dev/null)"; then
    [[ "$owner" == sam-plat ]] \
      || die "kube-system/coredns-custom already exists and isn't ours; merge infra/k8s/coredns-custom.yaml into it by hand"
  fi
}
