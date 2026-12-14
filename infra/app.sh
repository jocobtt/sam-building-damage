#!/usr/bin/env bash
# Build the app image, push it to the cluster's registry, and deploy the app and its weekly monitor job
# (manifests in infra/app). Safe to re-run: an unchanged build keeps its tag, so nothing restarts.
#   infra/app.sh            deploy
#   infra/app.sh remove     take the app and job down; the volume (feedback, monitoring log, model cache) stays
# Needs `make up` and `make promote-models` first: the app loads its models from the cluster's registry.
source "$(dirname "$0")/lib.sh"

if [[ "${1:-}" == remove ]]; then
  require_tools kubectl
  "${K[@]}" -n "$APP_NAMESPACE" delete deploy/sam-app svc/sam-app cronjob/sam-monitor --ignore-not-found
  ok "removed. The volume sam-app-data is kept; delete namespace $APP_NAMESPACE to remove it too."
  exit 0
fi

say "Preflight"
require_tools kubectl docker shasum
require_cluster
docker inspect sam-registry >/dev/null 2>&1 || die "registry container sam-registry not found: run make up"
ok "context $KUBE_CONTEXT, registry localhost:$REGISTRY_PORT"

say "Image"
cd "$ROOT_DIR"
# Named by what goes into it, so the same inputs are the same tag and a rebuild of nothing is a no-op.
tag="$(find pyproject.toml uv.lock run.py sam_plat configs infra/platform.env -type f ! -name '*.pyc' -print0 | sort -z | xargs -0 shasum | shasum | cut -c1-12)"
image="localhost:$REGISTRY_PORT/sam-app:$tag"
docker build -q -f "$INFRA_DIR/docker/Dockerfile.app" --build-arg "PYTHON_VERSION=$(cut -d. -f1,2 .python-version)" -t "$image" . >/dev/null
docker push -q "$image" >/dev/null
ok "$image"

say "Deploy"
"${K[@]}" kustomize "$INFRA_DIR/app" | sed "s#image: sam-app:dev#image: $image#" | "${K[@]}" apply -f - >/dev/null
ok "applied infra/app to namespace $APP_NAMESPACE"

say "Rollout (the first start downloads SAM and loads three models: minutes on CPU)"
"${K[@]}" -n "$APP_NAMESPACE" rollout status deploy/sam-app --timeout=20m \
  || { "${K[@]}" -n "$APP_NAMESPACE" logs deploy/sam-app --tail=30 || true; die "the app did not become ready; see the log above"; }
ok "sam-app ready"

say "Verify"
# Rancher Desktop forwards the port a moment after the pod is ready, so give it a minute.
for _ in $(seq 1 12); do
  curl -fsS -m 10 "http://localhost:$APP_PORT/api/info" >/dev/null 2>&1 && break
  sleep 5
done
curl -fsS -m 10 "http://localhost:$APP_PORT/api/info" >/dev/null || die "http://localhost:$APP_PORT did not answer"
ok "http://localhost:$APP_PORT"
printf '\nApp:       http://localhost:%s   (no login: keep it on this machine)\n' "$APP_PORT"
printf 'Monitor:   kubectl -n %s create job --from=cronjob/sam-monitor now   (otherwise Mondays 06:00 UTC)\n' "$APP_NAMESPACE"
