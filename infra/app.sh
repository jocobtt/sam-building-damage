#!/usr/bin/env bash
# Build the app image, push it to the cluster's registry, and deploy the app and its weekly monitor job
# (manifests in infra/app). Safe to re-run: an unchanged build keeps its tag, so nothing restarts.
#   infra/app.sh            deploy
#   infra/app.sh remove     take the app and job down; the volume (feedback, monitoring log, model cache) stays
#   APP_OVERLAY=app-async infra/app.sh   the app with analysis jobs: a queue, a gateway, and KEDA scaling the app (docs/jobs.md);
#                                        needs `make keda-up`. The app may sit at zero replicas, so it waits for the gateway instead.
# Needs `make up` and `make promote-models` first: the app loads its models from the cluster's registry.
source "$(dirname "$0")/lib.sh"

if [[ "${1:-}" == remove ]]; then
  require_tools kubectl
  "${K[@]}" -n "$APP_NAMESPACE" delete deploy/sam-app svc/sam-app cronjob/sam-monitor --ignore-not-found
  # The job pieces, if they were deployed (the scaler goes first, so it does not start the app again). Absent is fine.
  "${K[@]}" -n "$APP_NAMESPACE" delete scaledobject/sam-app --ignore-not-found 2>/dev/null || true
  "${K[@]}" -n "$APP_NAMESPACE" delete deploy/sam-gateway svc/sam-gateway deploy/sam-queue svc/sam-queue --ignore-not-found
  ok "removed. The volumes (sam-app-data, and sam-queue-data with any waiting jobs) are kept; delete namespace $APP_NAMESPACE to remove them too."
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
overlay="${APP_OVERLAY:-app}"
"${K[@]}" kustomize "$INFRA_DIR/$overlay" | sed "s#image: sam-app:dev#image: $image#" | "${K[@]}" apply -f - >/dev/null
ok "applied infra/$overlay to namespace $APP_NAMESPACE"

if [[ "$overlay" == app ]]; then
  say "Rollout (the first start downloads SAM and loads three models: minutes on CPU)"
  "${K[@]}" -n "$APP_NAMESPACE" rollout status deploy/sam-app --timeout=20m \
    || { "${K[@]}" -n "$APP_NAMESPACE" logs deploy/sam-app --tail=30 || true; die "the app did not become ready; see the log above"; }
  ok "sam-app ready"
else
  # KEDA decides how many app pods there are (none, outside working hours with no jobs waiting), so the app is not waited for.
  say "Rollout (queue and gateway; the app is started by KEDA)"
  for name in sam-queue sam-gateway; do
    "${K[@]}" -n "$APP_NAMESPACE" rollout status "deploy/$name" --timeout=5m \
      || { "${K[@]}" -n "$APP_NAMESPACE" logs "deploy/$name" --tail=30 || true; die "$name did not become ready; see the log above"; }
    ok "$name ready"
  done
fi

say "Verify"
# Rancher Desktop forwards the port a moment after the pod is ready, so give it a minute.
if [[ "$overlay" == app ]]; then
  check="http://localhost:$APP_PORT/api/info"
else
  check="http://localhost:$GATEWAY_PORT/readyz"
fi
for _ in $(seq 1 12); do
  curl -fsS -m 10 "$check" >/dev/null 2>&1 && break
  sleep 5
done
curl -fsS -m 10 "$check" >/dev/null || die "$check did not answer"
ok "$check"
printf '\nApp:       http://localhost:%s   (no login: keep it on this machine)\n' "$APP_PORT"
[[ "$overlay" == app ]] || printf 'Jobs:      http://localhost:%s/api/jobs   (docs/jobs.md; also no login)\n' "$GATEWAY_PORT"
printf 'Monitor:   kubectl -n %s create job --from=cronjob/sam-monitor now   (otherwise Mondays 06:00 UTC)\n' "$APP_NAMESPACE"
