#!/usr/bin/env bash
# Bring up (or converge) the local platform on Rancher Desktop. Safe to re-run.
#   1. preflight          tools, cluster, version pins
#   2. registry           docker container on localhost:$REGISTRY_PORT
#   3. credentials        generated once, stored only in cluster secrets
#   4. manifests          kubectl apply -k infra/k8s (SeaweedFS, MLflow, namespaces, DNS)
#   5. ZenML server       helm
#   6. verify             end-to-end from a pod and from the Mac
source "$(dirname "$0")/lib.sh"

say "Preflight"
require_tools kubectl helm docker openssl curl
require_cluster
require_version_match
ok "context $KUBE_CONTEXT, zenml $ZENML_VERSION"
if [[ "$("${K[@]}" get nodes -o jsonpath='{.items[0].status.nodeInfo.architecture}')" == arm64 ]]; then
  warn "arm64 node: the ZenML server image is amd64-only, so it runs under emulation."
  warn "That works on the default qemu VM (verified). VZ + Rosetta (Preferences > Virtual Machine >"
  warn "Emulation) is faster, but switching converts the whole VM disk and needs that much free space."
fi

say "Registry"
if ! docker inspect sam-registry >/dev/null 2>&1; then
  docker run -d --restart=always -p "$REGISTRY_PORT:5000" --name sam-registry "$REGISTRY_IMAGE" >/dev/null
elif [[ "$(docker inspect -f '{{.Config.Image}}' sam-registry)" != "$REGISTRY_IMAGE" ]]; then
  warn "sam-registry runs $(docker inspect -f '{{.Config.Image}}' sam-registry), expected $REGISTRY_IMAGE (purge to recreate)"
fi
docker start sam-registry >/dev/null
ok "localhost:$REGISTRY_PORT"

say "Credentials"
"${K[@]}" apply -f "$INFRA_DIR/k8s/namespaces.yaml" >/dev/null
if ! "${K[@]}" -n "$INFRA_NAMESPACE" get secret s3-creds >/dev/null 2>&1; then
  ak="$(openssl rand -hex 10)"; sk="$(openssl rand -hex 20)"
  "${K[@]}" -n "$INFRA_NAMESPACE" create secret generic s3-creds \
    --from-literal=access_key="$ak" --from-literal=secret_key="$sk" \
    --from-literal=s3.json="{\"identities\":[{\"name\":\"zenml\",\"credentials\":[{\"accessKey\":\"$ak\",\"secretKey\":\"$sk\"}],\"actions\":[\"Admin\",\"Read\",\"Write\",\"List\",\"Tagging\"]}]}" >/dev/null
  ok "generated $INFRA_NAMESPACE/s3-creds"
else
  ok "$INFRA_NAMESPACE/s3-creds exists"
fi
if ! "${K[@]}" -n "$ZENML_NAMESPACE" get secret zenml-bootstrap >/dev/null 2>&1; then
  "${K[@]}" -n "$ZENML_NAMESPACE" create secret generic zenml-bootstrap \
    --from-literal=encryption_key="$(openssl rand -hex 32)" >/dev/null
  ok "generated $ZENML_NAMESPACE/zenml-bootstrap"
else
  ok "$ZENML_NAMESPACE/zenml-bootstrap exists"
fi

say "Manifests (kubectl apply -k infra/k8s)"
require_own_dns_config
applied="$("${K[@]}" apply -k "$INFRA_DIR/k8s")"
echo "$applied" | sed 's/^/  /'
if grep -Eq 'configmap/coredns-custom (created|configured)' <<<"$applied"; then
  "${K[@]}" -n kube-system rollout restart deploy/coredns >/dev/null
  "${K[@]}" -n kube-system rollout status deploy/coredns --timeout=2m >/dev/null
  ok "CoreDNS reloaded"
fi

say "ZenML server $ZENML_VERSION (helm)"
# amd64-only image: pre-pull so kubelet (same docker daemon) finds it locally.
docker pull -q --platform linux/amd64 "zenmldocker/zenml-server:$ZENML_VERSION" >/dev/null
helm upgrade --install zenml oci://public.ecr.aws/zenml/zenml --version "$ZENML_VERSION" \
  --kube-context "$KUBE_CONTEXT" -n "$ZENML_NAMESPACE" \
  -f "$INFRA_DIR/helm/zenml-values.yaml" \
  --set server.serverURL="http://$ZENML_HOST:$ZENML_PORT" \
  --set server.service.port="$ZENML_PORT" \
  --set server.secretsStore.sql.encryptionKey="$("${K[@]}" -n "$ZENML_NAMESPACE" get secret zenml-bootstrap -o jsonpath='{.data.encryption_key}' | base64 -d)" \
  --wait --timeout 10m >/dev/null
ok "release zenml deployed"

say "Rollouts"
for d in seaweedfs mlflow; do
  "${K[@]}" -n "$INFRA_NAMESPACE" rollout status "deploy/$d" --timeout=5m >/dev/null && ok "$d"
done

say "Verify from inside the cluster (DNS + HTTP, same URLs as the Mac)"
"${K[@]}" -n "$RUNS_NAMESPACE" run "verify-$RANDOM" --rm -i --restart=Never --quiet \
  --image=curlimages/curl:8.17.0 --command -- sh -c "
    set -e
    curl -sf -o /dev/null http://$ZENML_HOST:$ZENML_PORT/health && echo '  ok   zenml'
    curl -sf -o /dev/null http://$MLFLOW_HOST:$MLFLOW_PORT/health && echo '  ok   mlflow'
    curl -s  -o /dev/null http://$S3_HOST:$S3_PORT/ && echo '  ok   s3'
  " || die "in-cluster check failed; see infra/k8s/coredns-custom.yaml"

say "Verify from the Mac"
missing="$(hosts_missing)"
if [[ -n "$missing" ]]; then
  warn "add the platform hostnames to /etc/hosts (one-time):"
  echo "    echo '127.0.0.1 $(echo $missing)' | sudo tee -a /etc/hosts"
else
  curl -sf -o /dev/null "http://$ZENML_HOST:$ZENML_PORT/health" && ok zenml || warn "zenml not reachable from the Mac"
  curl -sf -o /dev/null "http://$MLFLOW_HOST:$MLFLOW_PORT/health" && ok mlflow || warn "mlflow not reachable from the Mac"
  curl -s  -o /dev/null "http://$S3_HOST:$S3_PORT/" && ok s3 || warn "s3 not reachable from the Mac"
fi

say "Done"
cat <<MSG
  ZenML  http://$ZENML_HOST:$ZENML_PORT
  MLflow http://$MLFLOW_HOST:$MLFLOW_PORT
  S3     http://$S3_HOST:$S3_PORT
Next: make stack-k8s
MSG
