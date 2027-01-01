# Entry points for the local SAM platform. Settings live in infra/platform.env.
.DEFAULT_GOAL := help
SHELL := /bin/bash
# Read values through bash so `${VAR:-default}` and env overrides behave as in infra/*.sh.
platform = $(shell bash -c 'source infra/platform.env; echo "$${$(1)}"')
KUBE_CONTEXT    := $(call platform,KUBE_CONTEXT)
INFRA_NAMESPACE := $(call platform,INFRA_NAMESPACE)
ZENML_NAMESPACE := $(call platform,ZENML_NAMESPACE)
STACK_LOCAL     := $(call platform,STACK_LOCAL)
STACK_K8S       := $(call platform,STACK_K8S)

.PHONY: help ui ui-dev ui-test sync up stack stack-k8s promote-models deploy-app undeploy-app dashboard dashboard-stop mlflow-ui smoke-local smoke-k8s train-local train-k8s train-detector-local train-damage-local app app-damage monitor retrain-check retrain-check-run feedback-report export-feedback export-feedback-damage retrain-detector-local retrain-damage-local test status purge load-test lifecycle-demo registry-list rollback encode-profile encode-savings obs-build obs-test obs-up obs-down obs-test-cluster gpu-image keda-up keda-down deploy-async

help: ## list targets
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9-]+:.*## / {printf "  \033[1m%-15s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

sync: ## install/refresh the Python env from uv.lock
	uv sync

up: ## create or converge the cluster services (registry, S3, MLflow, ZenML server, DNS)
	infra/up.sh

stack: sync ## set up the local stack (no cluster needed)
	uv run python infra/register_stack.py

stack-k8s: sync ## after `make up`: log in to the cluster's ZenML server and set up sam-k8s
	uv run python infra/register_stack.py --cluster

promote-models: sync ## copy the production models the app serves from the local registry into the cluster's (needs make stack-k8s)
	uv run python infra/promote_models.py

deploy-app: ## build the app image and run the app and its weekly drift job in the cluster, on http://localhost:8765 (needs promote-models)
	infra/app.sh

deploy-async: ## like deploy-app, plus analysis jobs: a queue, a gateway on localhost:$GATEWAY_PORT, and KEDA starting the app when a job arrives (needs keda-up)
	APP_OVERLAY=app-async infra/app.sh

undeploy-app: ## take the in-cluster app down; its feedback and monitoring volume is kept
	infra/app.sh remove

dashboard: ## start the local ZenML dashboard in the background
	OBJC_DISABLE_INITIALIZE_FORK_SAFETY=YES uv run zenml login --local

dashboard-stop: ## stop it
	uv run zenml logout --local

mlflow-ui: ## browse local training metrics (Ctrl-C to stop)
	uv run mlflow ui --backend-store-uri sqlite:///.local/mlflow.db --port 5050

smoke-local: ## run the smoke pipeline on the Mac (sam-local stack)
	uv run python run.py smoke --stack $(STACK_LOCAL) --no-cache

smoke-k8s: ## run the smoke pipeline in cluster pods (sam-k8s stack)
	uv run python run.py smoke --stack $(STACK_K8S) --no-cache

train-local: ## fine-tune on aerial buildings on the Mac (configs/train.yaml)
	uv run python run.py train --stack $(STACK_LOCAL)

train-k8s: ## the same pipeline in cluster pods (CPU)
	uv run python run.py train --stack $(STACK_K8S)

train-detector-local: ## train the building detector that supplies SAM's boxes, on the Mac (configs/detector.yaml)
	uv run python run.py detector --stack $(STACK_LOCAL)

train-damage-local: ## train the building damage classifier on xBD pairs (configs/damage-xbd-events.yaml; prepare the crops first, see docs/manual.md)
	uv run python run.py damage --stack $(STACK_LOCAL) --config configs/damage-xbd-events.yaml

DETECTOR ?= building-detector-whu
DETECTOR_XBD ?= building-detector-xbd-outlines
DECODER_XBD ?= sam-buildings-xbd
DAMAGE ?= building-damage-xbd-events
STRUCTURAL ?= building-damage-structural
DECODER  ?= sam-buildings-whu
PORT ?= 8000
UI_SOURCES := $(shell find frontend/src -type f 2>/dev/null) $(wildcard frontend/index.html frontend/package.json frontend/package-lock.json frontend/vite.config.ts frontend/tsconfig.json)

ui: sam_plat/static/index.html ## build the browser page (React, in frontend/; needs Node 20.19+ or 22.12+); only rebuilds when its sources changed

sam_plat/static/index.html: $(UI_SOURCES)
	cd frontend && { [ node_modules/.package-lock.json -nt package-lock.json ] || npm ci --ignore-scripts --no-audit --no-fund; } && npm run build

ui-dev: ## the page with hot reload on http://localhost:5173, talking to `make app` on port 8000
	cd frontend && { [ -d node_modules ] || npm ci --ignore-scripts --no-audit --no-fund; } && npm run dev

ui-test: ## the page's type check and tests (no server, no models)
	cd frontend && { [ node_modules/.package-lock.json -nt package-lock.json ] || npm ci --ignore-scripts --no-audit --no-fund; } && npm run typecheck && npm test

app: ui ## browser app on http://localhost:$(PORT) (8000) using the production detector and decoder of the active stack (DETECTOR=, DECODER=, PORT=)
	uv run python -m sam_plat.web --detector $(DETECTOR) --decoder $(DECODER) --port $(PORT)

app-damage: ui ## the app with the before/after damage mode, on the xBD models: finder, decoder, overall classifier and the roofs-and-walls one (DETECTOR_XBD=, DECODER_XBD=, DAMAGE=, STRUCTURAL=, PORT=)
	uv run python -m sam_plat.web --detector $(DETECTOR_XBD) --decoder $(DECODER_XBD) --damage $(DAMAGE) --structural $(STRUCTURAL) --port $(PORT)

monitor: ## is the app being used on images unlike the detector's data? reads .local/monitor, reports input and detection drift (configs/monitor.yaml)
	uv run python run.py monitor --stack $(STACK_LOCAL)

URL ?= http://127.0.0.1:$(PORT)
CONC ?= 1 2 4
N ?= 8
load-test: ## latency percentiles, throughput and queueing of a running app (URL=, CONC="1 2 4", N=8 requests per level)
	uv run python experiments/load_test.py --url $(URL) --concurrency $(CONC) --requests $(N)

encode-profile: ## where the encode time goes, and what fp16 or batching do to it and to the masks (needs the xBD pairs and the SAM weights)
	uv run python experiments/profile_encode.py

encode-savings: ## lazy window encoding and the fp16 encoder on real images with the registered models
	uv run python experiments/encode_savings.py

obs-build: ## regenerate the Grafana dashboard JSON and the PrometheusRule from their sources (infra/observability)
	uv run python infra/observability/build_dashboard.py
	uv run python infra/observability/operator/render_prometheusrule.py

PROMTOOL ?= promtool
obs-test: ## check the alert rules with promtool and run their unit tests (needs promtool; PROMTOOL=/path if it is not on PATH)
	@command -v $(PROMTOOL) >/dev/null || { echo "promtool not found: it ships in the Prometheus release tarball (https://prometheus.io/download/)"; exit 1; }
	$(PROMTOOL) check rules infra/observability/rules/sam.rules.yaml
	$(PROMTOOL) test rules infra/observability/tests/sam.rules.test.yaml

obs-up: ## Prometheus, Grafana and the app's rules, dashboard and PodMonitor on the local cluster (namespace monitoring; ~650 MB of images the first time)
	helm install kube-prometheus-stack oci://ghcr.io/prometheus-community/charts/kube-prometheus-stack --version 96.2.1 -n monitoring --create-namespace -f infra/observability/local/values.yaml --wait --timeout 12m
	kubectl apply -k infra/observability

obs-down: ## remove that monitoring stack again (the app and its volume are untouched)
	-kubectl delete -k infra/observability
	helm uninstall kube-prometheus-stack -n monitoring
	kubectl delete namespace monitoring

obs-test-cluster: ## the same promtool check and unit tests as obs-test, run in the cluster from Prometheus's own image (needs obs-up)
	kubectl -n monitoring create configmap sam-rules-under-test --from-file=rules.yaml=infra/observability/rules/sam.rules.yaml --from-file=test.yaml=infra/observability/tests/sam.rules.test.yaml --dry-run=client -o yaml | kubectl apply -f -
	-kubectl -n monitoring delete job sam-promtool --ignore-not-found
	kubectl apply -f infra/observability/local/promtool-job.yaml
	@for i in $$(seq 90); do s=$$(kubectl -n monitoring get job sam-promtool -o jsonpath='{.status.succeeded}{.status.failed}'); [ -n "$$s" ] && break; sleep 2; done; \
	kubectl -n monitoring logs job/sam-promtool -c check-rules; kubectl -n monitoring logs job/sam-promtool -c unit-tests; \
	[ "$$(kubectl -n monitoring get job sam-promtool -o jsonpath='{.status.succeeded}')" = 1 ] || { echo FAILED; exit 1; }

gpu-image: ## build the app image for a GPU node (CUDA torch, linux/amd64) as sam-app:cuda; see docs/gpu.md (several GB of wheels; slow under emulation on an Apple-silicon Mac)
	docker build --platform linux/amd64 -f infra/docker/Dockerfile.app --build-arg TORCH_BACKEND=$(or $(TORCH_BACKEND),cu132) --build-arg PYTHON_VERSION=$$(cut -d. -f1,2 .python-version) -t sam-app:cuda .

keda-up: ## install KEDA (scales the app on a schedule or a metric, including to zero) into the local cluster: ~190 MB of images; keep the version equal to infra/aws/variables.tf
	helm upgrade --install keda keda --repo https://kedacore.github.io/charts --version 2.21.1 -n keda --create-namespace --wait --timeout 5m

keda-down: ## remove KEDA from the local cluster (its ScaledObjects stop working; the app keeps whatever replica count it has)
	helm uninstall keda -n keda
	kubectl delete namespace keda --ignore-not-found

lifecycle-demo: sync ## train, gate, serve, observe, review, retrain, gate, restart, roll back: offline, synthetic data, about 10 s
	uv run python experiments/lifecycle_demo.py

registry-list: ## versions of a registry model with their stage and whether they passed their gate (MODEL=)
	@test -n "$(MODEL)" || { echo "MODEL=<registry name> is required"; exit 1; }
	uv run python -m sam_plat.registry list $(MODEL)

rollback: ## production back to the last version that passed its gate (MODEL=, TO=N for a specific one, DRY=1 to preview)
	@test -n "$(MODEL)" || { echo "MODEL=<registry name> is required"; exit 1; }
	uv run python -m sam_plat.registry rollback $(MODEL) $(if $(TO),--to $(TO)) $(if $(DRY),--dry-run)

retrain-check: ## is a retrain worth starting? reads the reviews, the gates and the last attempt; changes nothing
	uv run python experiments/retrain_check.py

retrain-check-run: ## the same, then run the retrains it recommends (production only changes if a gate passes); safe to put on a schedule
	uv run python experiments/retrain_check.py --run --stack $(STACK_LOCAL)

feedback-report: ## what the corrections made in the app say about the finder and the damage classifier (.local/feedback)
	uv run python experiments/feedback_report.py

export-feedback: ## write the reviewed images as a detector training set (.local/datasets/feedback)
	uv run python experiments/export_feedback.py

export-feedback-damage: ## write the reviewed comparisons as a damage training set (.local/datasets/feedback-damage)
	uv run python experiments/export_feedback.py --kind damage

retrain-detector-local: export-feedback ## retrain the WHU detector on its data plus the reviewed images; promoted only if it holds the test score and gains on the reviews
	uv run python run.py detector-feedback --stack $(STACK_LOCAL)

retrain-damage-local: export-feedback-damage ## retrain the xBD damage classifier on its data plus the reviewed comparisons; promoted only if it holds the test score and gains on the reviews
	uv run python run.py damage-feedback --stack $(STACK_LOCAL)

test: ## offline tests (no cluster needed)
	uv run pytest

status: ## the active ZenML stack, and cluster pods if it is up
	@uv run zenml stack describe 2>/dev/null | head -20 || true
	@kubectl --context $(KUBE_CONTEXT) get pods -n $(INFRA_NAMESPACE) --request-timeout=3s 2>/dev/null || echo "cluster: not running"
	@kubectl --context $(KUBE_CONTEXT) get pods -n $(ZENML_NAMESPACE) --request-timeout=3s 2>/dev/null || true
	@docker ps --filter name=sam-registry --format 'registry: {{.Status}}' 2>/dev/null || true

purge: ## delete the platform and all of its data (asks first)
	infra/down.sh
