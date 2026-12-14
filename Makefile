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

.PHONY: help sync up stack stack-k8s promote-models deploy-app undeploy-app dashboard dashboard-stop mlflow-ui smoke-local smoke-k8s train-local train-k8s train-detector-local train-damage-local app app-damage monitor retrain-check retrain-check-run feedback-report export-feedback export-feedback-damage retrain-detector-local retrain-damage-local test status purge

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

train-damage-local: ## train the building damage classifier on xBD pairs (configs/damage-xbd-context-e4.yaml; see docs/manual.md)
	uv run python run.py damage --stack $(STACK_LOCAL) --config configs/damage-xbd-context-e4.yaml

DETECTOR ?= building-detector-whu
DETECTOR_XBD ?= building-detector-xbd-more
DECODER_XBD ?= sam-buildings-xbd
DAMAGE ?= building-damage-xbd-context-e4
STRUCTURAL ?= building-damage-structural
DECODER  ?= sam-buildings-whu
PORT ?= 8000
app: ## browser app on http://localhost:$(PORT) (8000) using the production detector and decoder of the active stack (DETECTOR=, DECODER=, PORT=)
	uv run python -m sam_plat.web --detector $(DETECTOR) --decoder $(DECODER) --port $(PORT)

app-damage: ## the app with the before/after damage mode, on the xBD models: finder, decoder, overall classifier and the roofs-and-walls one (DETECTOR_XBD=, DECODER_XBD=, DAMAGE=, STRUCTURAL=, PORT=)
	uv run python -m sam_plat.web --detector $(DETECTOR_XBD) --decoder $(DECODER_XBD) --damage $(DAMAGE) --structural $(STRUCTURAL) --port $(PORT)

monitor: ## is the app being used on images unlike the detector's data? reads .local/monitor, reports input and detection drift (configs/monitor.yaml)
	uv run python run.py monitor --stack $(STACK_LOCAL)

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
