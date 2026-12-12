.PHONY: init up health seed test demo down clean
init:
	python3 tools/init_env.py
up: init
	docker compose up -d --build
health:
	curl --fail --silent --show-error --retry 8 --retry-all-errors http://localhost:8010/health
	@echo
	@docker compose exec -T app python -m app.health
seed: init
	docker compose run --rm migrate python -m tools.bootstrap seed
test:
	python3 tools/validate_data.py
	docker compose exec -T -e RECOVER_REQUESTS=0 app python -m pytest -q
	docker compose exec -T domain python -m pytest -q tests/domain_api.py
demo:
	docker compose exec -T app python -m app.cli --url http://localhost:8000 'Можно загрузить файл 800 МиБ на Team?'
down:
	docker compose down
clean:
	docker compose down --volumes

.PHONY: seed-api demo-api
seed-api:
	docker compose exec -T app python -m tools.index_semantic
demo-api:
	docker compose exec -T app sh -c 'NIMBUS_TOKEN="$$NIMBUS_TOKEN_ALICE" exec python -m app.cli --url http://localhost:8000 --api "Можно загрузить файл 800 МиБ на Team?"'

.PHONY: eval-retrieval-dev
eval-retrieval-dev:
	@docker compose exec -T app python -m evaluation.retrieval_dev

.PHONY: eval-retrieval-access eval-retrieval-access-offline seed-restricted-api
eval-retrieval-access:
	@docker compose exec -T app python -m evaluation.retrieval_access
eval-retrieval-access-offline:
	@docker compose exec -T app python -m evaluation.retrieval_access --offline
seed-restricted-api:
	docker compose exec -T app python -m tools.index_semantic --include-restricted

CONFIG ?= baseline
CONCURRENCY ?= 4
.PHONY: load
load:
	@docker compose exec -T app python -m evaluation.load_agent --config "$(CONFIG)" --concurrency "$(CONCURRENCY)"

.PHONY: smoke-tools
smoke-tools:
	@docker compose exec -T app python -m evaluation.smoke_tools

.PHONY: eval-rewrite-dev
eval-rewrite-dev:
	@docker compose exec -T app python -m evaluation.rewrite_dev

.PHONY: eval-rewrite-answers
eval-rewrite-answers:
	@docker compose exec -T app python -m evaluation.rewrite_answers

.PHONY: test-eval-isolation
test-eval-isolation:
	docker compose run --rm migrate python -m evaluation.isolation

.PHONY: eval-full-scenario eval-full-scenario-offline
eval-full-scenario:
	@docker compose run --rm -T evaluate python -m evaluation.full_scenario
eval-full-scenario-offline:
	@docker compose run --rm -T evaluate python -m evaluation.full_scenario --offline --repeats 1

.PHONY: eval-domain-scenarios
eval-domain-scenarios:
	@docker compose run --rm -T evaluate python -m evaluation.domain_scenarios

.PHONY: eval-memory-scenario
eval-memory-scenario:
	@docker compose run --rm -T evaluate python -m evaluation.memory_scenario

EVAL_BUDGET_USD ?= 0.40
EVAL_SHARD ?= 1/1
.PHONY: eval eval-offline
eval:
	@docker compose run --rm -T evaluate python -m evaluation.suite --config "$(CONFIG)" --budget-usd "$(EVAL_BUDGET_USD)" --shard "$(EVAL_SHARD)"
eval-offline:
	@docker compose run --rm -T evaluate python -m evaluation.suite --offline --config both --repeats 1
