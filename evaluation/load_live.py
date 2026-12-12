"""Run the HTTP load mix against an isolated database with a shared API cost cap."""

import argparse
import json
import os
import socket
from contextlib import contextmanager
from threading import Thread
from time import monotonic, sleep
from unittest.mock import patch

import uvicorn

from app import main
from app.provider import ModelAPI
from evaluation.cost_guard import BudgetedAPI, CostGuard
from evaluation.domain_scenarios import domain_server
from evaluation.full_scenario import install_index
from evaluation.isolation import isolated_database
from evaluation.load_agent import run_load


@contextmanager
def load_server(dbname, domain_url, config, providers):
    env = {
        "PGDATABASE": dbname, "PGUSER": "nimbus_app", "PGPASSWORD": os.environ["APP_PASSWORD"],
        "DOMAIN_URL": domain_url, "AGENT_CONFIG": config, "RECOVER_REQUESTS": "0",
    }
    with patch.dict(os.environ, env), patch.object(ModelAPI, "from_env", providers.get):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            url = f"http://127.0.0.1:{listener.getsockname()[1]}"
            server = uvicorn.Server(uvicorn.Config(main.api, log_level="warning"))
            worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
            worker.start()
            try:
                deadline = monotonic() + 8
                while not server.started and worker.is_alive() and monotonic() < deadline:
                    sleep(0.05)
                if not server.started:
                    raise RuntimeError("The isolated load server did not start")
                yield url
            finally:
                server.should_exit = True
                worker.join(timeout=90)
                if worker.is_alive():
                    raise RuntimeError("The isolated load server did not stop")


def main_cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, choices=("baseline", "candidate"))
    parser.add_argument("--budget-usd", type=float, required=True)
    args = parser.parse_args()
    if not 0 < args.budget_usd < 1:
        parser.error("Specify a positive limit below $1")
    guard = CostGuard(args.budget_usd)
    providers = {}
    for kind in ("CHAT", "EMBED"):
        provider = ModelAPI.from_env(kind)
        if not provider:
            parser.error(f"Missing configuration for {kind}")
        providers[kind] = BudgetedAPI(provider, guard)

    with isolated_database() as dbname, domain_server(dbname) as domain_url:
        install_index(dbname, providers["EMBED"].index_id, offline=False, public_only=False)
        with load_server(dbname, domain_url, args.config, providers) as url:
            for concurrency in (1, 4, 8):
                result = run_load(url, args.config, concurrency)
                print(json.dumps({**result, "running_cost_reservation_usd": guard.reserved_usd,
                                  "budget_exhausted": guard.stopped}, ensure_ascii=False), flush=True)
                if guard.stopped:
                    break


if __name__ == "__main__":
    main_cli()
