#!/usr/bin/env bash
# Run on a disposable Docker host with ports 3000, 9090 and 9108 available.
set -euo pipefail
cd "$(dirname "$0")/.."
export GRAFANA_ADMIN_PASSWORD="$(python -c 'import secrets; print(secrets.token_hex(24))')"

stack() {
    docker compose -p "robodatakit-check-$$" -f monitoring/compose.yaml "$@"
}

promtool() {
    stack run --rm --no-deps --entrypoint /bin/promtool prometheus "$@"
}

stack config --quiet
trap 'stack down --volumes' EXIT
promtool check config /etc/prometheus/prometheus.yml
promtool test rules /etc/prometheus/rules.test.yml
stack up -d

python - <<'PY'
from base64 import b64encode
import json
import os
from pathlib import Path
import time
from urllib.parse import urlencode
from urllib.request import build_opener, ProxyHandler, Request

from robodatakit.feedback_metrics import Metrics

metrics = Metrics(["shoulder"])
metrics.activate("test")
metrics.drift({"shoulder": 0.12}, 0.25)
metrics.prediction(0.01)
server, thread = metrics.start(host="0.0.0.0")
auth = b64encode(("admin:" + os.environ["GRAFANA_ADMIN_PASSWORD"]).encode()).decode()
opener = build_opener(ProxyHandler({}))


def grafana(path):
    request = Request("http://127.0.0.1:3000/api/" + path, headers={"Authorization": "Basic " + auth})
    with opener.open(request, timeout=5) as response:
        return json.load(response)


def query(expr):
    path = "datasources/proxy/uid/robodatakit-prometheus/api/v1/query?"
    return grafana(path + urlencode({"query": expr}))["data"]["result"]


try:
    deadline = time.monotonic() + 90
    while True:
        try:
            dashboard = grafana("dashboards/uid/robodatakit-live")["dashboard"]
            result = query('robodatakit_drift_psi{job="robodatakit",channel="shoulder"}')
            if result and float(result[0]["value"][1]) == 0.12:
                break
        except OSError:
            if time.monotonic() >= deadline:
                raise
        if time.monotonic() >= deadline:
            raise RuntimeError("Grafana could not retrieve the synthetic measurement")
        time.sleep(2)
    expected = json.loads(Path("monitoring/dashboard.json").read_text())
    assert len(dashboard["panels"]) == len(expected["panels"])
    for panel in expected["panels"]:
        for target in panel["targets"]:
            query(target["expr"])
    print("Verified the live scrape, provisioned dashboard and every panel query.")
finally:
    server.shutdown()
    server.server_close()
    thread.join()
PY
