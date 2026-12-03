PY := .venv/bin/python

setup:
	python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt
	@[ -f .env ] || cp .env.example .env

data:
	bash scripts/fetch_data.sh data/loghub

demo:
	$(PY) -m incident_agent investigate --logs data/loghub/Zookeeper_2k.log \
	  --start "2015-07-29 19:00" --end "2015-07-29 19:30" \
	  --symptom "ZooKeeper clients disconnected; ensemble unstable."

eval:
	$(PY) -m incident_agent eval --cases eval/cases.json --parallel 2

stats:
	$(PY) -m incident_agent stats

test:
	$(PY) -m pytest -q

.PHONY: setup data demo eval stats test
