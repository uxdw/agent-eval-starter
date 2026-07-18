.PHONY: install run eval trace test fmt demo

install:
	python -m pip install -e ".[dev]"

# Run the example agent on a question and print its trace + answer.
# Usage: make run Q="Who created Python?"
run:
	agent-eval run -q "$(Q)"

# Run the full eval suite -> scorecard.json/.md. Exits non-zero on regression.
eval:
	agent-eval eval

# Roll the last run's OpenTelemetry spans into a cost/latency/token scorecard.
trace:
	agent-eval trace

test:
	pytest -q

# The 60-second money demo: green scorecard, then a seeded regression turns it red.
demo:
	@echo "== baseline ==" && agent-eval eval || true
	@echo "\n== with grounding disabled (regression) ==" && AES_DISABLE_FETCH=1 agent-eval eval || true
