.PHONY: generate certify test

generate:
	uv run python -m c2c.cli generate

certify:
	uv run python -m c2c.cli certify

test:
	uv run pytest -v
