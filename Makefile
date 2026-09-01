install:
	uv sync

run:
	uv run python3

run-visual:
	uv run python3
debug:
	uv run python3 -m pdb

clean:
	find . -type d \( -name "__pycache__" -o -name ".mypy_cache" -o -name ".pytest_cache" \) -exec rm -rf {} + 2>/dev/null; true

lint:
	uv run flake8 . --exclude=.venv --ignore=D104
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 . --exclude=.venv --ignore=D104
	uv run mypy . --strict