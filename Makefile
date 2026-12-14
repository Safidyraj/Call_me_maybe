PYTHON_VERSION = 3.13
export UV_CACHE_DIR ?= $(HOME)/goinfre/cache
export HF_HOME ?= $(HOME)/goinfre/cache
export UV_PROJECT_ENVIRONMENT ?= $(HOME)/goinfre/venvs/call-me-maybe

all: run

install:
	uv sync

run: install
	uv run python -m src

debug: install
	uv run python -m pdb -m src

clean:
	find . -type d \( -name "__pycache__" -o -name ".mypy_cache" \
		-o -name ".pytest_cache" \) -not -path "./.venv/*" \
		-exec rm -rf {} + 2>/dev/null; true

fclean: clean
	rm -rf .venv

re: fclean run

lint: install
	uv run flake8 src
	uv run mypy src --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs \
		--check-untyped-defs --no-namespace-packages

lint-strict: install
	uv run flake8 src
	uv run mypy src --strict --ignore-missing-imports \
		--no-namespace-packages

.PHONY: all install run debug clean fclean re lint lint-strict
