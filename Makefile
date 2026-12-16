.PHONY: install run debug clean lint lint-strict archive

install:
	uv sync

run:
	uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	find src -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .mypy_cache

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

# Package explicit source paths, never the environment or a local corpus.
archive:
	@mkdir -p dist
	@set -eu; tmp=$$(mktemp dist/.archive.XXXXXX); \
	trap 'rm -f "$$tmp"' EXIT; \
	zip -q -X - README.md Makefile pyproject.toml uv.lock \
	    .python-version .flake8 .gitignore src/*.py > "$$tmp"; \
	mv "$$tmp" dist/spanscout.zip
	@echo "Wrote dist/spanscout.zip"
