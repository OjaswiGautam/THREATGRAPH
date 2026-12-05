.PHONY: test test-leakage import-lint lint format

test:
	cd backend && pytest

test-leakage:
	cd backend && pytest tests/leakage -v

import-lint:
	cd backend && lint-imports

lint:
	cd backend && ruff check src tests

format:
	cd backend && ruff format src tests
