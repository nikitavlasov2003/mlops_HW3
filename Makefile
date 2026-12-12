PYTHON ?= python
CONFIG ?= baseline
CONCURRENCY ?= 4
ARGS ?=

.PHONY: up health seed test eval load release-check down clean

up:
	$(PYTHON) tools/manage.py up

health:
	$(PYTHON) tools/manage.py health

seed:
	$(PYTHON) tools/manage.py seed

test:
	$(PYTHON) tools/manage.py test

eval:
	$(PYTHON) tools/manage.py eval --config $(CONFIG) $(ARGS)

load:
	$(PYTHON) tools/manage.py load --config $(CONFIG) --concurrency $(CONCURRENCY) $(ARGS)

release-check:
	$(PYTHON) tools/manage.py release-check $(ARGS)

down:
	$(PYTHON) tools/manage.py down

clean:
	$(PYTHON) tools/manage.py clean
