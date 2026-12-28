CXX ?= c++
CXXFLAGS ?= -std=c++20 -O3 -Wall -Wextra -Wpedantic
CPPFLAGS ?= -Iinclude
SOURCES := src/data.cpp src/ml.cpp src/neural.cpp src/snapshot.cpp src/real_data.cpp src/optimization.cpp src/engine.cpp
HEADERS := $(wildcard include/apexgrid/*.hpp)
.PHONY: all test demo verify clean real stress serve
all: build/apexgrid
build:
	mkdir -p build
build/apexgrid: src/main.cpp $(SOURCES) $(HEADERS) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/main.cpp $(SOURCES) -o $@
build/test_core: tests/test_core.cpp $(SOURCES) $(HEADERS) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) tests/test_core.cpp $(SOURCES) -o $@
test: all build/test_core
	./build/test_core
	python3 -m unittest discover -s tests -p 'test_*.py' -v
	node tests/test_dashboard.js
demo: all
	./build/apexgrid train --seed 42 --buildings 12 --days 365 --output artifacts/report.json --model-output artifacts/model_snapshot.apx
	python3 tools/build_demo.py
verify: test demo
	python3 tools/validate_report.py artifacts/report.json
	node --check web/app.js
real: all
	python3 tools/download_uci.py
	./build/apexgrid benchmark-real --input local-data/Steel_industry_data.csv --output artifacts/real_benchmark.json
	python3 tools/build_demo.py
stress: all
	python3 tools/stress.py
	python3 tools/build_demo.py
serve: all
	python3 -m apexgrid
clean:
	rm -rf build
