SHELL := /bin/bash

# Borrowed from https://stackoverflow.com/questions/18136918/how-to-get-current-relative-directory-of-your-makefile
curr_dir := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))

# Borrowed from https://stackoverflow.com/questions/2214575/passing-arguments-to-make-run
rest_args := $(wordlist 2, $(words $(MAKECMDGOALS)), $(MAKECMDGOALS))
$(eval $(rest_args):;@:)

targets := $(shell ls $(curr_dir)/hack | grep '\.sh$$' | sed 's/\.sh//g')
$(targets):
	@$(curr_dir)/hack/$@.sh $(rest_args)

help:
	#
	# Usage:
	#
	#   * [dev] `make lint`, check formatting, clippy, metallib freshness, and specs.
	#           - `make lint dirty`, verify whether the working tree is clean.
	#           - `make lint commits <baseline>`, verify commit messages and DCO.
	#           - `make lint specs`, verify KEP structure and links in `specs/`.
	#
	#   * [dev] `make test`, run workspace tests.
	#           - `make test cpu`, run device-free workspace tests.
	#           - `make test convert`, run converter unit tests.
	#           - `make test harness`, run benchmark harness unit tests.
	#           - `make test report`, run external evaluation reporting toolkit unit tests.
	#
	#   * [dev] `make build`, build the release binary.
	#           - `make build metallib`, rebuild the Metal kernel libraries.
	#
	#   * [dev] `make bench`, run cross-engine performance benchmarks (`tools/bench`).
	#
	#   * [dev] `make verify`, run shipped Metal kernel verification (`tools/verify`).
	#           - `make verify list`, list available kernel verification suites.
	#           - `make verify negative-control`, verify perturbation rejection on GPU.
	#
	#   * [dev] `make package`, build the standalone tarball, sha256, and @gpustack/genie npm package.
	#           - `make package install`, also install @gpustack/genie locally via npm.
	#
	#   * [ci]  `make ci`, run lint, test, and build.
	#
	@echo

.DEFAULT_GOAL := build
.PHONY: $(targets) $(rest_args) help
