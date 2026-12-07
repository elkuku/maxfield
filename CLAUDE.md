# CLAUDE.md

This file guides Claude Code when working in this repository.

## What this is

Ingress Maxfield (v4.0): a Python 3 CLI that takes a list of Ingress portals and
produces a linking and fielding plan for one or more agents. It maximizes AP,
minimizes the keys needed per portal, and minimizes total build time. Results are
randomized: each run generates many candidate plans and keeps the best, so two runs
rarely give identical output.

This repo is a fork of `tvwenger/maxfield` (remote `upstream`). Keep fork-specific
changes small so upstream merges stay clean.

## Setup and running

Python 3.9 to 3.14 work (tested Dec 2026 with numpy 2.5, ortools 9.15, protobuf 6).
`gifsicle` must be installed on the system for GIF output.

```bash
uv venv -p 3.13 .venv && . .venv/bin/activate
uv pip install -e '.[test]'
```

`setup.py` no longer pins numpy, ortools or protobuf. Newer ortools (>9.5) used to
crash in the router (`OverflowError` in `RoutingIndexManager_IndexToNode`) because the
transit callback returned numpy floats; `router.py` now casts to `int`. Upstream still
pins `protobuf==3.19.4` and `ortools==9.5.2237` (upstream issue #43, PRs #41/#47); keep
this fork's unpinned requirements when merging upstream. `imageio>=2.28` is required
because `results.py` uses `imageio.v2` with GIF `duration` in milliseconds.

Quick smoke run (about 10 seconds, no plots):

```bash
python bin/maxfield-plan example/example_portals.txt -n 2 \
  --num_field_iterations 50 --max_route_runtime 10 -o /tmp/mfout --skip_plots -v
```

Docker (from upstream): `docker build -t maxfield .` then
`docker run --rm -v $(pwd):/app maxfield ./example/example_portals.txt --num_agents 3 -v`.

Tests: `pytest` (about 40 s) runs unit tests for each module plus end-to-end runs of
the pipeline and the CLI in `tests/`. The plotting/GIF test is skipped without
`gifsicle`. Plans are random, so tests seed `np.random` and check invariants (link
counts, outbound limits, dependency order, every link assigned once), not exact
output. There is no linter config or CI.

## Architecture

Entry point `bin/maxfield-plan` (argparse) calls `maxfield.maxfield.maxfield()`, which
runs the pipeline:

1. `maxfield.py` `read_portal_file()` parses the semicolon-delimited portal file:
   `name; intel URL (with pll=lat,lon); [keys in hand]; [SBUL]`.
2. `plan.py` `Plan.__init__` converts lat/lon, computes spherical distances
   (`geometry.py`), a gnomonic projection (for planar geometry) and a web-mercator
   projection (for maps), finds the convex hull (perimeter portals), and builds a
   `networkx.DiGraph` with one node per portal.
3. `Plan.optimize()` runs `Generator.generate()` `num_field_iterations` times,
   optionally in a `multiprocessing.Pool`, and keeps the best graph sorted by
   (max AP, min single-agent path length, min max-keys).
   - `generator.py` deep-copies the graph, builds fields with `Fielder`, then reorders
     links with `reorder.py`.
   - `fielder.py` / `field.py`: recursive triangulation. A `Field` splits into
     sub-fields and adds links via `add_link()`, respecting the 8 outbound link limit
     (40 with SBUL). `DeadendError` signals an invalid random attempt.
   - `reorder.py`: reorders links to cut walking distance while respecting link
     dependencies (a link must exist before the fields that need it).
   - `--walk_less` (`walk_less=True`, fork-only): the block re-ordering in
     `reorder_links_depends` normally stops after 100 moves (`_N_REORDER_ATTEMPTS`),
     which leaves plans of 50+ portals far from a short walk. With `walk_less` it runs
     until no move helps, and `flip_links_for_walking` reverses reversible links
     toward where the agent stands (more keys at some portals). About 2x slower per
     iteration; roughly 40 to 55% less single-agent walking at 60 to 90 portals.
4. `Plan.route_agents()` uses `router.py`, an OR-Tools vehicle routing model, to split
   the ordered links among agents and minimize total build time.
   Each origin group must start after every earlier group it depends on, not just the
   one right before it (fork fix, Dec 2026). Upstream only checked adjacent groups, so
   with several agents a link could run before a link it needs and close fields out of
   order.
5. `results.py` `Results` writes key prep, ownership prep, per-agent assignments
   (`.txt`, plus `.csv` with `--output_csv`), portal and link maps, step frames and a
   GIF (matplotlib, imageio, pygifsicle). Optional Google Maps static backgrounds use
   `--google_api_key` / `--google_api_secret`.

Graph attributes carry most of the state: nodes hold `sbul` and `keys`; the graph
object gets `ap`, `length`, `max_keys`, `num_links`, `num_fields` and similar fields
attached as Python attributes by the generator.

## Conventions

- Code style is the upstream author's: long docstrings with `Inputs:` / `Returns:`
  blocks, `#` spacer comment lines, `str.format` rather than f-strings. Follow it.
- Every source file has a GPLv3 header; keep it on new files.
- Avoid NumPy aliases removed in 1.24+ (`np.int`, `np.float`, ...); use builtins.
- Values passed to OR-Tools (callbacks, constraints) must be Python ints, not numpy types.
- `.idea/` is committed in this fork (PyCharm project files).
