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

Python 3.11 or older is required, because `setup.py` pins `numpy<1.24.0` (no wheels
for 3.12+). `gifsicle` must be installed on the system for GIF output.

```bash
uv venv -p 3.11 .venv && . .venv/bin/activate
uv pip install -e .
```

`setup.py` pins `ortools==9.5.2237` on purpose: newer releases crash in the router
(`OverflowError` in `RoutingIndexManager_IndexToNode`). Upstream still pins
`protobuf==3.19.4`, which conflicts with ortools (upstream issue #43, PRs #41/#47);
this fork uses `protobuf>=4.21.5,<5`. Keep these pins when merging upstream.

Quick smoke run (about 10 seconds, no plots):

```bash
python bin/maxfield-plan example/example_portals.txt -n 2 \
  --num_field_iterations 50 --max_route_runtime 10 -o /tmp/mfout --skip_plots -v
```

Docker (from upstream): `docker build -t maxfield .` then
`docker run --rm -v $(pwd):/app maxfield ./example/example_portals.txt --num_agents 3 -v`.

There is no test suite, linter config or CI. Verify changes with the smoke run above,
and compare against the committed outputs in `example/` when touching output code.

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
4. `Plan.route_agents()` uses `router.py`, an OR-Tools vehicle routing model, to split
   the ordered links among agents and minimize total build time.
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
- `.idea/` is committed in this fork (PyCharm project files).
