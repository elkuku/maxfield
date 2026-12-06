"""
Ingress Maxfield - test_plan.py

GNU Public License
http://www.gnu.org/licenses/

Maxfield is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

Maxfield is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with Maxfield.  If not, see <http://www.gnu.org/licenses/>.

Tests for maxfield.plan, maxfield.generator and maxfield.reorder.
"""

import numpy as np
import pytest

from maxfield import field
from maxfield.plan import Plan
from maxfield.generator import Generator
from maxfield.reorder import get_path_length


def test_plan_init(example_portals):
    plan = Plan(example_portals, num_agents=3)
    num = len(example_portals)
    assert plan.portals_dists.shape == (num, num)
    assert np.issubdtype(plan.portals_dists.dtype, np.integer)
    assert plan.portals_gno.shape == (num, 2)
    assert plan.portals_mer.shape == (num, 2)
    assert 3 <= len(plan.perim_portals) <= num
    assert plan.graph.number_of_nodes() == num
    assert plan.graph.number_of_edges() == 0


def check_graph(graph, portals):
    """
    Common invariants of a completed field plan.
    """
    num_portals = len(portals)
    # Unique, contiguous build order
    orders = sorted(graph.edges[link]['order'] for link in graph.edges)
    assert orders == list(range(graph.number_of_edges()))
    # Outgoing link limits respected
    for node in graph.nodes:
        limit = (field._OUTGOING_LIMIT_SBUL if graph.nodes[node]['sbul']
                 else field._OUTGOING_LIMIT)
        assert graph.out_degree(node) <= limit
    # Link dependencies are built before the link that needs them.
    # A dependency is either a link or a portal whose outgoing links
    # must all come first.
    for link in graph.edges:
        order = graph.edges[link]['order']
        for dep in graph.edges[link]['depends']:
            if isinstance(dep, tuple):
                assert graph.edges[dep]['order'] < order
            else:
                for out in graph.out_edges(dep):
                    assert graph.edges[out]['order'] < order
    # Stats saved by the generator
    assert graph.num_links == graph.number_of_edges()
    assert graph.num_fields == sum(len(graph.edges[link]['fields'])
                                   for link in graph.edges)
    assert graph.ap == graph.ap_portals + graph.ap_links + graph.ap_fields
    assert graph.ap_portals == 1750*num_portals
    destinations = [link[1] for link in graph.edges]
    assert graph.max_keys == max(destinations.count(i)-p['keys']
                                 for i, p in enumerate(portals))


def test_generator_produces_valid_plan(example_portals, seeded):
    plan = Plan(example_portals)
    graph = Generator(plan).generate(0)
    assert graph.ap > 0
    check_graph(graph, example_portals)
    assert graph.length == get_path_length(graph, plan.portals_dists)
    # Generator works on a copy
    assert plan.graph.number_of_edges() == 0


def test_optimize_keeps_best(optimized_plan, example_portals):
    check_graph(optimized_plan.graph, example_portals)
    num = len(example_portals)
    num_perim = len(optimized_plan.perim_portals)
    assert optimized_plan.graph.num_links == 3*num-3-num_perim


def test_keys_in_hand_reduce_max_keys(example_portals, seeded):
    for portal in example_portals:
        portal['keys'] = 100
    plan = Plan(example_portals)
    plan.optimize(num_field_iterations=2)
    assert plan.graph.max_keys <= 0


def test_optimize_multiprocessing(example_portals, seeded):
    plan = Plan(example_portals)
    plan.optimize(num_field_iterations=4, num_cpus=2)
    check_graph(plan.graph, example_portals)
