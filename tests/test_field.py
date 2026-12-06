"""
Ingress Maxfield - test_field.py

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

Tests for maxfield.field and maxfield.fielder.
"""

import networkx as nx
import numpy as np
import pytest

from maxfield import field
from maxfield.field import Field, DeadendError, add_link, can_add_outbound
from maxfield.fielder import Fielder


def make_graph(num_portals, sbul=()):
    """
    Build an empty plan graph with num_portals nodes.
    """
    graph = nx.DiGraph()
    for i in range(num_portals):
        graph.add_node(i, sbul=i in sbul, keys=0)
    graph.link_order = []
    return graph


def test_add_link_basic_and_duplicates():
    graph = make_graph(2)
    add_link(graph, 0, 1)
    assert graph.has_edge(0, 1)
    assert graph.edges[0, 1]['order'] == 0
    assert graph.link_order == [(0, 1)]
    # Adding the same link, or its reverse, does nothing
    add_link(graph, 0, 1)
    add_link(graph, 1, 0)
    assert graph.number_of_edges() == 1


def test_outgoing_limit_and_sbul():
    graph = make_graph(50, sbul=(1,))
    for i in range(2, 2+field._OUTGOING_LIMIT):
        add_link(graph, 0, i)
    assert not can_add_outbound(graph, 0)
    # SBUL portal may go past the normal limit
    for i in range(2, 2+field._OUTGOING_LIMIT+1):
        add_link(graph, 1, i)
    assert graph.out_degree(1) == field._OUTGOING_LIMIT+1
    assert can_add_outbound(graph, 1)


def test_full_portal_reverses_link():
    graph = make_graph(12)
    for i in range(1, 1+field._OUTGOING_LIMIT):
        add_link(graph, 0, i)
    # Non-reversible link from a full portal fails
    with pytest.raises(DeadendError):
        add_link(graph, 0, 10, reversible=False)
    # Reversible link is thrown from the other end instead
    add_link(graph, 0, 11, reversible=True)
    assert graph.has_edge(11, 0)
    assert graph.link_order[-1] == (11, 0)


def test_full_portal_reverses_existing_reversible_link():
    graph = make_graph(12)
    add_link(graph, 0, 1, reversible=True)
    for i in range(2, 1+field._OUTGOING_LIMIT):
        add_link(graph, 0, i)
    add_link(graph, 0, 10)
    # The reversible 0->1 link was flipped to make room
    assert graph.has_edge(1, 0)
    assert not graph.has_edge(0, 1)
    assert graph.has_edge(0, 10)
    assert (1, 0) in graph.link_order


def test_get_contents():
    portals_gno = np.array([[0., 0.], [10., 0.], [0., 10.],
                            [2., 2.], [20., 20.], [-1., 1.]])
    fld = Field([0, 1, 2])
    fld.get_contents(portals_gno)
    assert fld.contents == [3]
    # Orientation of vertices does not matter
    fld = Field([0, 2, 1])
    fld.get_contents(portals_gno)
    assert fld.contents == [3]


def test_field_build_single_triangle(seeded):
    portals_gno = np.array([[0., 0.], [10., 0.], [0., 10.], [2., 2.]])
    graph = make_graph(4)
    graph.firstgen_fields = []
    fld = Field([0, 1, 2], exterior=True)
    fld.build_links(graph, portals_gno)
    fld.build_final_links(graph, portals_gno)
    # Triangle with one interior portal: 3 outer + 3 inner links
    assert graph.number_of_edges() == 6
    assert fld.splitter == 3
    # Every link has a unique build order
    orders = sorted(graph.edges[link]['order'] for link in graph.edges)
    assert orders == list(range(6))
    fld.assign_fields_to_links(graph)
    num_fields = sum(len(graph.edges[link]['fields'])
                     for link in graph.edges)
    # outer field + 3 sub-fields
    assert num_fields == 4


def test_fielder_triangulates(example_portals, seeded):
    from maxfield.plan import Plan
    plan = Plan(example_portals)
    fielder = Fielder(plan.graph, plan.portals_gno)
    assert fielder.make_fields(plan.perim_portals)
    num_portals = len(example_portals)
    num_perim = len(plan.perim_portals)
    # A maximal planar triangulation of N points with H on the hull
    # has 3N-3-H edges
    assert plan.graph.number_of_edges() == 3*num_portals-3-num_perim
    assert len(plan.graph.link_order) == plan.graph.number_of_edges()
