"""
Ingress Maxfield - test_walk_less.py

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

Tests for the walk_less option: link flipping and unlimited link
re-ordering.
"""

import os
import subprocess
import sys

import networkx as nx
import numpy as np

from maxfield import field
from maxfield.plan import Plan
from maxfield.generator import Generator
from maxfield.reorder import flip_links_for_walking, get_path_length
from test_plan import check_graph

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def line_graph(links, sbul=False):
    """
    A graph of portals on a line, 100 m apart, with the given links
    built in the given order. Each link is (origin, destination,
    reversible).
    """
    num = 1 + max(max(link[0], link[1]) for link in links)
    pos = np.arange(num)*100
    dists = np.abs(pos[:, None] - pos[None, :])
    graph = nx.DiGraph()
    for i in range(num):
        graph.add_node(i, sbul=sbul, keys=0)
    for order, (orig, dest, reversible) in enumerate(links):
        graph.add_edge(orig, dest, order=order, reversible=reversible,
                       fields=[], depends=[])
    return graph, dists


def test_flip_reverses_link_towards_agent():
    # Agent throws from 0, walks to 3 for one link to 0, and back to 0
    graph, dists = line_graph([(0, 1, False), (3, 0, True),
                               (0, 2, False)])
    before = get_path_length(graph, dists)
    assert flip_links_for_walking(graph, dists)
    assert graph.has_edge(0, 3) and not graph.has_edge(3, 0)
    # Link keeps its place in the order and its properties
    assert graph.edges[0, 3]['order'] == 1
    assert graph.edges[0, 3]['reversible']
    assert get_path_length(graph, dists) < before
    # Nothing left to improve
    assert not flip_links_for_walking(graph, dists)


def test_flip_keeps_non_reversible_links():
    graph, dists = line_graph([(0, 1, False), (3, 0, False),
                               (0, 2, False)])
    assert not flip_links_for_walking(graph, dists)
    assert graph.has_edge(3, 0)


def test_flip_respects_outgoing_limit():
    # Portal 0 already has the maximum number of outgoing links
    limit = field._OUTGOING_LIMIT
    links = [(0, i, False) for i in range(1, limit)]
    links += [(limit+1, 0, True), (0, limit, False)]
    graph, dists = line_graph(links)
    assert graph.out_degree(0) == limit
    assert not flip_links_for_walking(graph, dists)
    assert graph.has_edge(limit+1, 0)
    # With SBUL the higher limit applies
    graph, dists = line_graph(links, sbul=True)
    assert flip_links_for_walking(graph, dists)
    assert graph.has_edge(0, limit+1)


def random_portals(num, seed):
    """
    num random portals in an area of about 1 x 1 km.
    """
    rng = np.random.default_rng(seed)
    return [{'name': 'Portal {0}'.format(i),
             'lat': 47.6 + rng.random()*0.009,
             'lon': -122.33 + rng.random()*0.013,
             'keys': 0, 'sbul': False} for i in range(num)]


def segments_cross(p1, p2, p3, p4):
    """
    True if the segments p1-p2 and p3-p4 cross (or touch away from
    their end points).
    """
    def orient(a, b, c):
        return np.sign((b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]))
    d1, d2 = orient(p3, p4, p1), orient(p3, p4, p2)
    d3, d4 = orient(p1, p2, p3), orient(p1, p2, p4)
    return d1*d2 <= 0 and d3*d4 <= 0


def check_no_crossings(graph, portals_gno):
    """
    No two links that do not share a portal cross each other. Links
    are straight lines in the gnomonic projection.
    """
    links = list(graph.edges)
    for i, link1 in enumerate(links):
        for link2 in links[i+1:]:
            if set(link1) & set(link2):
                continue
            assert not segments_cross(
                portals_gno[link1[0]], portals_gno[link1[1]],
                portals_gno[link2[0]], portals_gno[link2[1]]), \
                '{0} crosses {1}'.format(link1, link2)


def test_walk_less_plans_are_valid_and_never_longer():
    portals = random_portals(30, 1)
    plan = Plan(portals)
    default_lengths = []
    walk_less_lengths = []
    for seed in range(4):
        # Same seed, same fields: only the link order and direction
        # differ between the two modes
        np.random.seed(seed)
        default = Generator(plan).generate(seed)
        np.random.seed(seed)
        walk_less = Generator(plan, walk_less=True).generate(seed)
        assert walk_less.ap == default.ap > 0
        check_graph(walk_less, portals)
        check_no_crossings(walk_less, plan.portals_gno)
        assert walk_less.length == get_path_length(walk_less,
                                                   plan.portals_dists)
        assert walk_less.length <= default.length
        default_lengths.append(default.length)
        walk_less_lengths.append(walk_less.length)
    assert sum(walk_less_lengths) < sum(default_lengths)


def test_optimize_walk_less(example_portals, seeded):
    plan = Plan(example_portals)
    plan.optimize(num_field_iterations=4, num_cpus=2, walk_less=True)
    check_graph(plan.graph, example_portals)


def test_command_line_walk_less(example_file, tmp_path):
    cmd = [sys.executable, os.path.join(REPO_DIR, 'bin', 'maxfield-plan'),
           example_file, '-n', '2', '--num_field_iterations', '5',
           '--max_route_runtime', '5', '-o', str(tmp_path),
           '--skip_plots', '--walk_less']
    env = dict(os.environ)
    env['PYTHONPATH'] = REPO_DIR + os.pathsep + env.get('PYTHONPATH', '')
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                          timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert 'walk distance' in proc.stdout
    assert (tmp_path / 'agent_assignments.txt').exists()
