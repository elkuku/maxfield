"""
Ingress Maxfield - test_router.py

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

Tests for maxfield.router.
"""

import numpy as np
import pytest

from maxfield import router
from maxfield.router import Router


class FakeManager:
    """
    Stand-in for ortools RoutingIndexManager where index == node.
    """
    def IndexToNode(self, index):
        return index


def test_time_callback_returns_int():
    # ortools >= 9.6 rejects non-integer callback results, so the
    # callback must return Python ints even for float distances.
    dists = np.array([[0., 0., 0.], [0., 0., 10.5], [0., 7.2, 0.]])
    evaluator = router.time_callback(dists, [2, 1])
    manager = FakeManager()
    value = evaluator(manager, 1, 2)
    assert type(value) is int
    # 2 links at node 1, plus walking 10.5 m
    assert value == 2*router._LINKTIME + 10
    assert evaluator(manager, 0, 1) == 0
    assert evaluator(manager, 2, 1) == router._LINKTIME + 7


def check_assignments(assignments, graph, num_agents):
    """
    Common invariants of agent link assignments.
    """
    links = sorted((a['location'], a['link']) for a in assignments)
    assert links == sorted(graph.edges)
    assert {a['agent'] for a in assignments} <= set(range(num_agents))
    arrivals = [a['arrive'] for a in assignments]
    assert arrivals == sorted(arrivals)
    for agent in range(num_agents):
        mine = [a for a in assignments if a['agent'] == agent]
        for prev, nxt in zip(mine, mine[1:]):
            # an agent does one thing at a time
            assert nxt['arrive'] >= prev['depart']
        for a in mine:
            assert a['depart'] == a['arrive'] + router._LINKTIME


def test_route_single_agent(optimized_plan):
    graph = optimized_plan.graph
    rtr = Router(graph, optimized_plan.portals_dists, num_agents=1)
    assignments = rtr.route_agents()
    check_assignments(assignments, graph, 1)
    # With one agent the build order is unchanged
    ordered = [(a['location'], a['link']) for a in assignments]
    assert ordered == rtr.ordered_links


@pytest.mark.parametrize('num_agents', [2, 3])
def test_route_multiple_agents(optimized_plan, num_agents):
    graph = optimized_plan.graph
    rtr = Router(graph, optimized_plan.portals_dists,
                 num_agents=num_agents, max_route_solutions=50,
                 max_route_runtime=5)
    assignments = rtr.route_agents()
    check_assignments(assignments, graph, num_agents)
    for a in assignments:
        assert isinstance(a['arrive'], (int, np.integer))


def test_plan_route_agents_updates_order(optimized_plan):
    optimized_plan.route_agents(max_route_solutions=50,
                                max_route_runtime=5)
    assignments = optimized_plan.assignments
    graph = optimized_plan.graph
    for i, a in enumerate(assignments):
        assert graph.edges[a['location'], a['link']]['order'] == i


def random_portals(num, seed):
    """
    num random portals in an area of about 1.3 x 1.3 km.
    """
    rng = np.random.default_rng(seed)
    return [{'name': 'Portal {0}'.format(i),
             'lat': 47.6 + rng.random()*0.012,
             'lon': -122.33 + rng.random()*0.018,
             'keys': 0, 'sbul': False} for i in range(num)]


@pytest.mark.parametrize('seed', [1, 2])
def test_route_multiple_agents_respects_all_dependencies(seed):
    # Each link must be started only after every link it depends on
    # (and every link from a portal it depends on) is done, even if
    # that link belongs to an earlier, non-adjacent group of links.
    # These seeds broke that before the router checked all earlier
    # groups, not just the one right before.
    from maxfield.plan import Plan
    np.random.seed(seed)
    plan = Plan(random_portals(20, seed), num_agents=3)
    plan.optimize(num_field_iterations=10)
    graph = plan.graph
    depends = {link: list(graph.edges[link]['depends'])
               for link in graph.edges}
    rtr = Router(graph, plan.portals_dists, num_agents=3,
                 max_route_solutions=100, max_route_runtime=10)
    assignments = rtr.route_agents()
    check_assignments(assignments, graph, 3)
    done = {(a['location'], a['link']): a['depart'] for a in assignments}
    for a in assignments:
        for dep in depends[(a['location'], a['link'])]:
            if isinstance(dep, tuple):
                assert done[dep] <= a['arrive']
            else:
                for link in graph.out_edges(dep):
                    assert done[link] <= a['arrive']
