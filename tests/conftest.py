"""
Ingress Maxfield - conftest.py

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

Shared pytest fixtures.
"""

import os
import numpy as np
import pytest

from maxfield.maxfield import read_portal_file
from maxfield.plan import Plan

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXAMPLE_PORTALS = os.path.join(REPO_DIR, 'example', 'example_portals.txt')


@pytest.fixture
def example_file():
    """
    Path to the example portal list shipped with the repository.
    """
    return EXAMPLE_PORTALS


@pytest.fixture
def example_portals():
    """
    The parsed example portal list.
    """
    return read_portal_file(EXAMPLE_PORTALS)


@pytest.fixture
def seeded():
    """
    Seed the global NumPy RNG so the random field generation is
    reproducible within a test.
    """
    np.random.seed(12345)


@pytest.fixture
def optimized_plan(example_portals, seeded):
    """
    A Plan for the example portals with fields generated and links
    ordered, but not yet routed.
    """
    plan = Plan(example_portals, num_agents=2)
    plan.optimize(num_field_iterations=10)
    return plan


def write_portal_file(tmp_path, lines):
    """
    Write a portal file to tmp_path and return its path.

    Inputs:
      tmp_path :: pathlib.Path
        Directory for the file
      lines :: list of strings
        The lines of the file

    Returns: filename
      filename :: string
        The path of the written file
    """
    fname = tmp_path / 'portals.txt'
    fname.write_text('\n'.join(lines) + '\n')
    return str(fname)


def intel_url(lat, lon):
    """
    Build an Intel URL with the portal location in the pll parameter.
    """
    return 'https://intel.ingress.com/intel?ll={0},{1}&z=18&pll={0},{1}'.format(lat, lon)
