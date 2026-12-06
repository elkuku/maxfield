"""
Ingress Maxfield - test_read_portal_file.py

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

Tests for maxfield.maxfield.read_portal_file().
"""

import pytest

from maxfield.maxfield import read_portal_file
from conftest import write_portal_file, intel_url


def test_example_file(example_portals):
    assert len(example_portals) == 18
    first = example_portals[0]
    assert first['name'] == 'The Kissing Stone'
    assert first['lat'] == pytest.approx(38.032646)
    assert first['lon'] == pytest.approx(-78.477578)
    assert first['keys'] == 0
    assert first['sbul'] is False


def test_keys_sbul_and_comments(tmp_path):
    fname = write_portal_file(tmp_path, [
        '# a comment line',
        '',
        'Alpha; {0}; 3; SBUL'.format(intel_url(1.0, 2.0)),
        'Beta; {0} # trailing comment'.format(intel_url(1.1, 2.1)),
        'Gamma; sbul; {0}; undefined;'.format(intel_url(1.2, 2.2)),
    ])
    portals = read_portal_file(fname)
    assert [p['name'] for p in portals] == ['Alpha', 'Beta', 'Gamma']
    assert portals[0]['keys'] == 3
    assert portals[0]['sbul'] is True
    assert portals[1]['keys'] == 0
    assert portals[1]['sbul'] is False
    assert portals[2]['sbul'] is True
    assert portals[1]['lat'] == pytest.approx(1.1)
    assert portals[1]['lon'] == pytest.approx(2.1)


def test_duplicate_location_is_skipped(tmp_path, capsys):
    fname = write_portal_file(tmp_path, [
        'Alpha; {0}'.format(intel_url(1.0, 2.0)),
        'Alpha again; {0}'.format(intel_url(1.0, 2.0)),
    ])
    portals = read_portal_file(fname)
    assert len(portals) == 1
    assert 'duplicate' in capsys.readouterr().out


@pytest.mark.parametrize('line, message', [
    ('NoUrl; 3', 'missing Intel URL'),
    ('Twice; {0}; {1}'.format(intel_url(1, 2), intel_url(3, 4)),
     'multiple Intel URLs'),
    ('Keys; {0}; 2; 3'.format(intel_url(1, 2)), 'multiple key entries'),
    ('Sbul; {0}; SBUL; sbul'.format(intel_url(1, 2)),
     'multiple SBUL entries'),
    ('Junk; {0}; banana'.format(intel_url(1, 2)), 'Unknown property'),
    ('BadUrl; https://intel.ingress.com/intel?pll=1,2&pll=3,4',
     'incorrect Intel URL'),
])
def test_malformed_lines(tmp_path, line, message):
    fname = write_portal_file(tmp_path, [line])
    with pytest.raises(ValueError, match=message):
        read_portal_file(fname)
