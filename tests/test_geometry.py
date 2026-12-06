"""
Ingress Maxfield - test_geometry.py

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

Tests for maxfield.geometry.
"""

import numpy as np
import pytest

from maxfield import geometry


def test_spherical_distances_known_values():
    # One degree of latitude along a meridian and one degree of
    # longitude along the equator are both R*pi/180.
    LL = np.deg2rad([[0., 0.], [0., 1.], [1., 0.]])
    dists = geometry.calc_spherical_distances(LL)
    one_degree = geometry._R_EARTH*np.pi/180.
    assert dists.shape == (3, 3)
    assert np.allclose(np.diag(dists), 0.)
    assert np.allclose(dists, dists.T)
    assert dists[0, 1] == pytest.approx(one_degree)
    assert dists[0, 2] == pytest.approx(one_degree)


def test_spherical_distances_antipodal():
    LL = np.deg2rad([[0., 0.], [180., 0.]])
    dists = geometry.calc_spherical_distances(LL)
    assert dists[0, 1] == pytest.approx(np.pi*geometry._R_EARTH)


def test_gnomonic_proj_preserves_layout():
    # Small square around (10E, 45N): the projection is centred on
    # the bounding-box centre, so the points are symmetric about 0.
    LL = np.deg2rad([[9.999, 44.999], [10.001, 44.999],
                     [10.001, 45.001], [9.999, 45.001]])
    xy = geometry.gnomonic_proj(LL)
    assert xy.shape == (4, 2)
    assert np.allclose(np.mean(xy, axis=0), 0., atol=1e-3)
    # east is +x, north is +y
    assert xy[1, 0] > xy[0, 0]
    assert xy[2, 1] > xy[1, 1]
    # sides should be close to the spherical distances (~160 m)
    sphere = geometry.calc_spherical_distances(LL)
    assert np.linalg.norm(xy[1]-xy[0]) == pytest.approx(sphere[0, 1], rel=1e-3)


def test_gnomonic_proj_rejects_spread_points():
    LL = np.deg2rad([[-100., 0.], [100., 0.]])
    with pytest.raises(ValueError, match='single hemisphere'):
        geometry.gnomonic_proj(LL)


def test_web_mercator_fits_static_map(example_portals):
    LL = np.deg2rad([[p['lon'], p['lat']] for p in example_portals])
    xy, zoom, center = geometry.web_mercator_proj(LL)
    assert xy.shape == (len(example_portals), 2)
    assert 1 <= zoom <= 20
    assert np.all(xy >= 0.) and np.all(xy <= 640.)
    # Equal padding on both sides
    assert np.min(xy[:, 0]) == pytest.approx(640.-np.max(xy[:, 0]))
    assert np.min(xy[:, 1]) == pytest.approx(640.-np.max(xy[:, 1]))
    # Centre lies within the portals' bounding box
    lons = [p['lon'] for p in example_portals]
    lats = [p['lat'] for p in example_portals]
    assert min(lons) <= center[0] <= max(lons)
    assert min(lats) <= center[1] <= max(lats)
