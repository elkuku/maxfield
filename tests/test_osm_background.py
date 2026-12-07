"""
Ingress Maxfield - test_osm_background.py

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

Tests for the OpenStreetMap tile math and background stitching.
No network access: urlopen is replaced by a fake tile server.
"""

import re
import urllib.request
from io import BytesIO

import numpy as np
import pytest
from matplotlib import image

from maxfield import results
from maxfield.results import (_latlon_to_pixel, _fetch_osm_background,
                              _OSM_TILE_SIZE)


@pytest.mark.parametrize('zoom', [0, 1, 5, 17])
def test_latlon_to_pixel_origin_is_map_center(zoom):
    x, y = _latlon_to_pixel(0., 0., zoom)
    half = _OSM_TILE_SIZE * 2 ** zoom / 2.
    assert x == pytest.approx(half)
    assert y == pytest.approx(half)


def test_latlon_to_pixel_edges():
    # Date line is at the map edges, the Web Mercator limit at the top
    assert _latlon_to_pixel(-180., 0., 0)[0] == pytest.approx(0.)
    assert _latlon_to_pixel(180., 0., 0)[0] == pytest.approx(256.)
    assert _latlon_to_pixel(0., 85.0511, 0)[1] == pytest.approx(0., abs=0.01)
    assert _latlon_to_pixel(0., -85.0511, 0)[1] == pytest.approx(256., abs=0.01)


def test_latlon_to_pixel_known_tile():
    # Standard slippy-map example: Berlin (13.4050 E, 52.5200 N) at
    # zoom 10 lies in tile x=550, y=335.
    x, y = _latlon_to_pixel(13.4050, 52.5200, 10)
    assert int(x // _OSM_TILE_SIZE) == 550
    assert int(y // _OSM_TILE_SIZE) == 335


def _tile_png(value):
    """
    A 256x256 RGB PNG filled with one gray value.
    """
    buf = BytesIO()
    tile = np.full((_OSM_TILE_SIZE, _OSM_TILE_SIZE, 3), value,
                   dtype=np.uint8)
    image.imsave(buf, tile, format='png')
    return buf.getvalue()


class _FakeResponse:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data


def test_fetch_stitches_tiles_and_crops(monkeypatch):
    requested = []

    def fake_urlopen(req, timeout=None):
        assert timeout == results._OSM_TIMEOUT
        assert 'Ingress-Maxfield' in req.get_header('User-agent')
        z, x, y = map(int, re.search(r'/(\d+)/(\d+)/(\d+)\.png$',
                                     req.full_url).groups())
        requested.append((z, x, y))
        # Encode the tile position in its gray value
        return _FakeResponse(_tile_png((x * 7 + y * 13) % 256))

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)
    zoom = 16
    lon, lat = 13.4050, 52.5200
    bg = _fetch_osm_background(lon, lat, zoom, size=640)
    assert bg is not None
    assert bg.shape[:2] == (640, 640)
    # A 640 px window touches 3 or 4 tiles in each direction
    xs = {r[1] for r in requested}
    ys = {r[2] for r in requested}
    assert len(xs) in (3, 4) and len(ys) in (3, 4)
    assert len(requested) == len(xs) * len(ys)
    assert all(r[0] == zoom for r in requested)
    # The image center must come from the tile containing the center
    px, py = _latlon_to_pixel(lon, lat, zoom)
    tx, ty = int(px // _OSM_TILE_SIZE), int(py // _OSM_TILE_SIZE)
    expected = ((tx * 7 + ty * 13) % 256) / 255.
    assert bg[320, 320, 0] == pytest.approx(expected, abs=1e-3)


def test_fetch_fails_soft(monkeypatch, capsys):
    calls = []

    def broken_urlopen(req, timeout=None):
        calls.append(req.full_url)
        raise urllib.error.URLError('no network')

    monkeypatch.setattr(urllib.request, 'urlopen', broken_urlopen)
    monkeypatch.setattr(results.time, 'sleep', lambda seconds: None)
    assert _fetch_osm_background(0., 0., 10) is None
    # The first tile is tried a few times, then the background is skipped
    assert len(calls) == results._OSM_ATTEMPTS
    assert 'Unable to connect' in capsys.readouterr().out


def test_fetch_retries_a_slow_tile(monkeypatch, capsys):
    failures = {'left': 1}
    pauses = []

    def flaky_urlopen(req, timeout=None):
        if failures['left']:
            failures['left'] -= 1
            raise TimeoutError('The read operation timed out')
        return _FakeResponse(_tile_png(128))

    monkeypatch.setattr(urllib.request, 'urlopen', flaky_urlopen)
    monkeypatch.setattr(results.time, 'sleep', pauses.append)
    bg = _fetch_osm_background(13.4050, 52.5200, 16, size=640)
    assert bg is not None
    assert pauses == [1]
    assert 'retrying' in capsys.readouterr().out


def test_skip_map_background_makes_no_requests(monkeypatch, tmp_path,
                                               optimized_plan):
    def no_network(*args, **kwargs):
        raise AssertionError('tile server contacted')

    monkeypatch.setattr(urllib.request, 'urlopen', no_network)
    optimized_plan.route_agents(max_route_solutions=10,
                                max_route_runtime=5)
    res = results.Results(optimized_plan, outdir=str(tmp_path),
                          skip_map_background=True)
    assert res.image is None
