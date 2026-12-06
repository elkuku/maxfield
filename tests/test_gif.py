"""
Ingress Maxfield - test_gif.py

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

Tests for the frame-by-frame GIF builder.
"""

import os
import shutil

import numpy as np
import pytest
from PIL import Image

from maxfield.results import _write_gif

pytestmark = pytest.mark.skipif(shutil.which('gifsicle') is None,
                                reason='gifsicle is not installed')


def _make_frames(tmp_path, count):
    frames = []
    for i in range(count):
        data = np.zeros((40, 60, 4), dtype=np.uint8)
        data[..., 3] = 255
        data[:, : 10 * (i + 1), 1] = 200
        fname = str(tmp_path / 'frame_{0:05d}.png'.format(i))
        Image.fromarray(data, 'RGBA').save(fname)
        frames.append(fname)
    return frames


def test_write_gif_frames_delay_and_loop(tmp_path):
    frames = _make_frames(tmp_path, 4)
    out = str(tmp_path / 'movie.gif')
    _write_gif(frames, out, delay_ms=500)
    with Image.open(out) as gif:
        assert gif.format == 'GIF'
        assert gif.n_frames == 4
        assert gif.size == (60, 40)
        assert gif.info.get('loop') == 0
        assert gif.info.get('duration') == 500


def test_write_gif_cleans_up_temp_files(tmp_path):
    frames = _make_frames(tmp_path, 2)
    out = str(tmp_path / 'movie.gif')
    _write_gif(frames, out)
    leftovers = [f for f in os.listdir(tmp_path) if f.startswith('gif_')]
    assert leftovers == []


def test_write_gif_fails_without_gifsicle(tmp_path, monkeypatch):
    frames = _make_frames(tmp_path, 1)
    monkeypatch.setattr(shutil, 'which', lambda name: None)
    with pytest.raises(RuntimeError, match='gifsicle'):
        _write_gif(frames, str(tmp_path / 'movie.gif'))
