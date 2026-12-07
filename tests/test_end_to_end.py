"""
Ingress Maxfield - test_end_to_end.py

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

End-to-end smoke tests: full pipeline and command line.
"""

import csv
import os
import shutil
import subprocess
import sys
import re

import pytest

from maxfield.maxfield import maxfield
from conftest import REPO_DIR

TEXT_OUTPUTS = ['key_preparation.txt', 'ownership_preparation.txt',
                'agent_key_preparation.txt', 'agent_assignments.txt']
CSV_OUTPUTS = ['key_preparation.csv', 'agent_key_preparation.csv',
               'agent_assignments.csv']


def test_pipeline_text_outputs(example_file, tmp_path, seeded):
    maxfield(example_file, num_agents=2, num_field_iterations=10,
             max_route_solutions=50, max_route_runtime=5,
             outdir=str(tmp_path), skip_plots=True, output_csv=True)
    for fname in TEXT_OUTPUTS + CSV_OUTPUTS + \
            ['agent_1_assignment.txt', 'agent_2_assignment.txt']:
        assert (tmp_path / fname).stat().st_size > 0, fname
    assert not (tmp_path / 'link_map.png').exists()
    # Every link appears once in the assignments CSV
    with open(tmp_path / 'agent_assignments.csv') as fin:
        rows = list(csv.reader(fin))
    with open(tmp_path / 'key_preparation.csv') as fin:
        keys = list(csv.reader(fin))
    num_links = len(rows) - 1
    assert num_links > 0
    # Keys needed (first column of key prep) adds up to the number of links
    assert sum(int(row[0]) for row in keys[1:]) == num_links


@pytest.mark.skipif(shutil.which('gifsicle') is None,
                    reason='gifsicle is not installed')
def test_pipeline_with_plots(example_file, tmp_path, seeded):
    maxfield(example_file, num_agents=1, num_field_iterations=5,
             outdir=str(tmp_path), skip_map_background=True)
    for fname in ['portal_map.png', 'link_map.png', 'plan_movie.gif']:
        assert (tmp_path / fname).stat().st_size > 0, fname
    frames = os.listdir(tmp_path / 'frames')
    assert len(frames) > 10
    with open(tmp_path / 'plan_movie.gif', 'rb') as fin:
        assert fin.read(6) in (b'GIF87a', b'GIF89a')


@pytest.mark.skipif(shutil.which('gifsicle') is None,
                    reason='gifsicle is not installed')
def test_step_plots_announce_the_frame_count(example_file, tmp_path,
                                             seeded, capsys):
    maxfield(example_file, num_agents=3, num_field_iterations=5,
             outdir=str(tmp_path), skip_map_background=True, verbose=True)
    out = capsys.readouterr().out
    match = re.search(r'Generating step-by-step plots: (\d+) frames\.', out)
    assert match, out
    assert int(match.group(1)) == len(os.listdir(tmp_path / 'frames'))
    assert 'Saving GIF: converting {0} frames.'.format(match.group(1)) in out
    assert 'Saving GIF: merging frames with gifsicle.' in out


@pytest.mark.skipif(shutil.which('gifsicle') is None,
                    reason='gifsicle is not installed')
def test_frame_per_link_and_plot_dpi(example_file, tmp_path, seeded, capsys):
    from PIL import Image
    maxfield(example_file, num_agents=3, num_field_iterations=5,
             outdir=str(tmp_path), skip_map_background=True,
             plot_dpi=80, frame_per_link=True, output_csv=True,
             verbose=True)
    with open(tmp_path / 'agent_assignments.csv') as fin:
        num_links = len(list(csv.reader(fin))) - 1
    frames = sorted(os.listdir(tmp_path / 'frames'))
    # One initial frame plus exactly one frame per link
    assert len(frames) == num_links + 1
    out = capsys.readouterr().out
    assert 'Generating step-by-step plots: {0} frames.'.format(
        num_links + 1) in out
    for fname in [os.path.join('frames', frames[1]), 'link_map.png']:
        with Image.open(tmp_path / fname) as img:
            assert img.size == (608, 640), fname
    with Image.open(tmp_path / 'plan_movie.gif') as gif:
        assert gif.size == (608, 640)
        assert gif.n_frames == num_links + 1


def test_command_line_output_is_line_buffered(tmp_path):
    # Progress must reach a log file line by line while the run is going,
    # not in 8 KB blocks or only at the end
    script = os.path.join(REPO_DIR, 'bin', 'maxfield-plan')
    code = ('import atexit, runpy, sys\n'
            'atexit.register(lambda: sys.stderr.write('
            '"LINE_BUFFERING=%s" % sys.stdout.line_buffering))\n'
            'sys.argv = ["maxfield-plan", "--version"]\n'
            'runpy.run_path({0!r}, run_name="__main__")\n'.format(script))
    env = dict(os.environ)
    env['PYTHONPATH'] = REPO_DIR + os.pathsep + env.get('PYTHONPATH', '')
    env.pop('PYTHONUNBUFFERED', None)
    with open(tmp_path / 'log.txt', 'w') as fout:
        proc = subprocess.run([sys.executable, '-c', code], stdout=fout,
                              stderr=subprocess.PIPE, text=True, env=env,
                              timeout=120)
    assert 'LINE_BUFFERING=True' in proc.stderr, proc.stderr


def test_command_line(example_file, tmp_path):
    cmd = [sys.executable, os.path.join(REPO_DIR, 'bin', 'maxfield-plan'),
           example_file, '-n', '2', '--num_field_iterations', '10',
           '--max_route_runtime', '5', '-o', str(tmp_path),
           '--skip_plots', '-v']
    env = dict(os.environ)
    env['PYTHONPATH'] = REPO_DIR + os.pathsep + env.get('PYTHONPATH', '')
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env,
                          timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert 'TOTAL AP' in proc.stdout
    assert 'Total plan build time' in proc.stdout
    for fname in TEXT_OUTPUTS:
        assert (tmp_path / fname).exists()
