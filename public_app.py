"""Public portfolio entrypoint: disables research uploads and persisted logs."""
import os
import runpy
from pathlib import Path

os.environ['NEUROPROGRESS_PUBLIC_DEMO'] = '1'
runpy.run_path(str(Path(__file__).with_name('app.py')), run_name='__main__')
