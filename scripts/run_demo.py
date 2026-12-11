"""Run data validation, AIS-CV and archived checkpoint replay from any directory."""
from pathlib import Path
import subprocess,sys,importlib.util
HERE=Path(__file__).resolve().parent
for script in ['check_data.py','reproduce_registration.py','reproduce_baseline.py']:
    subprocess.run([sys.executable,str(HERE/script)],check=True)
if importlib.util.find_spec('torch'):
    subprocess.run([sys.executable,str(HERE/'evaluate_checkpoints.py')],check=True)
else:
    print('Numpy baseline complete. Install requirements-model.txt to replay DA-CFP and Shared-Gate checkpoints.')
print('Outputs saved beside the repository in its outputs/ directory.')
