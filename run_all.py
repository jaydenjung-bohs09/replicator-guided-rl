"""Generate both experiments, verify their outputs, and rebuild plots and tables."""
from pathlib import Path
import argparse,subprocess,sys
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--no-figures',action='store_true',help='Run simulation, audits and tables without rendering graphs.')
args=p.parse_args()
steps=['run_application_study.py','qa_independent.py','run_cost_benefit_study.py','verify_artifact.py','build_tables.py']
if not args.no_figures:steps.append('create_application_figures.py')
for name in steps:
    print(f'Running {name}',flush=True)
    subprocess.run([sys.executable,str(ROOT/name)],cwd=ROOT,check=True)
print('Complete. All generated materials are under results/.',flush=True)
