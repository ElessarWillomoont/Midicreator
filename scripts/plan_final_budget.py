import json
from pathlib import Path
from training_v2.control import plan
if __name__=='__main__':
 result=plan(json.loads(Path('docs/final-benchmark.json').read_text()))
 Path('docs/final-budget.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
