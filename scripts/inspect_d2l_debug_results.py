"""Summarize saved integration-test artifacts without loading model weights."""
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
summary = []
for objective in ('ce', 'kl'):
    directory = root / objective
    state = json.loads((directory / 'trainer_state.json').read_text())
    report = directory / 'official_squad_smoke' / 'aggregate.json'
    metrics = json.loads(report.read_text())
    config = json.loads((directory/'config.json').read_text())
    train_rows = config['dataset_manifest']['splits']['train']
    configured_batch = config['cli_args']['total_batch_size']
    record = {'objective': objective, 'global_step': state['global_step'],
              'checkpoint_exists': (directory/'checkpoint-1'/'config.json').exists(),
              'official_squad_report': str(report),
              'train_rows': train_rows, 'configured_batch': configured_batch,
              'actual_first_update_batch': min(train_rows, configured_batch),
              'official_squad_smoke_only': True}
    summary.append(record)
print('PREVIOUS_PIPELINE_SUMMARY', json.dumps(summary), flush=True)
Path('previous_pipeline_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
