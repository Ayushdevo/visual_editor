import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import experiments


class ExperimentOutputTests(unittest.TestCase):
    def test_existing_output_stops_before_any_training(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / 'runs' / 'dim_64').mkdir(parents=True)
            with patch.object(experiments, '__file__', str(project / 'experiments.py')), \
                 patch.object(sys, 'argv', ['experiments.py']), \
                 patch.object(experiments.subprocess, 'run') as run:
                with self.assertRaises(SystemExit) as error:
                    experiments.main()
                self.assertEqual(error.exception.code, 2)
                run.assert_not_called()

    def test_overwrite_runs_jobs_and_writes_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / 'runs' / 'baseline').mkdir(parents=True)

            def fake_run(command, **kwargs):
                output = Path(command[command.index('--out') + 1])
                output.mkdir(parents=True, exist_ok=True)
                result = {'config': {'lr': .001, 'margin': .3, 'dim': 128,
                                     'mining': 'hard', 'optimizer': 'adam'},
                          'batch_size': 64, 'val_triplet_accuracy': .8, 'test': {'mAP': .1}}
                (output / 'results.json').write_text(json.dumps(result))

            with patch.object(experiments, '__file__', str(project / 'experiments.py')), \
                 patch.object(sys, 'argv', ['experiments.py', '--overwrite']), \
                 patch.object(experiments.subprocess, 'run', side_effect=fake_run) as run:
                experiments.main()
                self.assertEqual(run.call_count, 6)
                for call in run.call_args_list:
                    command = call.args[0]
                    self.assertEqual(command[command.index('--lr') + 1], '0.0001')
            self.assertEqual(len((project / 'runs' / 'results.csv').read_text().splitlines()), 7)


if __name__ == '__main__':
    unittest.main()
