# Run files behind the README numbers

Copies of the `results/` files that the main README cites. Each file holds the full config (models, k,
fusion depth, prompt/dataset/evidence hashes), per-question results, and a `summary` block.

| File | What it is | Key numbers (summary) |
|---|---|---|
| `run_20261201-060649-5463.json` | **Final, dev**: hybrid + rerank, depth 20, k=5 | evidence 87.5%, pass 65.5%, coverage 70.1% |
| `run_20261201-075044-54e4.json` | **Final, heldout**: same config | evidence 85.7%, pass 66.7%, coverage 74.0% |
| `run_20261201-045945-dc41.json` | Dense only (earlier golden-set and evidence version, lenient judge) | evidence 75.0% |
| `run_20261201-051417-dc03.json` | Hybrid + rerank, fusion depth 30 (earlier golden-set version, lenient judge) | evidence 95.8% |
| `run_20261201-073208-4c12.json` | k=8 instead of 5 | coverage 70.8% |
| `run_20261201-062051-0e44.json` | k=8, earlier repeat | coverage 70.4% |
| `run_20261201-073647-06a8.json` | gpt-4o as answer model | coverage 67.2%, false declines 4.2% |
| `run_20261201-063328-c83a.json` | Clarify check on, gpt-4o-mini | pass 72.4%, false clarification 8.3% |
| `run_20261201-065424-0359.json` | Clarify check on, gpt-4o | pass 69.0%, false clarification 8.3% |

Percentages for evidence and false declines are over the answerable questions in the split, so they don't
divide by 29 or 9.
