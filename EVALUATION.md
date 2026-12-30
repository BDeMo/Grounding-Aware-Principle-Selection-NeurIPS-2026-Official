# GAP evaluation

Run the commands from the repository root after configuring the SAM checkpoint
and inference service as described in the [README](README.md). Preparation
and scoring use Pillow, VLMEvalKit, pandas, openpyxl and XlsxWriter.
Follow the dataset providers' terms.
VLMEvalKit downloads missing benchmark data during preparation. Set `LMUData`
to an absolute cache directory before preparation and keep it unchanged
through scoring. The default is `LMUData/` in the project directory.

Choose a [launcher](README.md#choose-a-launcher) and wait for all vLLM
replicas to load the same checkpoint. The mask generator runs on CPU,
with a fixed seed of 42, and its cache can be reused across all seeds.
Crop labels are generated once per image per prediction process with
greedy decoding and seed 0. The reference runs reused these labels on
disk across seeds. The labels stay out of the route prompts.

## Run one seed

```bash
python prepare.py POPE
python masks.py --bench POPE
python scripts/single_gpu.py predict --bench POPE --seed 42
python score_main.py POPE --seed 42
```

For multiple GPUs, replace the prediction step with one of these commands.
Run it once on the machine holding the data and masks. The client sends
images to the replicas and writes one set of predictions.

```bash
# Four GPUs on one host
python scripts/multi_gpu.py predict --gpus 0,1,2,3 --bench POPE --seed 42

# Two hosts, each serving two GPUs
URLS=http://10.0.0.11:8001,http://10.0.0.11:8002,http://10.0.0.12:8001,http://10.0.0.12:8002
python scripts/multi_node.py predict --urls "$URLS" --bench POPE --seed 42
```

The direct entry point `python predict.py --bench POPE --seed 42` also works.
It reads `--urls` (alias `--url`), then `QWEN_URLS`, then `QWEN_URL`, falling
back to `http://127.0.0.1:8001`. Use comma-separated server roots without
`/v1/chat/completions`. The interactive GAP API reads the same environment
variables. The proxy uses `QWEN_BASE` or the first replica for crop labeling.

`--workers` controls concurrent questions (default 16). Each replica can
process up to `QWEN_CONCURRENCY` requests per client process (default 14).
By default the client assigns complete principle requests round-robin, waits for all
responses in a generation and keeps the original order for scoring.
Each call records a zero-based replica index. Request seeds depend on the
benchmark, example, run seed and call slot. Retries keep the same replica
and seed. Preserve the replica count, concurrency, worker count and code
across resumes and seeds. Save existing results separately before changing
those settings.

Use `HallusionBench` or `AMBER` in place of `POPE` for the other datasets.
Preparation verifies the benchmark revisions and image files. It writes
`data/POPE.jsonl` with a string index, an array containing one absolute
image path and the native question. Answers stay out of the inference
manifest. The companion `data/POPE.meta` records counts and SHA-256 digests.
Use a clean cache and regenerate the manifest if the dataset revision or
image paths change.

The scorer expects one row per index in `results/42/POPE.jsonl` and its
companion `POPE.config`. It checks each row's model and run fingerprint.
For external files, `--predictions path/to/file.jsonl` accepts the minimal
format below. A matching `.config` enables run fingerprint checks. For files
without a configuration or mode field, the scorer relies on the declared
mode. Keep external scores separate from the default runs.

```json
{"index":"0","bench":"POPE","seed":42,"predictions":{"instruct":"Yes","full":"No"}}
```

`instruct` denotes direct inference and `full` denotes GAP. To evaluate
only GAP, pass `--conditions full` to both scoring and aggregation.
Scoring uses VLMEvalKit's offline `exact_matching` evaluator, then checks
the native metrics against the extracted answers. Incomplete submissions,
duplicates and mismatched benchmark or seed identifiers fail validation.

## Optional parallel routes

Omitting `--route-mode` uses `joint` unless you explicitly set
`GAP_ROUTE_MODE` for inference. Use the same replicas, seed and inputs
for both runs. These commands assume four servers on one host.

```bash
python scripts/multi_gpu.py predict --gpus 0,1,2,3 --bench POPE --seed 42 --workers 1 --limit 21 --route-mode joint
python scripts/multi_gpu.py predict --gpus 0,1,2,3 --bench POPE --seed 42 --workers 1 --limit 21 --route-mode parallel
```

With one worker, a limited run prints median search latency after the first
grounded question. The recorded `search_seconds` includes initialization,
route generation, diversity assessment, refinement and selection. It excludes
mask preparation, crop labeling and the direct baseline. Runs resume from
saved predictions, so use fresh output directories for new timings.

In `parallel`, two independent requests each have a 1,000-token completion
cap per principle. A text-only call to the same model compares their paths
with a separate 32-token cap. For a single route, diversity is low and the
comparison is skipped. The standard two-generation search makes 16 route
calls, eight comparisons, one initialization and one refinement. Repeated
image inputs and extra calls can offset gains from shorter decoding.
Evaluate accuracy separately because the sampling procedure changes.

Parallel runs use `smoke/parallel/` or `results/parallel/`. To score full
runs, pass `--route-mode parallel` to both `python score_main.py POPE --seed 42`
and `python score_main.py POPE --aggregate`. Parallel reports go to
`scores/parallel/`. Scoring defaults to `joint` regardless of the environment.

## Read the scores

All scores are percentages. Reports under `scores/main/POPE/42/` include
the native results and per-class counts. Each method's JSON report points
to a separate directory containing the evaluation workbook and item records.
Keep generated data, predictions and score artifacts local. They can contain
benchmark content, labels and machine-specific paths.

- **POPE** has 5,127 distinct questions on 500 images. A question contributes
  once to each listed subset. Random, popular and adversarial each have
  1,500 positive and 1,500 negative entries. `Overall/F1` pools all 9,000
  entries with Yes as the positive class. `R_prime` counts explicit No
  answers among absent objects. Unknown answers are incorrect for accuracy
  and give no credit for absent recall. They count as non-Yes for F1.
- **HallusionBench** has 951 questions. `aAcc` scores individual responses.
  `fAcc` and `qAcc` require every response in a figure group or question
  group to be correct. `mean_a_f_q` averages the three scores equally.
- **AMBER** covers 14,216 discriminative questions. `Avg ACC` averages
  Attribute, Existence and Relation accuracy equally. `micro_accuracy`
  weights every question equally.

## Aggregate three seeds

Repeat prediction and scoring for seeds 43 and 44, then run

```bash
python score_main.py POPE --aggregate
```

`scores/main/POPE/summary-full-instruct.csv` and its JSON counterpart
report each seed, the arithmetic mean and sample standard deviation
with denominator 2. Aggregation verifies the saved inputs, artifacts
and evaluator fingerprints. For default runs it also checks the model name,
source files, mask cache and worker count across seeds. Preserve the
original files until it finishes. Record the checkpoint revision and the
server environment separately. A served model name alone cannot identify
the underlying weights.

## Reference configuration

The prompt file is preserved byte for byte from the image-first configuration.
The following SHA-256 hashes identify the files used for the reference run.
The evaluation requirements install VLMEvalKit from its upstream repository.
Compare the hashes before treating scores from a different release as
directly comparable.

| File | SHA-256 |
| --- | --- |
| `run/template.py` | `e87c132670a4372497412acc83fc2f9f974a8a568d98530e4362294e127c58e8` |
| `vlmeval/dataset/image_yorn.py` | `c043da9e72cf2ecb70c40d5655df3a9de0a27faaf3c8295339fecc9d0edf7aee` |
| `vlmeval/dataset/utils/yorn.py` | `9a2aceaa02d5447397e17354d3c846540e7268811d57b4f6882ccb2b94d7dfaf` |

For a grounded example, GAP makes one initialization request, eight
two-route requests and one refinement request. The caps are 384 tokens
for initialization, 2,000 per two-route request and 768 for refinement.
Direct inference has a 4,096-token cap. Crop labeling adds up to three
16-token requests per distinct image. A cap is an upper bound on generated
tokens. The two methods do not have equal token budgets.

Run the offline checks with `python -B -m unittest discover -s tests -p test_score.py`.
