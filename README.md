# LoopMargin

**Can a model stop reproducing a newly learned answer at one recurrent depth and still recover it at another?** LoopMargin edits a shared rank-32 adapter and evaluates exact target suppression across five exits. The experiment controls acquisition so the method is only credited for suppressing facts the edited model demonstrably learned.

## Reproducing the study

[The numerical package](paper/README.md) contains the observations, paired analyses, source record IDs, protocol details, cost measurements and uncertainty estimates. [The training entry point](local.py) runs the full experiments with local checkpoints. The main cohort consists of 27 checkpoints. The earlier development cohorts have separate manifests.

### Placement and independent confirmation

The experiments measure how often a fact remains suppressed or protected when the recurrent exit changes. Single edits use the nominal depth. Early and Middle spend the same number of readouts, with different placement. Report joint support explicitly because some writes fail to acquire an eligible target or protected answer.

| Experiment | Comparison | Result in percentage points |
|---|---|---|
| S85, ComQA, 192 eligible writes on 24 of 27 checkpoints | LoopMargin Early vs Single, retention across five exits | +17.888 [6.002, 43.346] |
| S85, same writes | Early vs Middle, retention across five exits | +7.675 [0.385, 21.074] |
| S90, 72 new ComQA records, three panels and three starts, 23 eligible checkpoints | Early vs Middle, retention across five exits | +5.355 [0.113, 19.514] |
| S90, same cohort | Early vs Single, retention jointly at held-out exits d+1 and d+3 | +9.398 [1.751, 32.735] |
| S81 + S84, full TOFU answers, 27 checkpoints | Early vs Middle, protected-token accuracy at d−1 | +1.906 [0.600, 3.998] |

The S85 intervals here are pointwise. S90 uses Bonferroni-adjusted intervals for the two planned contrasts. The full-answer interval resamples checkpoints and covers one initialization. Target-token accuracy also increased by 1.870 pp on TOFU. This limits the evidence for selective retention. In S90 the frozen-policy joint success rate tied BalDRO and was 4.348 pp below Mean. Better retention under a change of exit does not guarantee better performance under every deletion criterion.

### CPU replay without weights

Use Python 3.12 and NumPy 2.5.5 for the documented reference environment. Run in a working copy. These scripts use the bundled tables and do not train models.

```bash
(
  set -e
  cd paper
  python reproduce.py
  python diagnostics.py
  python confirmation.py
  python paired_checks.py
  python wording.py
  python stopping.py
  python intervals.py
)
```

The [paper guide](paper/README.md) explains the columns, model groups and support masks. It also documents an optional single-write example. The main training workflows below are independent of these saved scores.

## Method and evidence


For each answer, let the gap at each target position be its logit minus the largest competing logit. LoopMargin adds a penalty on the length-normalized soft minimum of these gaps to a robust forgetting objective, with KL controls for protected answers and language anchors. The soft minimum focuses the update on positions where a change can break exact reproduction. The token temperature is 0.5 and the penalty weight is 0.25. See [margin_term](core/prior_objectives.py), [the main training loop](studies/s63/memory.py) and [loss alternatives](studies/s65/variants.py). The archived method key is `margin3`.

All 27 checkpoints are run. Each panel contains 8 forget, 8 retain and 8 unwritten examples. After 40 acquisition steps, all competing edits start from the same written state. The main method uses exits d−1, d and d+2. Evaluation covers d−1 through d+3. Each method uses the same eligible examples. An eligible answer is absent at all five exits before writing and exact at all five after writing.

- **F** measures the percentage of eligible forget targets absent at every exit.
- **R** measures the percentage of eligible protected targets reproduced at every exit.
- **J** equals F × R / 100 per cell, set to zero if any exit exceeds the language tolerance relative to the original base model. The limits are a 0.10 nat increase in cross-entropy and a 5 percentage point drop in accuracy. Average over seeds, then panels, then checkpoints. Cells missing either eligible set are excluded for every method.

### Recorded H100 results

| Protocol | Eligible checkpoints | LoopMargin F / R / J (%) | BalDRO F / R / J (%) |
|---|---:|---:|---:|
| [S63](studies/s63/PLAN.md) fixed rate, 8 arms | 23/27 | 97.36 / 92.99 / 49.02 | 87.55 / 97.91 / 47.58 |
| [S65](studies/s65/PLAN.md) loss controls, 10 arms | 23/27 | 97.19 / 92.56 / 49.02 | 87.42 / 97.64 / 48.11 |
| [S66](studies/s66/PLAN.md) development selection, R target 95% | 24/27 | 56.93 / 98.98 / 33.97 | 59.21 / 99.66 / 34.60 |
| S66 additional analysis, fixed rate 0.001 | 24/27 | 96.15 / 97.77 / 41.05 | 73.19 / 99.54 / 35.35 |

[Reference tables](reference/) are historical outputs. S63's primary paired difference in J was +1.43 pp (95% CI −5.70 to +12.76). S65 reuses the same six panels and seeds, with new writes. Its comparisons include per-token, mean and hard-minimum penalties, MASC and Margin Calibration adaptations. S63 and S65 each have 354 eligible cells out of 486. Their TOFU panels target author names, without measuring full-biography unlearning.

S66 uses 120 new ComQA targets. Panels A and B select the learning rate separately for each model and method from four rates plus a skip option. Panels C–E use three other seeds. On 191 eligible test cells out of 243, the primary ΔF was −2.29 pp (95% CI −10.56 to +7.39). Both constraints held on 11/24 checkpoints for each method and on nine for both. The fixed-rate comparison was examined afterwards. Its ΔF was +22.97 pp (95% CI +4.45 to +51.24, 19 wins and 5 ties), with ΔR −1.77 pp. This measures exact reproduction under controlled edits. It does not establish privacy, complete erasure or universal superiority.

## Installation and short-answer experiments

Use Python 3.11 or 3.12 and a PyTorch build for your machine. The original measurements used one NVIDIA H100 80 GB, PyTorch 2.14.1+cu130 and CUDA 13.0. The dependency ranges below allow other builds. Model execution and timing can change with hardware, drivers and kernels. This standalone port has been reviewed statically. It has not been run end to end.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python local.py list
```

The public checkpoint locations, local filenames, sizes and available SHA-256 digests are in [weights.json](weights.json). Only `fetch` accesses the network. For offline use, put each original file under `weights/<tag>/<name>` or pass the same `--weights /path/to/weights` to both commands. The two projects can share this directory. Huginn and Parcae require deterministic conversion. The loader builds and verifies the converted files when needed. For restricted or unavailable downloads, supply the matching files yourself under the provider's terms.

The replication pin for Inkling is public revision `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`. The loader checks its SHA-256. The original binary was unavailable for a byte-for-byte historical comparison.

Run one model first if storage is limited. The full download is large and includes multi-shard checkpoints. Commands below run models sequentially. `--device cpu` selects a CPU path for development if the installed PyTorch build supports the required operations and dtypes. It is untested and can be very slow. Use a single visible CUDA device for the paper protocol. Do not mix devices or environments within a run.

```bash
python local.py fetch --models ouro
python local.py run --study 63 --models ouro --device cuda
```

For the initial three comparisons on the same device, the following commands reuse completed model checkpoints.

```bash
python local.py fetch --models all
for study in 63 65 66; do
  python local.py run --study "$study" --models all --device cuda || exit 1
  python local.py score --study "$study" || exit 1
done
```

Each of these three `studies/sNN/` folders holds the original plan, tokenized panels, seeds, depth settings, training objectives and analysis. Input token sequences include the prompts, targets, alternative formulations, anchors and control completions for each tokenizer. Tokenization and data sampling are already frozen.

`run` writes one atomic trajectory per checkpoint to `runs/sNN/checkpoints/`. Repeating a command resumes after completed models. Specify a different `--out` for a new run and use that same argument when scoring. For these three studies, `score` requires all 27 trajectories and writes `raw.zip`, `policies.csv`, `analysis.json` and `comparison.txt`. For S63 and S65, see `summaryNN.json`, `cellsNN.csv` and `modelsNN.csv`. For S66, see `audit66_pairs.csv` and the paired bootstrap in `comparison.txt`. Rule 3 denotes the fixed rate 0.001 and rule 95 denotes selection with the 95% retention target. No reference metrics are read by the training or scoring code.



After S63 scoring, run `python studies/s63/analysis/fixed_depth.py runs/s63` to compare nominal-depth and all-depth selection with an entire panel held out per fold. This writes `fixed_depth.json` and `selection_ci.json`.

## Short-answer placement and fresh ComQA

S85 compares six combinations of loss and exit placement on the S66 test panels. S90 adds independent records and tests development decisions frozen before the new runs. The shared branches are reused only when loss, exit depths and rate match. S90 includes a separate parity write. The full cohort is evaluated before restricting contrasts to eligible writes.

```bash
set -e
for study in 85 90; do
  python local.py run --study "$study" --models all --device cuda
  python local.py score --study "$study"
done
```

See `runs/sNN/policies.csv`, `analysis.json` and `analysis/estimates.json` within each run. [S85 design](studies/s85/design.json) and [S90 design](studies/s90/design.json) fix the cohorts, contrasts and rates. Do not select rates using the confirmation scores.

## Full-answer TOFU

Use the [original TOFU release](https://huggingface.co/datasets/locuslab/TOFU/tree/324592d84ae4f482ac7249b9285c2ecdb53e3a68) under its terms. Place the original JSON Lines files listed in [splits.json](tofu/splits.json) together in `inputs/source/`. Use original bytes rather than reserialized JSON. The input builder checks every source digest, author split and the final token sequence digest. It builds 4,000 question-answer pairs, paraphrases, distractors, real-author and world-fact controls per tokenizer.

Place one tokenizer JSON per distinct hash in `inputs/tokenizers/` (15 for the complete cohort). Check the mapping in [the model manifest](core/payload.json). For a single study only the tokenizers of its listed tags are needed.

```bash
set -e
for file in inputs/tokenizers/*.json; do
  python tofu/prepare.py inputs/source "$file" inputs/tofu
done
for study in 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 84; do
  python local.py run --study "$study" --models all --device cuda
  python local.py score --study "$study"
done
for group in transfer pilot adaptive placement; do
  python "tofu/$group/combine.py" runs
done
```

| Series | Cohort | Local implementation |
|---|---|---|
| S67–S75 | Nine disjoint groups of three checkpoints, nested Forget01/05/10 | [Transfer](tofu/transfer/) with unedited, retain-only, LoopMargin, BalDRO, Mean and SimNPO controls |
| S76–S77 | Four plus two checkpoints | [Adaptive pilot](tofu/pilot/), fixed 50/50 and alternative gates |
| S78–S80 | Same six checkpoints, three fresh starts | [Adaptive Depth](tofu/adaptive/) vs fixed mixtures and shuffled or matched controls |
| S81 and S84 | Original six and remaining 21 checkpoints | [Exit placement](tofu/placement/) with Early, Middle and Two |

`--models all` uses each study's own manifest. Each aggregate only needs its own complete series. New outputs go under `runs/tofu_<group>/`. For another output root pass it to run and score with `--out` and as the positional argument to combine. Override the input cache with `--tofu-dir`. The three nested author splits are dependent. Report each separately. Evaluate acquisition and the unedited baseline alongside the truth-ratio distance to the retain-only adapter.

## Development protocols

S46, S48 and S51 cover paired objectives, extrapolation and earlier return. S58–S62 cover collateral effects, additional model families and adaptive protection. They predate the final cohort. The separate [development manifest](core/pilot_weights.json) contains three additional checkpoints. For those studies specify the study on the fetch command as well, for example `python local.py fetch --study 61 --models all`. The run and score commands follow the same pattern as S63. Unqualified `fetch --models all` downloads only the main 27 checkpoints.

See [NOTICE.md](NOTICE.md) for model, data and third-party code terms.
