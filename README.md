# LoopMargin

**Can a model stop reproducing a newly learned answer at one recurrent depth and still recover it at another?** LoopMargin edits a shared rank-32 adapter and evaluates exact target suppression across five exits. The experiment controls acquisition so the method is only credited for suppressing facts the edited model demonstrably learned.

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

## Standalone execution

Use Python 3.11 or 3.12 and a PyTorch build for your machine. The original measurements used one NVIDIA H100 80 GB, PyTorch 2.14.1+cu130 and CUDA 13.0. The dependency ranges below allow other builds. Model execution and timing can change with hardware, drivers and kernels. This standalone port has been reviewed statically. It has not been run end to end.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python local.py list
```

The public checkpoint locations, local filenames, sizes and available SHA-256 digests are in [weights.json](weights.json). Only `fetch` accesses the network. For offline use, put each original file under `weights/<tag>/<name>` or pass the same `--weights /path/to/weights` to both commands. The two projects can share this directory. Huginn and Parcae require deterministic conversion. The loader builds and verifies the converted files when needed. For restricted or unavailable downloads, supply the matching files yourself under the provider's terms.

Inkling is the one exception to historical SHA-256 verification. Its original manifest records the file size but lacks a public immutable revision and digest. The download points at the public main branch. Check the provenance of that file before comparing results. New runs record the digest of every loaded file.

Run one model first if storage is limited. The full download is large and includes multi-shard checkpoints. Commands below run models sequentially. `--device cpu` selects a CPU path for development if the installed PyTorch build supports the required operations and dtypes. It is untested and can be very slow. Use a single visible CUDA device for the paper protocol. Do not mix devices or environments within a run.

```bash
python local.py fetch --models ouro
python local.py run --study 63 --models ouro --device cuda
```

For all published comparisons on the same device, the following commands reuse completed model checkpoints.

```bash
python local.py fetch --models all
for study in 63 65 66; do
  python local.py run --study "$study" --models all --device cuda || exit 1
  python local.py score --study "$study" || exit 1
done
```

Each `studies/sNN/` folder holds the original plan, tokenized panels, seeds, depth settings, training objectives and analysis. Input token sequences include the prompts, targets, alternative formulations, anchors and control completions for each tokenizer. Tokenization and data sampling are already frozen.

`run` writes one atomic trajectory per checkpoint to `runs/sNN/checkpoints/`. Repeating a command resumes after completed models. Specify a different `--out` for a new run and use that same argument when scoring. The separate `score` command requires all 27 trajectories and writes `raw.zip`, `policies.csv`, `analysis.json` and `comparison.txt`. For S63 and S65, see `summaryNN.json`, `cellsNN.csv` and `modelsNN.csv`. For S66, see `audit66_pairs.csv` and the paired bootstrap in `comparison.txt`. Rule 3 denotes the fixed rate 0.001 and rule 95 denotes selection with the 95% retention target. No reference metrics are read by the training or scoring code.

See [NOTICE.md](NOTICE.md) for model, data and third-party code terms.
