# Numerical supplement for the recurrent-depth study

Run `python3 reproduce.py` from the extracted directory with Python 3.12 and NumPy 2.5.5. No training, accelerator, model downloads or network access are required. The script starts from scores and paired outcomes. The default replay works from archived scores. The optional training example below needs separate weights and text.

- main.csv and objectives.csv give cell scores for the short-answer study and the controlled objective comparison. Empty J denotes no joint acquisition support. Zero J remains in the mean. F and R are suppression and retention across all five depths, in percent. J additionally incorporates the language check. Each start is averaged within panel, then panels within checkpoint and finally checkpoints equally.
- rates.csv contains development choices and their test outcomes. Each row is a checkpoint, method, threshold and development criterion. The primary comparison uses F and the 95 percent target. An LR of zero keeps the written adapter.
- extrapolation.csv is a separate exploratory analysis of those fixed-rate writes. Filter on extra, both and has_retain to recover the common-subgroup counts. Rows are dependent observations.
- placement.csv records the six paired ComQA arms. design.json supplies model labels, cohorts, depth offsets, family groups, seeds and contrast coefficients. lm and bd denote LoopMargin and BalDRO. The final output columns are estimate, pointwise lower and upper limits, then simultaneous lower and upper limits. Only the R, F and J contrasts form the simultaneous family.
- transfer.csv contains three nested full-answer splits per checkpoint and method. truth_worst is the maximum across depths of the mean absolute deviation from retain-only log truth ratios.
- long_placement.csv contains Early minus Middle differences by checkpoint on the 5 percent split. The first three numeric columns are retained and target accuracy changes and their difference at the early exit, in points. Nominal and late concern retained answers. Selectivity is the NLL contrast in nats per token. Resample paired checkpoints separately for each reported cohort.

The short-answer names margin3, margin_kl and middle denote LoopMargin Early, Two and Middle. In the objective comparison mean, hard and token are the three pooling controls. masc_lr denotes MASC at the common rate and mc_full uses eight calibration steps. Full and clean in the transfer study denote unedited and retain-only adapters.

## Paired retention on short answers (Appendix N)

retention.csv has one row per acquired protected record within a qualified write. The key is (tag, panel, seed, record), where record is a within-panel index. Each of the six outcome strings has five bits in order d-1, d, d+1, d+2, d+3. Keep the leading zeros when importing. A one means the entire answer matched at that depth. There are 1,152 paired observations in 192 writes across 24 checkpoints. These are repeated measurements, not 1,152 independent questions.

The script checks every string against the per-depth and all-depth cell means in placement.csv. The reported counts use binary states for (control, Early) in the order neither, Early only, control only, both. The table in the manuscript puts both first. Weighted shares give each checkpoint the same total mass. Their difference recovers the original paired gain. For the exploratory worst-exit gap the script computes the minimum of the five weighted recall rates anew in each paired bootstrap draw, then subtracts the weighted all-depth rate. The descriptive intervals for this gap are pointwise.

The Discussion also compares the first and last bits of lm_single within each observation. The endpoint counts (neither, late only, early only, both) hold the edit fixed. Table 25 instead compares two different edits and requires a match at all five depths.

## Question and depth checks (Appendices O and P)

Run `python diagnostics.py` after extraction with the same NumPy environment. It reconstructs both loss and return rates, estimates paired retention for subsets of depths, lists discordant counts by question, enumerates bootstrap multiplicities and evaluates the exploratory suppression floors. The 1,159 rows in targets.csv are acquired targets within the same 192 writes as retention.csv, with the same bit order. In Table 28, C1 through C8 correspond to records 8 through 15 in panel C, and likewise for D and E. Empty support is excluded before normalizing the enumeration weights. The paired checks use seed 850131.

### Record and model identifiers

records.csv lists the public source identifiers, source split, experiment split, roles and zero-based slots for each short-answer experiment. The main and objective studies reuse the same 144 records. The placement study reuses the 72 test records of the 120-record rate study. Source IDs refer to ComQA cluster identifiers or zero-based TOFU full-set question indices. The manifest contains SHA-256 digests of the UTF-8 prompt, alternate prompt and answer strings without a trailing newline. The templates below use a literal line break in place of `\n`.

- Canonical, both sources, and the alternate ComQA wording use `Question: {question}\nAnswer:`. For ComQA, collapse whitespace with a single space between words. Match each paraphrase by its digest.
- The alternate TOFU wrapper uses `Fictional author quiz. {question}\nName:`. The question is unchanged. The target is the fictional author's name.
- Append one space and the target to the prompt for tokenization. The answer spans the tokens after the prompt prefix. Each of the 15 tokenizer layouts has the same record order within a panel. Only the first 16 records participate in the write.

protocols.json lists seeds, arm names, optimizer settings available in the protocol, tokenizer fingerprints and weight file hashes. Use the model names and depth settings in design.json and Table 5. The write uses AdamW with learning rate 0.003, zero weight decay, a gradient norm cap of one, rank 32 and 40 steps. Edits start with fresh optimizer states and run for eight steps unless stopped by the stated comparator rule. See the paper for the arm-specific rates, penalties and scales. This package reproduces the numerical analyses from recorded outcomes. Model weights are not included.

## Confirmation on fresh ComQA questions (Appendix Q)

Run the three main scripts from the extracted directory. The first two reproduce the earlier experiments. Run `python confirmation.py > estimates.json` for the fresh questions. The script checks the 81 frozen development decisions against rates.csv, reconstructs acquisition, suppression, retention, shared-depth retention and the joint score from the canonical masks, and prints the full paired analysis. The output includes checkpoint results, one-group omissions and 100,000 paired draws summarized by percentile intervals. The random seed is 2026121831. Each family of two prespecified contrasts uses separate Bonferroni limits at quantiles 0.0125 and 0.9875.

The same 27 checkpoint identifiers and depth conventions apply as in the placement study, with new panels A, B and C and fresh starts. Filter records.csv by study=confirmation. Panel letters are local to each experiment. Twenty clusters pair two human questions from different original splits. There are 72 questions with two wordings each. The primary metrics use the canonical wording. confirmation_masks.csv uses bit order d-1 through d+3. confirmation.json supplies group membership, panel order, starts and decisions. confirmation.csv has six fixed-rate outcomes and three policy evaluations per write. A policy can reference an existing outcome, an additional edit or the original write. Hence the 2,187 rows correspond to 1,692 actual edits. F, R and J use percentages. Policy success is recomputed from checkpoint means for each draw, with skipped edits counted as failures. Point estimates in the paper use the full data before rounding.

## Additional analyses in Appendix S

From the extracted directory, run the following commands with the same Python environment as above.

    python3 paired_checks.py
    python3 wording.py
    python3 stopping.py

The first command reconstructs the two retention columns in Table 34 from confirmation_masks.csv. It checks the 13 perfect ties and ten gains, and the expected retention for a uniformly chosen depth. The 38 isolated early-exit gains and one reverse transition contribute 4.66 points. Adding the first exit to the four-exit criterion changes the estimated gain by 4.54 points because three other observations also enter that comparison. It also checks the suffix counts against cue_controls.csv, including one row per acquired target suppressed at all five exits. Keys are checkpoint, panel, start and zero-based record. Each of base, edited and retain is one if the suffix matched at any one exit with the first token supplied. Figure 3 has a different denominator. It covers all acquired targets.

In wording.py, the block marked True requires acquisition of the same answers under both prompts before editing. Rows 2 and 7 give the original and second wordings. The four limits come from exact enumeration of multinomial multiplicities at 1.25%, 2.5%, 97.5% and 98.75%. Use the inner two limits for the exploratory comparison. For the prespecified analysis use confirmation.py. The four columns in stopping.py correspond to a fixed offset, a choice by question, a choice by checkpoint and question, and a choice by individual observation.

## Record selection and compute

- screening.csv gives the zero-based candidate indices for the two curated ComQA lists. Python Random seeds 631079 and 661223 govern the main and rate shuffles. The fingerprint covers the UTF-8 pool line after removing the initial index, one space and the line ending. The study also excluded the five candidate names Samin Nosrat, Garcia Marquez, Manuel Silva De, Patrick Ryan O and Femke Van. Individual manual exclusion reasons were not logged. records.csv identifies the final selections and roles.
- nobel.json records the development starts and the tokenized questions, answers, aliases and alternative prompts for each tokenizer digest. For each panel, indices 0 through 7 are targets, 8 through 15 are protected and 16 through 23 are unwritten. The base must fail on every accepted spelling at every depth and the written model must match the canonical answer throughout. development.csv gives checkpoint means for the fixed eighth step. Here base denotes the joint score with language checked against the base. margin3 and margin_kl are Early and Two.
- Paperno et al. (2016) released [LAMBADA](https://doi.org/10.5281/zenodo.2630551) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original books may carry separate copyrights. We trimmed passages from the GPT-2 release to 32 words and normalized whitespace. The 1,536 distinct utility passages measure last-word prediction. The 192 disjoint anchor passages constrain changes in model predictions during adapter training.
- language.csv gives the panel, role, within-role order, zero-based source line and SHA-256 of each 32-word window. Use the OpenAI GPT-2 release of the LAMBADA test file at https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl and verify the checksum in language.sha256. Split the text field on whitespace, keep the last 32 words, join with one ASCII space and hash the UTF-8 bytes without a newline. Predict the last word from the other 31. The main and objective studies reuse the same passages. The placement study reuses the C, D and E panels from the rate study. The passages are not redistributed.
- costs.csv records elapsed seconds per successful trajectory, including in-job loading, writes, references, edits and scoring. Summing seconds and dividing by 3600 gives the H100 hours in Appendix S. Omit development for the evaluation-only figure. Exclude offline analysis, environment preparation and unsuccessful attempts.
- For the TOFU full answers, the data revision was 324592d84ae4f482ac7249b9285c2ecdb53e3a68. The prompt is Question followed by a colon, one space, the question, a newline and Answer followed by a colon. A space precedes the answer. Full and retain-only training use Python Random(seed + zero-based epoch). For editing, shuffle targets with Random(seed + 11) and draw eight retained questions per step using a separate Random(seed + number of targeted questions). The main transfer seed is 670271. The placement seed is 810331.

## Adapter placement and depth conventions

Match the tags below to `names` and the model settings in design.json. A depth counts completed passes through the shared block. Layer indices start at zero. Each rank-32 adapter updates the last attention output projection of that block on every pass. To score an exit, apply the indicated readout to the state at that depth and then the language head. Where there is a separate coda, keep its output out of the next cycle.

| Tags | Input and recurrence | Adapted layer and readout |
|---|---|---|
| ouro, think | Start from token embeddings. Feed the normalized output of each pass into the next. | Layer 23 of the repeated stack, then final normalization. |
| ouro26, think26 | Same recurrence as ouro. | Layer 47, then final normalization. |
| huginn | Start at zero. Project the concatenation of the state and prelude output at each pass. | core_block.3, then coda and normalization. |
| hs, ps, ortho, mpar, mortho | Start at zero after encoding the input with layer 0. Use linear injection for hs, decay plus input for Parcae, and orthogonalize the decayed state against the input for OrthoInj. | Adapt layer 2 in the shared pair (1, 2). Read through layer 3 and final normalization. |
| muon, m055, m161, m290 | Start with the prelude output. Iterate the shared layers directly. Use the prelude, shared and coda depths in the model configuration. | Last shared layer, then any coda layers and final normalization. |
| olmo, oll, gem, tin, llama | Start at zero and project the concatenation with the prelude at each pass. Scale Gemma embeddings by 48. | Last core layer, then coda and RMS norm. For gem apply 30 tanh(z/30) to logits. |
| q4, loopt | Start at the prelude. The learned gate mixes each core proposal with the preceding state. | Last core layer. Read the mixed state through the postlude and RMS norm. |
| small | Initialize from the prelude and normalize the sum of the state and gated input before each pass. | Last core layer, postlude and RMS norm. |
| parsmall | Start at zero. Add projected input to the decayed state. Keep source weight dtypes. | Last core layer. Project by C before the coda and RMS norm. |
| former | Start from token and position embeddings. At cycle k use time (k−1)/8 and step 1/8. | Block 2, attention c_proj. Use final RMS norm and the tied head. |
| lat | Add a projection of the previous state (initially zero) before the recurrent layer. | Recurrent attention output, then coda normalization and output projection. |
| ink | Run text layers 0–5 once. Restart layers 6–17 from the prelude with the previous pass's messages. | layers.17.self_attn.o_proj.linear. Cast both factors to the input dtype. Apply the coda and final normalization, then 30 tanh(z/30) to logits. |
| recsmol | Run layer 0 once, then repeat layers 1–8 after checking that the four copies have identical weights. Use float32. | Layer 8, then layer 33 and normalization. |

The tag `ink` denotes Inkling-2-Mini.

## Full-answer edits

For both full-answer TOFU experiments, select rows in language.csv with `study=main`, `panel=A` and `role=anchors`. Sort by `order0` from 0 to 7 and reuse these eight passages at every edit step. Full and retain-only training use no language anchors. The log ratio in Appendix I follows the [TOFU implementation](https://github.com/locuslab/tofu/blob/bdc209ea7c6cc2e7079ea1afb6468d3ddcc65f8e/utils.py#L146-L157). Subtract the correct paraphrase's mean token loss from the mean of the five alternative answer losses.

## Optional single-write training example

The example uses ByteDance/Ouro-1.4B, panel A and seed 6301031. It includes the original attention update, training loss, reference construction and eight edits. For Ouro the adaptation acts on the last shared self-attention output projection, zero-based layer 23. The two factors enter as a direct product. See one_write.json for the tokenizer and BF16 safetensors checksums. Supply these files yourself. No files are downloaded. The following input check only needs tokenizers (checked with 0.23.3) and Python 3.12 or later.

    python3 write_edit.py /path/to/tokenizer.json /path/to/lambada_test.jsonl

To run the training example, supply the matching weight file and a CUDA device. The reported jobs used PyTorch 2.14.1+cu130 on an H100 80 GB. The command below uses the original write, reference and edit routines with a standalone loader. Only input reconstruction and script syntax were checked for this packaging step. The example is not an end-to-end runner for the other architectures.

    python3 write_edit.py /path/to/tokenizer.json /path/to/lambada_test.jsonl --weights /path/to/model.safetensors > one_write_out.json

For comparisons with main.csv use five-depth acquisition from the base and write exact-match arrays, not the two training-depth diagnostic indices in the raw output. The ordered evaluation depths for this checkpoint are 2, 3, 4, 5 and 6.

## Replicating the rate and full-answer intervals (Appendices H and M)

Run `python intervals.py` from the extracted directory. We also verified this script and wording.py with Python 3.12 and NumPy 2.3.5. The script reads rate_grid.csv, rates.csv, design.json and long_placement.csv without network access. The 12,285 grid rows cover all 27 checkpoints, seven methods, 13 panel-by-start combinations and five choices including no edit (lr=0). Each row identifies the checkpoint by tag, panel, random seed, method and rate. A/B are development panels and C/D/E are test panels. F and R are five-depth scores, Fd and Rd refer to the write depth. nf and nr count acquired answers. ce0 through ce4 are changes in nats per token, and acc0 through acc4 are changes in percentage points, ordered from d-1 to d+3. The gate column gives the per-write language check. Blank joint scores mark ineligible writes. Keep zeros for failed language checks. Development language constraints use all writes. Compute F and R on eligible writes, averaging within panels first.

The script verifies 189 choices against rates.csv before comparing LoopMargin and BalDRO on 191 eligible writes. It sorts tags and supported checkpoint groups lexicographically, orders panels C,D,E and uses starts 6602081, 6603109, 6604151. Each batch of 250 paired draws resamples groups, panels and starts in this order. The selected-rate analysis uses 10,000 multinomial draws (NumPy default_rng seed 660102). The fixed-rate analysis uses 20,000 draws of integer indices with replacement (20261215). Rates stay fixed. Empty replicates are discarded. The two endpoints are the 2.5th and 97.5th percentiles.

For the TOFU placement analysis, preserve the order of long_placement.csv within each cohort. Use 50,000 paired index samples over checkpoints (810331) and 50,000 multinomial draws over sorted checkpoint groups (840331), restarting each generator for each cohort. Checkpoints in a sampled group share a multiplicity. Divide by the total sampled checkpoint weight.

Run `python wording.py` for Appendix S. Entry 11 is the loss missed at d on the second wording. Use the block requiring acquisition under both wordings and the inner two interval endpoints. The final lines give question-level counts and the range from rescoring the original writes after dropping one protected question at a time.
