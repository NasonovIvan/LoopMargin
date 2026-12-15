The repository license covers original code. The Inkling text implementation
in core/ink.py, core/ink_layers.py and core/ink_weights.py adapts Transformers
5.24.0 by the Hugging Face team to native PyTorch recurrence, checkpoint
mapping and local execution. See LICENSE-Transformers.txt (Apache 2.0).
Weights are separate and remain subject to the model authors' terms.
The frozen token sequences are derived from the benchmarks identified in
the study plans. Their original terms still apply. Tokenization is reversible.
Review those terms before redistributing data or making this repository public.
