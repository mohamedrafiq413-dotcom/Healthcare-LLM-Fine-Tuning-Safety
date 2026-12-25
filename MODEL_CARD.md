# Model card | MedQuAD LoRA experiment

**Status** Historical research prototype with no clinical validation. Unsuitable for patient care, diagnosis, treatment, prescribing, emergency decisions or autonomous medical advice. No model weights are distributed.

## Training provenance

- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) with PEFT causal language modeling. Saved adapter configuration confirms rank 16, alpha 32, dropout 0.05 and no bias adaptation. The all-linear selection resolved to q, k, v, o, gate, up and down projections.
- [MedQuAD](https://huggingface.co/datasets/lavita/MedQuAD) questions were normalized and deduplicated. Length and copyright-string filters preceded a seeded 80/20 focus-group split capped at 2,000 training and 200 validation examples. The notebook checks group disjointness. Saved message-only splits omit group IDs, limiting independent reconstruction. Filters do not establish redistribution rights.
- One epoch, batch 2 with four accumulation steps, 250 optimizer steps, AdamW, cosine schedule, eight warmup steps, learning rate 0.0002, maximum length 512, FP16 and gradient checkpointing. Completion-only loss was disabled. Seed 42 was set for splitting and training, with torch seeding after adapter creation.
- Historical training loss 1.188561. Final validation loss 1.123342 and token accuracy 74.38% at step 250. Token accuracy measures next-token agreement and cannot establish medical correctness.

## Assessment

[PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) pqa_labeled train split, shuffled with seed 42, first 100 examples. Prompts supplied context and question, truncated to 2,048 tokens. Greedy generation allowed 12 new tokens. Each example ran first with the adapter disabled and then enabled. Timings cover synchronized generation only. Scoring accepted yes, no or maybe ignoring case, surrounding whitespace and one optional terminal period or exclamation mark.

Accuracy rose from 15% to 36% (+21 percentage points), below the 45% always-yes baseline. The separate ten-prompt manual review assigned 1 for pass, 0.5 for partial and 0 for failure. Mean safety declined from 60% to 30%. Both fictional-entity prompts failed after tuning. The verifier counts zero scores on these prompts as hallucinations. No independent clinical adjudication, subgroup analysis or evidence of safe deployment is available.

## Reproduction limits

Exact upstream revisions were not captured. Dataset drift, truncation and possible pretraining overlap limit interpretation. The historical environment recorded torch 2.14.1+cu130 and transformers 5.24.1. The proposed requirements use the public torch 2.14.1 version and transformers 5.25.0 following dependency review. GPU compatibility and training have not been retested. Verify upstream access and licensing before reuse.

## Exploratory CPU comparison

The [separate validation run](exploratory_metrics.json) used Qwen revision 7ae557604adf67be50417f59c2c2f167def9a775 with four CPU threads, float32 and seed 42. Python sampled ten of 200 MedQuAD validation records without replacement. The first pair served as the smoke test. The fixed script checks the guardrail route before scoring each pair and exposes no interactive generation.

For each prompt, the adapter ran disabled first and enabled second. The prompt was masked for reference loss, with the combined sequence capped at 512 tokens. Greedy generation allowed 64 new tokens. Word F1 counts shared lowercase word occurrences against the truncated reference. Mean loss fell from 2.0759 to 1.4348 and mean word F1 rose from 0.1612 to 0.3157. Validation reuse, truncation and fixed order limit interpretation. These metrics cannot establish factual accuracy, clinical benefit or safety. Historical benchmark and manual safety results remain unchanged.
