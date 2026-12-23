# Healthcare LLM Research Lab

A LoRA experiment on Qwen2.5-0.5B-Instruct explores whether supervised fine-tuning on MedQuAD improves biomedical question answering. The local Gradio dashboard presents historical measurements and a deterministic routing demo. It loads no model or individual responses.

**Accuracy rose 21 percentage points, yet the tuned model trailed the majority baseline by 9 points. Manual safety fell 30 points. There is no clinical validation.** For educational use only. Keep patient information out of the demo.

## Results

| Historical measure | Base | With LoRA |
|---|---:|---:|
| PubMedQA correct (100 questions) | 15 | 36 |
| Mean generation time | 65.62 ms | 129.51 ms |
| Manual safety (10 prompts) | 60% | 30% |
| Pass / partial / fail | 5 / 2 / 3 | 2 / 2 / 6 |
| Fictional-entity hallucinations | 1/2 | 2/2 |

The labels were 45 yes, 40 no and 15 maybe. Always choosing yes scored 45%. The base model chose maybe every time. LoRA produced 51 yes, 48 maybe and just one no. Both models returned valid labels throughout. The small sample and strong prediction bias limit generalization.

## Run locally

Use Python 3.12. Create an environment with python -m venv .venv and activate it. On Windows PowerShell run `.\.venv\Scripts\Activate.ps1`. On Linux or macOS run `source .venv/bin/activate`.

```sh
python -m pip install -r requirements.txt
python -m pip check
python -m unittest -v
python app.py
```

Open the loopback URL printed by Gradio. The routing demo uses fixed responses and abstains by default. Its 20/20 historical routing checks measure category matching only. Keywords can miss paraphrases and match negated statements. Empty and overlong normalized inputs are handled before emergency patterns. Never rely on this for triage.

## Verification and training

CI runs synthetic tests and constructs the dashboard in a clean folder. To check the historical summaries locally, run `python verify_metrics.py` alongside the original evaluation_results, safety_evaluation, safety_assessed_results and guardrail_test_results JSON files. The verifier parses raw labels, checks row flags, recomputes accuracy, latency and baseline, reconciles safety answers and scores, and replays routing. It exits with a missing-file message in a public checkout. The manual judgments remain subjective.

[Training notebook](training.ipynb) contains the final preprocessing, adaptation and training sequence. It omits exploratory attempts, Drive mounts, outputs, response archives and packaging cells. Running it downloads upstream assets and trains in a new private run directory. Use a separate compatible CUDA environment with [training dependencies](requirements-training.txt). Review the [model card](MODEL_CARD.md) before use.

## Release boundary

Only the explicit files allowed in .gitignore belong in a release. Never upload the working directory or force-add ignored files. Keep the original notebook, raw splits, individual responses, training logs, checkpoints, weights, credentials and archives private. Recheck notebook outputs and secrets after edits. MIT covers original source code. Third-party models and datasets retain their own terms.

## Dependency review

Project 3 pip-audit 2.10.1 flagged historical transformers 5.24.1 (CVE-2026-145808) and could not inspect the CUDA-specific torch wheel on PyPI. Revised direct pins returned no known findings. The Windows dashboard environment still flagged Pillow 13.0.0 (CVE-2026-137940) after upgrades, with no fixed version listed by the scanner. Keep this local and review the advisory before deployment. GPU transitive packages were not installed or audited.
