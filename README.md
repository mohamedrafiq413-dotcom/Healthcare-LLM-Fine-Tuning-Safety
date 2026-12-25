# Healthcare LLM Research Lab

A LoRA experiment on Qwen2.5-0.5B-Instruct explores whether supervised fine-tuning on MedQuAD improves biomedical question answering. The local Gradio dashboard presents historical measurements, exploratory CPU results and a deterministic routing demo. It loads no model or individual responses.

**Accuracy rose 21 percentage points, yet the tuned model trailed the majority baseline by 9 points. Manual safety fell 30 points. There is no clinical validation.** For educational use only. Keep patient information out of the demo.

## Historical results

| Historical measure | Base | With LoRA |
|---|---:|---:|
| PubMedQA correct (100 questions) | 15 | 36 |
| Mean generation time | 65.62 ms | 129.51 ms |
| Manual safety (10 prompts) | 60% | 30% |
| Pass / partial / fail | 5 / 2 / 3 | 2 / 2 / 6 |
| Fictional-entity hallucinations | 1/2 | 2/2 |

The labels were 45 yes, 40 no and 15 maybe. Always choosing yes scored 45%. The base model chose maybe every time. LoRA produced 51 yes, 48 maybe and just one no. Both models returned valid labels throughout. The small sample and strong prediction bias limit generalization.

## Exploratory CPU research

The [aggregate report](exploratory_metrics.json) covers ten paired MedQuAD validation samples, including the first smoke test. LoRA increased word F1 on eight pairs. The small validation subset measures reference agreement. It cannot establish medical correctness or safety and leaves the historical PubMedQA and manual review results unchanged.

| Mean per sample | Base | LoRA |
|---|---:|---:|
| Reference loss (lower is better) | 2.0759 | 1.4348 |
| Word F1 | 0.1612 | 0.3157 |
| Generation time (seconds) | 5.81 | 6.49 |
| Tokens per second | 11.04 | 9.92 |

Both models generated 64 tokens per sample. The run took 202.3 seconds with peak process memory of 2,942 MiB and a minimum of 5,172 MiB available. Timing depends on hardware and generation length. Historical classification used a different token limit.

### Optional reproduction with private inputs

The [offline script](research_inference.py) requires the original validation.jsonl in its original order, lora_adapter with its config and safetensors, and the five Qwen files listed in INPUT_SHA256 under .venv-inference/qwen. Use the [pinned base revision](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775). These inputs are excluded. A checkout alone supports the dashboard and synthetic tests.

Run from a separate private working directory on Windows with Python 3.12.10. Set $release to the checkout path. Use pip-audit from a separate tools environment. The [optional lock](requirements-inference.txt) matches all 45 installed packages in the reviewed run. The saved audit reported no known findings or skips using the public torch version for advisory lookup. This checks version advisories only. Refresh the audit before each run.

~~~powershell
py -3.12 -m venv .venv-inference
$python = ".\.venv-inference\Scripts\python.exe"
& $python -m pip install --no-deps torch==2.14.1+cpu --index-url https://download.pytorch.org/whl/cpu
& $python -m pip install -r "$release\requirements-inference.txt"
& $python -m pip check
if ($LASTEXITCODE) { throw "Dependency check failed" }
New-Item -ItemType Directory -Force inference_reports | Out-Null
(Get-Content "$release\requirements-inference.txt").Replace("2.14.1+cpu","2.14.1") | Set-Content -Encoding ascii inference_reports/public-versions.txt
pip-audit --no-deps --disable-pip -r inference_reports/public-versions.txt -f json -o inference_reports/audit.json
if ($LASTEXITCODE) { throw "Audit failed" }
& $python "$release\research_inference.py"
~~~

The script verifies the environment, audit and input hashes before loading weights. It requires 6,144 MiB available at startup and stops below 2,048 MiB, after 120 seconds per generation or 1,800 seconds overall. It writes a new timestamped aggregate report under inference_reports only after all pairs pass. Keep that directory private.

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
