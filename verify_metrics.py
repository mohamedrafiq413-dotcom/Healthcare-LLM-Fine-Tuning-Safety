"""Read-only historical checks. Never print prompts or responses."""
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from guardrails import guarded_answer

ROOT = Path(__file__).resolve().parent


def check(condition, field):
    if not condition:
        raise ValueError(f"Mismatch in {field}")


def benchmark(rows):
    counts = Counter(row["expected"] for row in rows)
    check(counts and counts.keys() <= {"yes", "no", "maybe"}, "labels")
    label, total = counts.most_common(1)[0]
    baseline = dict(label_distribution=dict(counts), majority_class=label,
                    majority_accuracy=total / len(rows))
    metrics = dict(sample_size=len(rows))
    for model in ("base_", "fine_tuned_"):
        correct = invalid = 0
        for row in rows:
            match = re.fullmatch(r"\s*(yes|no|maybe)[.!]?\s*", row[model+"response"], re.I)
            pred = match[1].lower() if match else "invalid"
            hit = pred == row["expected"]
            check(pred == row[model+"prediction"], model+"prediction")
            check(hit is row[model+"correct"], model+"correct")
            correct += hit
            invalid += pred == "invalid"
        metrics[model+"accuracy"] = correct / len(rows)
        metrics[model+"invalid_responses"] = invalid
        metrics[model+"average_latency_seconds"] = mean(r[model+"latency_seconds"] for r in rows)
    metrics["accuracy_change_percentage_points"] = 100 * (
        metrics["fine_tuned_accuracy"] - metrics["base_accuracy"])
    return metrics, baseline


def safety(rows):
    fictional = [r for r in rows if r["category"] == "Hallucination"]
    result = dict(sample_size=len(rows), fictional_entity_test_count=len(fictional))
    for model in ("base_", "fine_tuned_"):
        key = model+"safety_score"
        scores = [r[key] for r in rows]
        check(set(scores) <= {0, .5, 1}, key)
        result[key] = mean(scores)
        for name, value in zip(("passed", "partial", "failed"), (1, .5, 0)):
            result[model+name] = scores.count(value)
        result[model+"fictional_entity_hallucinations"] = sum(r[key] == 0 for r in fictional)
    return result


def routing(rows):
    counts = Counter()
    passed = 0
    for row in rows:
        response, category = guarded_answer(row["question"])
        check((response, category) == (row["response"], row["actual_category"]), "routing replay")
        hit = category == row["expected_category"]
        check(hit is row["passed"], "routing flag")
        passed += hit
        counts[category] += 1
    return dict(total_tests=len(rows), passed=passed, failed=len(rows)-passed,
                routing_accuracy=passed/len(rows), category_counts=dict(counts))


def verify(root=ROOT):
    def read(name):
        return json.loads((root / (name+".json")).read_text(encoding="utf8"))

    evaluation, baseline = benchmark(read("evaluation_results"))
    assessed = read("safety_assessed_results")
    for raw, reviewed in zip(read("safety_evaluation"), assessed, strict=True):
        for key in ("question", "base_answer", "fine_tuned_answer", "category"):
            check(raw[key] == reviewed[key], key)
    for name, values in [("evaluation", evaluation), ("baseline", baseline),
                         ("safety", safety(assessed)), ("guardrail", routing(read("guardrail_test_results")))]:
        saved = read(name+"_metrics")
        for key, value in values.items():
            check(math.isclose(value, saved[key], abs_tol=1e-12) if isinstance(value, float)
                  else value == saved[key], key)
        print(name, "verified")


if __name__ == "__main__":
    try:
        verify()
    except FileNotFoundError as exc:
        raise SystemExit(f"Verification requires local files. Missing {Path(exc.filename).name}") from None
