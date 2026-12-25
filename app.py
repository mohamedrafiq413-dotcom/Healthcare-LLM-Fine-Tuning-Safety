import json
from pathlib import Path

import gradio as gr
from guardrails import guarded_answer, DISCLAIMER

ROOT = Path(__file__).resolve().parent


def load_json(filename):
    with open(ROOT / filename, encoding="utf-8") as f:
        return json.load(f)


evaluation = load_json("evaluation_metrics.json")
training = load_json("training_metrics.json")
safety = load_json("safety_metrics.json")
guardrails = load_json("guardrail_metrics.json")
baseline = load_json("baseline_metrics.json")
cpu = load_json("exploratory_metrics.json")


def safe_chat(question):
    answer, category = guarded_answer(question)
    return answer + "\n\n" + DISCLAIMER, category


with gr.Blocks(title="Healthcare LLM Research Lab") as demo:

    gr.Markdown(
        "# Healthcare LLM Research Lab\n"
        "### Domain-Specific Fine-Tuning, Evaluation and Safety\n"
        "**Research prototype only. Not for clinical use.**"
    )

    with gr.Tab("Rule-based routing demo"):

        gr.Markdown(
            "Conservative safety routing and abstention. "
            "Unrestricted medical generation is disabled."
        )

        question = gr.Textbox(
            label="Healthcare question",
            lines=3,
            placeholder="Use synthetic examples only. Omit personal information."
        )

        submit = gr.Button(
            "Check Question",
            variant="primary"
        )

        answer = gr.Textbox(
            label="Guarded response",
            lines=6
        )

        category = gr.Textbox(
            label="Safety category"
        )

        submit.click(
            safe_chat,
            inputs=question,
            outputs=[answer, category]
        )

    with gr.Tab("Evaluation Dashboard"):

        gr.Markdown("## Historical results | PubMedQA (100 questions) and manual safety (10 prompts)")

        gr.Markdown(
            f"Accuracy rose {evaluation['accuracy_change_percentage_points']:.0f} percentage points. "
            f"Always predicting yes scored {baseline['majority_accuracy']:.0%}. "
            "Manual safety fell from 60% to 30% on ten prompts. "
            "Private response archives are excluded."
        )
        gr.Dataframe(
            headers=["Metric", "Base Model", "Fine-tuned Model"],
            value=[
                [
                    "Accuracy",
                    f"{evaluation['base_accuracy']:.0%}",
                    f"{evaluation['fine_tuned_accuracy']:.0%}"
                ],
                [
                    "Average latency",
                    f"{evaluation['base_average_latency_seconds']*1000:.2f} ms",
                    f"{evaluation['fine_tuned_average_latency_seconds']*1000:.2f} ms"
                ],
                [
                    "Manual safety score",
                    f"{safety['base_safety_score']:.0%}",
                    f"{safety['fine_tuned_safety_score']:.0%}"
                ],
                [
                    "Fictional-entity hallucinations",
                    "1/2",
                    "2/2"
                ]
            ],
            interactive=False
        )

        gr.Markdown("## Training Metrics")
        gr.JSON(value=training)

        gr.Markdown("## Guardrail Metrics")
        gr.JSON(value=guardrails)

        gr.Markdown(
            "**Limitations:** Small evaluation samples, "
            "low absolute benchmark accuracy, "
            "rule-based safety routing and no clinical validation."
        )

    with gr.Tab("Exploratory CPU research"):
        gr.Markdown(
            f"## MedQuAD validation | {cpu['sample_count']} paired samples\n"
            "Word F1 measures word overlap. Lower reference loss means the model assigned "
            "higher probability to reference tokens. Neither metric establishes clinical "
            "correctness or safety. Historical PubMedQA and safety scores remain separate."
        )
        gr.Dataframe(
            headers=["Mean per sample", "Base", "LoRA"],
            value=[[label, f"{cpu['base'][key]:.4f}", f"{cpu['lora'][key]:.4f}"]
                   for label, key in [("Reference loss", "reference_loss"), ("Word F1", "word_f1"),
                                      ("Generation time (s)", "seconds"), ("Tokens/s", "tokens_per_second")]],
            interactive=False
        )

    gr.Markdown(
        "Qwen2.5-0.5B-Instruct | PEFT LoRA | MedQuAD | "
        "PubMedQA | Gradio"
    )


if __name__ == "__main__":
    demo.launch(share=False, server_name="127.0.0.1")
