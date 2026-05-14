"""
EduGen — AI Quiz Question Generator
A simple web app that generates a question given a paragraph and answer.
"""

import gradio as gr
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import os

# Configuration
HF_MODEL_REPO = "MahaKhalid28/edugen-t5-qg"

# Load model
print("Loading T5 tokenizer...")
tokenizer = T5Tokenizer.from_pretrained("t5-small")

print("Loading fine-tuned T5 model...")
model = T5ForConditionalGeneration.from_pretrained(HF_MODEL_REPO)
model.eval()

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)
print(f"Model loaded on: {device}")


def generate_question(paragraph, answer):
    """Generate a question given paragraph and answer."""

    if not paragraph or not answer:
        return "⚠️ Please provide both a paragraph and an answer."

    if len(paragraph.strip()) < 30:
        return "⚠️ Paragraph too short. Please provide a longer passage."

    if answer.strip() not in paragraph:
        return "⚠️ The answer should be a text span from the paragraph."

    # Format input as during training
    input_text = f"answer: {answer} context: {paragraph}"

    # Tokenize
    input_ids = tokenizer(
        input_text, return_tensors="pt", truncation=True, max_length=512
    ).input_ids.to(device)

    # Generate
    with torch.no_grad():
        output_ids = model.generate(
            input_ids, max_length=64, num_beams=4, early_stopping=True
        )

    question = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return question


# Example inputs
EXAMPLES = [
    [
        "Albert Einstein was born on 14 March 1879 in Ulm, Germany. He developed the theory of relativity, one of the two pillars of modern physics.",
        "14 March 1879",
    ],
    [
        "Mount Everest is the highest mountain in the world, standing at 8,848 meters above sea level. It is located in the Himalayas on the border between Nepal and Tibet.",
        "8,848 meters",
    ],
    [
        "Pakistan was founded on 14 August 1947 by Muhammad Ali Jinnah. Islamabad is the capital, while Karachi is the largest city.",
        "Muhammad Ali Jinnah",
    ],
]


# Build interface
demo = gr.Interface(
    fn=generate_question,
    inputs=[
        gr.Textbox(
            label="Paragraph", placeholder="Paste a text passage here...", lines=6
        ),
        gr.Textbox(
            label="Answer (a text span from the paragraph)",
            placeholder="e.g., 14 March 1879",
        ),
    ],
    outputs=gr.Textbox(label="Generated Question"),
    title="🎓 EduGen — AI Quiz Question Generator",
    description="Generate quiz questions from any text passage using a fine-tuned T5 Transformer. Trained on SQuAD dataset (ROUGE-L: 0.476, BLEU: 21.33).",
    examples=EXAMPLES,
    theme=gr.themes.Soft(primary_hue="blue"),
)


if __name__ == "__main__":
    # Railway-specific: bind to PORT env variable
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
