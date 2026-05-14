# EduGen — AI Quiz Question Generator

A web application that generates quiz questions from text passages using a fine-tuned T5 Transformer.

## About

- **Model**: T5-small fine-tuned on SQuAD dataset
- **Training**: 70,000+ examples, 3 epochs
- **Metrics**: ROUGE-L: 0.476 | BLEU: 21.33

## How to Use

1. Paste a text passage
2. Enter an answer (text span from the passage)
3. Get a generated question

## Tech Stack

- PyTorch + HuggingFace Transformers
- Gradio UI
- Deployed on Railway.app

Built as part of NLP Semester Project.