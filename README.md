# GPT-2 Fine-Tuned Mental Health Support Chatbot

A GPT-2 language model fine-tuned on real counseling conversations to generate supportive, context-aware responses in a mental health support setting.

> **Note:** This is an educational/research project exploring LLM fine-tuning techniques. It is not a clinical tool and is not intended to replace professional mental health support.

## Overview

This project fine-tunes GPT-2 (124M parameters) on a dataset of real counseling conversations to explore how small, accessible language models can be adapted for supportive dialogue generation. The focus is on the full fine-tuning pipeline: data preparation, tokenization, training, and evaluation — not on producing a production-ready clinical assistant.

## Dataset

- **Source:** 3,512 real counseling conversation pairs
- **Split:** 3,160 training / 352 validation
- **Sequence length:** 512 tokens
- **Preprocessing:** Custom tokenization and data-collation pipeline built to handle conversational turn structure

## Training

- **Base model:** GPT-2 (124M parameters), Hugging Face Transformers
- **Hardware:** Tesla T4 GPU (Google Colab)
- **Epochs:** 3
- **Training time:** ~28 minutes

### Results

| Metric | Before | After |
|---|---|---|
| Training loss | 2.30 | 1.98 |
| Validation loss | 2.29 | 2.17 |

Output quality was further evaluated qualitatively through generation testing on unseen counseling prompts, checking for coherence and appropriateness of generated responses.

## Tech Stack

`Python` `Hugging Face Transformers` `PyTorch` `Google Colab (Tesla T4)`

## Repository Structure

```
├── mental.ipynb          # Main notebook: data prep, tokenization, training, evaluation
├── data/                 # (add) Dataset files or loading scripts
├── README.md
```

## How to Run

```bash
# Clone the repository
git clone https://github.com/Aashi0105/GPT-2-fine-tuned-mental-health-chatbot.git
cd GPT-2-fine-tuned-mental-health-chatbot

# Install dependencies
pip install transformers torch datasets

# Open and run the notebook
jupyter notebook mental.ipynb
```

## Key Learnings

- Building a custom tokenization and data-collation pipeline for conversational data
- Managing training loss/validation loss tracking to monitor overfitting across epochs
- Practical constraints of fine-tuning within limited GPU time (single T4, ~28 min budget)

## Limitations & Future Work

- Small base model (124M params) limits response depth and nuance compared to larger LLMs
- No safety/moderation layer — a production version would need crisis-detection and escalation logic
- Evaluation was primarily loss-based and qualitative; a rigorous eval framework (human ratings, safety benchmarks) would be a next step
- Could be extended with RLHF or DPO for better alignment with supportive-response guidelines
