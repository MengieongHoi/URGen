# URGen: Uncertainty-guided Retrieval-augmented Generation for Guideline-Grounded Medical Question Answering

[Data](#data) · [Model Access](#model-access)

![URGen overview: multi-temperature retrieval, adaptive retrieval depth, answer aggregation, and uncertainty estimation](URGen_main_figure.png)

## Data

| Benchmark | Multiple-choice questions and answers | Guideline reference texts |
| --- | --- | --- |
| Thyroid Eye Disease (TED) | [101 questions](data/TED_questions.jsonl) | [35 entries](data/TED_texts.jsonl) |
| Graves’ Disease (GD) | [97 questions](data/GD_questions.jsonl) | [22 entries](data/GD_texts.jsonl) |

The files use UTF-8 JSONL. See the [data documentation](data/README.md) for fields, guideline sources, and notes on the original records.

## Model Access

URGen runs at inference time with frozen model weights. Get the backbones from their Hugging Face model cards.

| Backbone | Model card | Access |
| --- | --- | --- |
| Llama 3.1 8B Instruct | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | Sign in and complete the access form |
| Mistral 7B Instruct v0.3 | [mistralai/Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) | Direct download |
| Meditron 7B | [epfl-llm/meditron-7b](https://huggingface.co/epfl-llm/meditron-7b) | Sign in and accept the access conditions |
