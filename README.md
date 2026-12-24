# URGen: Uncertainty-guided Retrieval-augmented Generation for Guideline-Grounded Medical Question Answering

[Paper](https://aclanthology.org/2026.findings-emnlp.184/) · [Data](#data) · [Model Access](#model-access) · [Quick Start](#quick-start) · [Citation](#citation)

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

## Quick Start

Run URGen on TED and GD with [Llama 3.1 8B Instruct](configs/llama.json) on a CUDA GPU with BF16 support.

```bash
python -m pip install -r requirements.txt
python run.py --seed 0 --out runs/llama
```

Predictions and `metrics.json` are saved in `runs/llama/`.

## Citation

If you use URGen or the TED/GD benchmark data, please cite the [Findings of EMNLP 2026 paper](https://aclanthology.org/2026.findings-emnlp.184/).

```bibtex
@inproceedings{hoi-etal-2026-urgen,
  title     = {{URGen}: Uncertainty-guided Retrieval-augmented Generation for Guideline-Grounded Medical Question Answering},
  author    = {Hoi, Mengieong and Zhao, Chen and Lei, Chaoyu and Zhou, Huifang and Zheng, Zhedong},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year      = {2026},
  month     = oct,
  pages     = {3918--3936},
  publisher = {Association for Computational Linguistics},
  doi       = {10.18653/2026.findings-emnlp.184},
  url       = {https://aclanthology.org/2026.findings-emnlp.184/}
}
```
