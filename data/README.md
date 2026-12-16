# TED and GD Data

Each UTF-8 JSONL file contains one record per line in source order.

## Questions

`question` and `options` preserve the English question and options. `answer_labels` lists the answer letters and `answer_texts` lists the corresponding options. `answer_raw` preserves the source answer field. `question_type` indicates single or multiple selection.

## Reference Texts

`text` preserves the supplied passage. TED entries also record the heading number in `text_keypoint_id`. GD entries have a separate `summary`. The source files provide no question-level evidence links.

Both file types include `id`, `dataset`, `source_id`, and `source_file`. The TED source filenames use the prefix `TD`. TED entries `7.1.1.2` and `7.1.1.3` are identical and both carry the heading `Key Point 7.1.2.1`. Both source records are retained.

## Guideline Sources

- TED: [2022 ATA/ETA Consensus Statement on Thyroid Eye Disease](https://doi.org/10.1530/ETJ-22-0189)
- GD: [2018 ETA Guideline for the Management of Graves' Hyperthyroidism](https://doi.org/10.1159/000490384)
