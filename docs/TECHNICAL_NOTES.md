# Technical notes

## Model loading
The app initializes each transformer token-classification model with five labels and loads the supplied plain state dictionary using `strict=True`. This intentionally fails loudly if the checkpoint and configured backbone do not match. It avoids silently continuing with randomly initialized or missing weights.

## Word alignment
The inference utility tokenizes whitespace-delimited words with `is_split_into_words=True`, then uses the tokenizer's `word_ids()` mapping to retain one prediction per original word (the first subtoken). This mirrors a common word-level BIO setup but does not prove it matches the original training alignment. Confirm the original preprocessing before treating live demo outputs as evaluation-equivalent.

## Metric interpretation
The transformer result files provide `micro avg`, `macro avg`, and per-entity rows. The BiLSTM file contains top-level metrics and a report; its top-level values differ from the report micro row. `src/metrics.py` selects the report micro row for all available systems.

## Fair comparison checklist
- Same raw test split and same document IDs.
- Same tokenization and word-to-subword label alignment.
- Same handling of special tokens, padding, truncation, and ignored labels.
- Exact span-level entity matching, not token-level matching.
- Report micro and macro averages and per-class support.
- Keep model selection on validation data; use test data once for final reporting.
