# Dataset preparation

The project brief identifies **CNN/DailyMail** (news articles paired with human-written highlights) for training/evaluation and DSA03 lecture notes with teacher-written summaries for local testing. Dataset files are not bundled because the source dataset is large and has its own access/licensing terms.

## Evaluation CSV

Prepare a CSV named `cnn_dailymail_sample.csv` with these columns:

- `article`: source article text
- `highlights`: human-written reference summary

Run `python evaluate_dataset.py --csv data/references/cnn_dailymail_sample.csv --limit 20` to compare Lead-3, TF-IDF and TextRank. Add `--bart` to include BART. Results are saved to `reports/rouge_results.json`.

## Fine-tuning CSV

Prepare `data/lecture_pairs.csv` with columns:

- `text`: lecture-note section
- `summary`: teacher-written summary for that section

Use only material you are permitted to use. For a classroom experiment, create reference summaries for at least 20 DSA03 sections as specified in the project brief.
