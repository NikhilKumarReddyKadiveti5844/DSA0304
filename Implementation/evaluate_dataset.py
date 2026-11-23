"""Compare extractive baselines with BART on a local CNN/DailyMail-style CSV.

CSV must contain columns: article, highlights. Run:
python evaluate_dataset.py --csv data/references/cnn_dailymail_sample.csv --limit 20
"""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
from statistics import mean
from notedigest.extractive import lead3_summary, tfidf_summary, textrank_summary
from notedigest.abstractive import bart_summary
from notedigest.evaluation import calculate_rouge


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="CSV with article and highlights columns")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--bart", action="store_true", help="Also run pretrained BART (downloads model on first use)")
    parser.add_argument("--output", default="reports/rouge_results.json")
    args = parser.parse_args()
    rows = []
    with open(args.csv, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("article", "").strip() and row.get("highlights", "").strip():
                rows.append(row)
            if len(rows) >= args.limit: break
    if not rows:
        raise SystemExit("No usable rows. CSV must include non-empty article and highlights columns.")
    methods = {"Lead-3": lead3_summary, "TF-IDF": tfidf_summary, "TextRank": textrank_summary}
    if args.bart:
        methods["BART"] = bart_summary
    totals = {name: {"rouge1": [], "rouge2": [], "rougeL": []} for name in methods}
    for index, row in enumerate(rows, 1):
        print(f"Evaluating sample {index}/{len(rows)}")
        for name, function in methods.items():
            prediction = function(row["article"], 4)
            scores = calculate_rouge(prediction, row["highlights"])
            for metric, score in scores.items(): totals[name][metric].append(score)
    result = {name: {metric: round(mean(values), 4) for metric, values in metrics.items()}
              for name, metrics in totals.items()}
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"samples": len(rows), "scores": result}, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2)); print(f"Saved: {output}")

if __name__ == "__main__":
    main()
