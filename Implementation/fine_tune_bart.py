"""Optional advanced extension: fine-tune BART on paired lecture-note summaries.

Prepare CSV columns `text` and `summary`, then run:
python fine_tune_bart.py --csv data/lecture_pairs.csv --output_dir models/notedigest-bart
This is optional and needs a GPU for practical training time.
"""
from __future__ import annotations
import argparse
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM,
                          DataCollatorForSeq2Seq, Seq2SeqTrainingArguments, Seq2SeqTrainer)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output_dir", default="models/notedigest-bart")
    parser.add_argument("--model", default="facebook/bart-large-cnn")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--batch_size", type=int, default=1)
    args = parser.parse_args()
    dataset = Dataset.from_csv(args.csv)
    required = {"text", "summary"}
    if not required.issubset(dataset.column_names):
        raise SystemExit("CSV must contain text and summary columns.")
    split = dataset.train_test_split(test_size=0.1, seed=42)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)

    def preprocess(batch):
        inputs = tokenizer(batch["text"], max_length=1024, truncation=True)
        labels = tokenizer(text_target=batch["summary"], max_length=180, truncation=True)
        inputs["labels"] = labels["input_ids"]
        return inputs

    tokenized = split.map(preprocess, batched=True, remove_columns=dataset.column_names)
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir, evaluation_strategy="epoch", save_strategy="epoch",
        learning_rate=2e-5, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size, weight_decay=0.01,
        num_train_epochs=args.epochs, predict_with_generate=True,
        logging_steps=25, save_total_limit=2, fp16=False, report_to="none")
    trainer = Seq2SeqTrainer(model=model, args=training_args,
        train_dataset=tokenized["train"], eval_dataset=tokenized["test"],
        tokenizer=tokenizer, data_collator=DataCollatorForSeq2Seq(tokenizer, model=model))
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Fine-tuned model saved to {args.output_dir}")

if __name__ == "__main__":
    main()
