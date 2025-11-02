import argparse, os, numpy as np
from dataclasses import dataclass
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, DataCollatorWithPadding, Trainer, TrainingArguments
import evaluate
import numpy as np
import random
import torch

def set_seeds(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def load_data(name: str, data_dir: str | None):
    if name == 'imdb':
        ds = load_dataset('imdb')
        # make a small validation split out of train for early stopping
        ds = ds.rename_column('text','sentence')
        ds = ds.train_test_split(test_size=0.1, seed=42)
        train = ds['train']; val = ds['test']; test = load_dataset('imdb')['test']
        return {'train': train, 'validation': val, 'test': test}, 'sentence'
    elif name == 'sst2' or name == 'sst-2':
        ds = load_dataset('glue','sst2')
        return ds, 'sentence'
    elif name == 'custom':
        if not data_dir: raise ValueError('For custom dataset, provide --data_dir with train.csv and valid.csv')
        import pandas as pd
        from datasets import Dataset
        train_df = pd.read_csv(os.path.join(data_dir,'train.csv'))
        valid_df = pd.read_csv(os.path.join(data_dir,'valid.csv'))
        test_df  = pd.read_csv(os.path.join(data_dir,'test.csv')) if os.path.exists(os.path.join(data_dir,'test.csv')) else None
        out = {'train': Dataset.from_pandas(train_df), 'validation': Dataset.from_pandas(valid_df)}
        if test_df is not None: out['test'] = Dataset.from_pandas(test_df)
        return out, 'text'
    else:
        raise ValueError('Unknown dataset: ' + name)

def tokenize_function(examples, tokenizer, text_key, max_length):
    return tokenizer(examples[text_key], truncation=True, max_length=max_length)

def compute_metrics(eval_pred):
    accuracy = evaluate.load('accuracy')
    f1 = evaluate.load('f1')
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        'accuracy': accuracy.compute(predictions=preds, references=labels)['accuracy'],
        'f1': f1.compute(predictions=preds, references=labels, average='macro')['f1']
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='imdb', choices=['imdb','sst2','custom'])
    ap.add_argument('--data_dir', default=None, help='For custom dataset: folder with train.csv, valid.csv, optional test.csv')
    ap.add_argument('--model_name', default='bert-base-uncased')
    ap.add_argument('--outdir', default='models')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--max_length', type=int, default=128)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    set_seeds(args.seed)
    ds, text_key = load_data(args.dataset, args.data_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    def tok_fn(batch): return tokenize_function(batch, tokenizer, text_key, args.max_length)
    ds = ds.map(tok_fn, batched=True)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    num_labels = 2
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=num_labels)

    training_args = TrainingArguments(
        output_dir=args.outdir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='f1',
        greater_is_better=True,
        logging_steps=50,
        report_to='none',
        fp16=torch.cuda.is_available()
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds['train'],
        eval_dataset=ds['validation'],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    trainer.train()
    best_dir = os.path.join(args.outdir, 'best')
    os.makedirs(best_dir, exist_ok=True)
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)

    # Evaluate on validation
    metrics = trainer.evaluate()
    with open(os.path.join(args.outdir, 'metrics.json'),'w') as f:
        import json; json.dump(metrics, f, indent=2)
    print('Saved best model to', best_dir)

if __name__ == '__main__':
    main()
