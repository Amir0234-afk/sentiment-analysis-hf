import argparse, os
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import evaluate, numpy as np, torch

def load_data(name: str):
    if name == 'imdb':
        ds = load_dataset('imdb')
        ds = ds.rename_column('text','sentence')
        return ds['test'], 'sentence'
    elif name == 'sst2':
        ds = load_dataset('glue','sst2')
        return ds['validation'], 'sentence'
    else:
        raise ValueError('Unknown dataset: ' + name)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--dataset', default='imdb', choices=['imdb','sst2'])
    ap.add_argument('--max_length', type=int, default=128)
    args = ap.parse_args()

    split, text_key = load_data(args.dataset)
    tok = AutoTokenizer.from_pretrained(args.model)
    mdl = AutoModelForSequenceClassification.from_pretrained(args.model).eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mdl.to(device)

    acc = evaluate.load('accuracy')
    f1  = evaluate.load('f1')

    all_preds = []; all_labels = []
    for batch in split.shuffle(seed=42).batch(64):
        enc = tok(batch[text_key], truncation=True, padding=True, max_length=args.max_length, return_tensors='pt').to(device)
        with torch.no_grad():
            logits = mdl(**enc).logits
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        labels = np.array(batch['label'])
        all_preds.extend(list(preds)); all_labels.extend(list(labels))

    metrics = {
        'accuracy': acc.compute(predictions=all_preds, references=all_labels)['accuracy'],
        'f1': f1.compute(predictions=all_preds, references=all_labels, average='macro')['f1']
    }
    print(metrics)

if __name__ == '__main__':
    main()
