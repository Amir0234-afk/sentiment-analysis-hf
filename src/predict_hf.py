import argparse, os, sys, pandas as pd, json
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np

def load_model(model_dir):
    tok = AutoTokenizer.from_pretrained(model_dir)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_dir)
    mdl.eval()
    return tok, mdl

def predict_texts(tokenizer, model, texts, max_length=128, batch_size=64):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    preds = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc = tokenizer(batch, truncation=True, padding=True, max_length=max_length, return_tensors='pt').to(device)
        with torch.no_grad():
            out = model(**enc).logits
        p = torch.softmax(out, dim=-1)[:,1].detach().cpu().numpy()  # prob of positive
        preds.extend(p.tolist())
    return np.array(preds)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='Path to saved model dir')
    ap.add_argument('--input', default=None, help='CSV or JSONL with a "text" column. If omitted, read from stdin.')
    ap.add_argument('--out', default='results/preds.csv')
    ap.add_argument('--max_length', type=int, default=128)
    args = ap.parse_args()

    tok, mdl = load_model(args.model)

    if args.input:
        if args.input.lower().endswith('.jsonl'):
            df = pd.read_json(args.input, lines=True)
        else:
            df = pd.read_csv(args.input)
        texts = df['text'].astype(str).tolist()
    else:
        texts = [line.strip() for line in sys.stdin if line.strip()]
        df = pd.DataFrame({'text': texts})

    probs = predict_texts(tok, mdl, texts, max_length=args.max_length)
    df['prob_pos'] = probs
    df['pred_label'] = (df['prob_pos'] >= 0.5).astype(int)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f'Wrote {args.out} with {len(df)} rows.')

if __name__ == '__main__':
    main()
