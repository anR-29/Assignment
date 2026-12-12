# Spoken Grammar Scoring

## Setup
```bash
pip install torch transformers numpy pandas av
```
Extract the dataset zip to `data/dataset/`.

## Train
```bash
python train.py --data_dir data/dataset --metadata data/dataset/csvs/train.csv --audio_dir data/dataset/audios/train --epochs 3 --num_workers 2 --out_dir runs/exp
```

## Test
```bash
python test.py --ckpt runs/exp/best.pt --split val --out preds.csv
```

## AI session
Link: https://chatgpt.com/share/6b1cd5ff-5a50-83ee-98ce-c22f56b10a56

Export: [`assesment_chat.json`](assesment_chat.json)
