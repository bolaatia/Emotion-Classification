# Emotion-Classification
An NLP project that classifies English text into six emotions: Sadness, Joy, Love, Anger, Fear, and Surprise using Transformer-based deep learning models.

## Live demo (real-time + front end)
Model (BERT, accuracy 93.20%, macro F1 0.887): PUT_DRIVE_LINK_HERE
Copy the files inside models/bert_base into app/model/

```
pip install -r app/requirements.txt
python app/app.py
```

For the API, put the model folder at models/bert_base/


## FastAPI backend
```
pip install -r requirements.txt
uvicorn api.app:app --reload
```
Open http://127.0.0.1:8000/docs

![API result](docs/api_result.png)

## Quantization (bert_base, CPU)
| Version | Size (MB) | Inference (ms) | Accuracy | Macro F1 |
|---|---|---|---|---|
| Original | 438.0 | 182.0 | 0.932 | 0.887 |
| Quantized (int8) | 181.5 | 80.1 | 0.934 | 0.894 |
