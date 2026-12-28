# API usage

## Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "where is my card"}'
```

```json
{
  "label": 11,
  "confidence": 0.8325,
  "label_name": "card_arrival",
  "prediction_id": "a1b2c3d4e5f6...",
  "latency_ms": 7.98,
  "low_confidence": false,
  "message": null,
  "alternatives": [
    {"label_name": "card_arrival", "confidence": 0.8325},
    {"label_name": "order_physical_card", "confidence": 0.035},
    {"label_name": "card_delivery_estimate", "confidence": 0.0226}
  ]
}
```

## Batch Prediction

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["How do I top up?", "My transfer failed", "What are the fees?"]}'
```

## Model Info

```bash
curl http://localhost:8000/model/info
```

## Health Check

```bash
curl http://localhost:8000/model/health
```

Answers 200 when the model can classify and 503 when it cannot, so a monitor can tell them apart. `/health` only says the API is up.

## Which words mattered

```bash
curl -X POST http://localhost:8000/predict/explain \
  -H "Content-Type: application/json" \
  -d '{"text": "where is my card"}'
```

Drops one word at a time (the first 40) and reports how much confidence the predicted intent loses without it.

## Submit Feedback

Use the `prediction_id` from a `/predict` reply: an ID the API never gave out is refused.

```bash
curl -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d '{"prediction_id": "PASTE_AN_ID_FROM_PREDICT", "correct_label": 11}'
```

## Admin

Off until `ADMIN_PASSWORD` is set (in your shell for Docker Compose, or in `.env`). The user name is `admin`, and five tries a minute are allowed.

```bash
curl -X POST http://localhost:8000/admin/token \
  -H "Content-Type: application/json" \
  -d '{"username": "admin", "password": "your password"}'
```

`GET /admin/audit` with that token as a `Bearer` header lists up to 500 recent entries.
