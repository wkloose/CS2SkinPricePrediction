FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py model.pkl ./
COPY models/ ./models/
COPY src/ ./src/
COPY data/processed/cs2_market_features.csv ./data/processed/cs2_market_features.csv

EXPOSE 5000

CMD ["python", "app.py"]
