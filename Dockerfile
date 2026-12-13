FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY knowledge ./knowledge
COPY start.sh .
RUN chmod +x start.sh
EXPOSE 8000
# Downloads the dataset and trains the models on first start, then serves the API
CMD ["./start.sh"]
