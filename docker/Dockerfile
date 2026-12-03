FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV AEGIS_EXECUTION_MODE=simulation
EXPOSE 8000
CMD ["python", "-m", "gateway.main"]
