FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY bank_loan_copilot_python ./bank_loan_copilot_python
COPY README.md .

EXPOSE 8000

CMD ["uvicorn", "bank_loan_copilot_python.main:app", "--host", "0.0.0.0", "--port", "8000"]
