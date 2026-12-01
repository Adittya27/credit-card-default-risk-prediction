FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY src/ src/
COPY .streamlit/ .streamlit/
COPY reports/ reports/

COPY models/model.pkl models/model.pkl
COPY models/selected_features.pkl models/selected_features.pkl
COPY models/reference_data.csv models/reference_data.csv

RUN mkdir -p logs reports

EXPOSE 8501

CMD ["sh", "-c", "python -m streamlit run app/app.py --server.address=0.0.0.0 --server.port=${PORT:-8501}"]