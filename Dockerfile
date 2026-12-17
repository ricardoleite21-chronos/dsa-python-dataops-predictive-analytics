FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd --create-home --uid 10001 analyst
COPY --chown=analyst:analyst app.py .
COPY --chown=analyst:analyst dataops dataops
COPY --chown=analyst:analyst sql sql
COPY --chown=analyst:analyst examples/run examples/run
COPY --chown=analyst:analyst .streamlit .streamlit
USER analyst
EXPOSE 8501
CMD ["streamlit","run","app.py","--server.address=0.0.0.0","--server.port=8501"]
