FROM python:3.11.2-alpine3.17
WORKDIR /app/
COPY . .
RUN pip install -r requirements.txt
EXPOSE 8501
CMD [ "streamlit", "run", "app.py", "--server.port", "8080"]