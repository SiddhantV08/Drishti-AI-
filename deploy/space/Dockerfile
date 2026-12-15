# Hugging Face Space (Docker SDK): the API and the built UI as one service.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /app

COPY --chown=user backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY --chown=user . .

# Weights are not in git: fetch them from the GitHub release and check each
# against the hash recorded beside it.
ARG RELEASE=https://github.com/SiddhantV08/Drishti-AI-/releases/download/models-v2
RUN mkdir -p matlab/models && cd matlab/models \
    && while read -r sum name; do \
         curl -fsSL -o "$name" "$RELEASE/$name" && echo "$sum  $name" | sha256sum -c - ; \
       done < /app/deploy/space/weights.sha256 \
    && chown -R user /app

USER user
# The guideline library is rebuilt from Europe PMC, as in local setup.
RUN python scripts/build_rag_library.py

ENV DRISHTI_STATIC=/app/frontend-dist \
    DRISHTI_SAMPLES=/app/samples \
    PYTHONPATH=/app/backend
WORKDIR /app/backend
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
