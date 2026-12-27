FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    PORT=7860 \
    MALLOC_ARENA_MAX=2 \
    NEQSIM_JVM_MAX_HEAP=256m \
    NEQSIM_JVM_ARGS="-XX:+UseSerialGC -XX:+ExitOnOutOfMemoryError"

RUN apt-get update && apt-get install -y --no-install-recommends \
        openjdk-17-jre-headless \
        ca-certificates \
    && JAVA_BIN="$(readlink -f "$(command -v java)")" \
    && ln -sfn "$(dirname "$(dirname "$JAVA_BIN")")" /opt/java \
    && rm -rf /var/lib/apt/lists/*

ENV JAVA_HOME=/opt/java \
    PATH="/opt/java/bin:${PATH}"

RUN useradd -m -u 1000 user
ENV HOME=/home/user
WORKDIR /home/user/app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user .streamlit ./.streamlit
COPY --chown=user:user core ./core
COPY --chown=user:user app ./app
COPY --chown=user:user projects ./projects

RUN mkdir -p logs projects && chown -R user:user /home/user/app

USER user

RUN python -c "from core.fluids import get_jneqsim; j = get_jneqsim(); assert len(j.util.database.NeqSimDataBase.getComponentNames()) > 0"

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/_stcore/health', timeout=5)"

CMD ["sh", "-c", "exec streamlit run app/main.py --server.port=${PORT:-7860} --server.address=0.0.0.0 --server.headless=true --server.fileWatcherType=none --server.runOnSave=false"]
