# The review workspace as one container: the Python package, the UI it
# serves, and the protocol templates. No model runs inside it; the
# evaluators reach whatever OpenAI-compatible endpoint KHERAD_LLM_BASE_URL
# names, which for a local Ollama is the host machine (see compose.yaml).
#
# The usual way to run it is compose, which does all of the below:
#
#   KHERAD_UID=$(id -u) KHERAD_GID=$(id -g) docker compose up -d --build
#   docker compose logs workspace
#
# By hand, on any platform (omit --env-file if there is no .env):
#
#   docker build -t kherad-workspace .
#   docker run --rm -p 127.0.0.1:8080:8080 -v "$PWD/data:/data" \
#       --user "$(id -u):$(id -g)" \
#       --add-host host.docker.internal:host-gateway --env-file .env \
#       -e KHERAD_HOST=0.0.0.0 \
#       kherad-workspace
#
# Each flag is there for a failure it prevents:
#   -p 127.0.0.1:8080:8080   without it nothing on the host reaches the server;
#                            with a bare -p 8080:8080 the whole network does.
#   -e KHERAD_HOST=0.0.0.0   the server binds 127.0.0.1 unless told, and a
#                            published port cannot reach a container's loopback:
#                            the container runs, and the browser gets no answer.
#   -v "$PWD/data:/data"     reviews live under /data/reviews and vanish with
#                            the container otherwise.
#   --user                   the files under ./data stay yours.
#   --add-host               gives the host a name on Linux; Docker Desktop has
#                            it already. The entrypoint rewrites a 127.0.0.1
#                            model address from .env to that name.
#
# The entrypoint (docker/entrypoint.sh) prints what it found before the link:
# which review, which model, and `kherad doctor`'s account of whether that
# model's server answers and has the model.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    KHERAD_UI_DIR=/app/ui \
    KHERAD_DATA_DIR=/data/reviews \
    HOME=/tmp

WORKDIR /app

# The package first, so a change to the UI or an example does not reinstall
# the dependencies.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# The second command is the check: an image whose command does not start
# should fail here, at build, not at `up`.
RUN pip install . && kherad --help > /dev/null

# The UI is served from this directory, not from the package (KHERAD_UI_DIR
# above); the examples hold the protocol templates the entrypoint can start
# a first review from.
COPY ui ./ui
COPY examples ./examples
COPY docker/entrypoint.sh /usr/local/bin/kherad-entrypoint
# A checkout made on Windows with autocrlf has CRLF line endings, and a script
# whose first line ends in a carriage return fails to start with "no such file
# or directory". .gitattributes prevents it; this repairs a clone that
# predates it.
RUN sed -i 's/\r$//' /usr/local/bin/kherad-entrypoint \
    && chmod +x /usr/local/bin/kherad-entrypoint \
    && useradd --uid 1000 --user-group --no-create-home kherad \
    && mkdir -p /data/reviews && chown -R kherad:kherad /data

USER kherad
EXPOSE 8080
VOLUME ["/data"]

# Healthy means the server answers; without a session the root page is a 401,
# which is an answer. Only a 5xx or no reply at all counts as unhealthy.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import http.client,os,sys; c=http.client.HTTPConnection('127.0.0.1',int(os.environ.get('PORT','8080')),timeout=4); c.request('GET','/'); sys.exit(0 if c.getresponse().status < 500 else 1)"

ENTRYPOINT ["kherad-entrypoint"]
