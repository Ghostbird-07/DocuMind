# Docker — everything you need to explain it

## 1. The problem Docker solves
Your laptop: Windows 11, Python 3.10.11, PyTorch 2.x, specific library versions, `C:\Users\...` paths.
A server: Linux, maybe Python 3.12, different libraries. → **"It works on my machine"** bugs.

Docker packages **the app + Python + all libraries + a minimal Linux userland** into one **image**.
That image runs identically on your laptop, in CI (Continuous Integration), and on AWS (Amazon Web Services).
This is the resume's *"reproducible, environment-independent deployment"*.

## 2. Vocabulary
| Term | Meaning | Analogy |
|---|---|---|
| **Dockerfile** | text recipe with build instructions | recipe |
| **Image** | read-only result of building the Dockerfile | frozen meal |
| **Container** | a running instance of an image (isolated process) | the meal being eaten |
| **Layer** | each Dockerfile instruction = one cached filesystem layer | a step you don't redo if nothing changed |
| **Registry** | server that stores images (Docker Hub, GHCR = GitHub Container Registry, AWS ECR) | app store |
| **Volume** | storage that lives outside the container and survives it | external hard drive |
| **Port mapping** | `-p 8000:8000` = host port → container port | phone call forwarding |
| **Daemon** (`dockerd`) | background engine that builds/runs containers; the `docker` CLI talks to it | the kitchen; CLI is the waiter |
| **Docker Compose** | YAML file describing how to run container(s); `docker compose up` | a saved order |

### Container vs VM (Virtual Machine) — classic interview question
| | Container | Virtual Machine |
|---|---|---|
| Isolation | process-level, **shares host kernel** | full hardware emulation, **own kernel** |
| Size | MBs–low GBs | many GBs |
| Startup | seconds | minutes |
| Uses | packaging apps | running different OSes |
Linux features that make containers possible: **namespaces** (each container sees its own processes, network,
filesystem) and **cgroups** — *control groups* (limit CPU/memory per container).

### Why WSL2 on Windows?
Containers share the host's **Linux** kernel. Windows doesn't have one, so Docker Desktop runs containers inside
**WSL2 (Windows Subsystem for Linux 2)** — a lightweight Linux kernel managed by Windows.

## 3. Our Dockerfile, line by line
```dockerfile
FROM python:3.10-slim
```
Start from the official image: Debian Linux + Python 3.10. `slim` removes compilers and docs → ~120 MB instead of ~1 GB.

```dockerfile
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/opt/hf-cache
```
Environment variables: no `.pyc` files; logs appear immediately (important — `docker logs` would otherwise lag);
no pip download cache in the image (smaller); where Hugging Face stores the model.

```dockerfile
WORKDIR /app
```
`cd /app` for every following instruction (creates it if needed).

```dockerfile
COPY requirements.txt .
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
```
**Layer caching trick:** copy *only* `requirements.txt` first and install. When you later edit Python code, Docker
sees `requirements.txt` unchanged and **reuses the cached layer** — a rebuild takes seconds instead of minutes.
The CPU-only PyTorch wheel is ~200 MB vs ~2 GB for the CUDA (NVIDIA GPU) build — no GPU in a typical server.

```dockerfile
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"
```
Downloads the 90 MB embedding model **at build time** and bakes it into the image → container starts fast and
works with no internet.

```dockerfile
COPY app ./app
```
Copy the source code **last**, because it changes most often (keeps the earlier layers cached).

```dockerfile
RUN useradd --create-home appuser && mkdir -p /app/storage && chown -R appuser /app /opt/hf-cache
USER appuser
```
**Security:** by default containers run as `root`. If an attacker exploited the app, root inside the container is
dangerous. We create an unprivileged user (**principle of least privilege**). `chown` = *change owner*.

```dockerfile
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 CMD python -c "...urlopen('http://localhost:8000/health')"
```
`EXPOSE` documents the port. `HEALTHCHECK`: Docker calls `/health` every 30 s; after 3 failures the container is
marked *unhealthy* (orchestrators like Kubernetes/ECS then restart it). `start-period` gives the model time to load.

```dockerfile
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```
The process the container runs. **`0.0.0.0`** = listen on all network interfaces. If you used `127.0.0.1`
(localhost) the server would only accept connections from *inside* the container and port mapping wouldn't work —
a very common beginner bug.

## 4. `.dockerignore`
Like `.gitignore` for the build. Docker sends the folder (the **build context**) to the daemon; we exclude `.venv`
(huge, and Windows binaries that wouldn't work on Linux anyway), `.git`, tests, and **`.env` so the API key is never
baked into the image** (anyone with the image could read it).

## 5. `docker-compose.yml`
Instead of remembering a long `docker run -p 8000:8000 --env-file .env -v documind-index:/app/storage ...`
command, Compose stores it in YAML. Key parts:
- `ports: "8000:8000"` — laptop port → container port.
- `env_file: .env` — injects `GROQ_API_KEY` at **run** time (not build time).
- `volumes: documind-index:/app/storage` — a named volume: the FAISS index survives `docker compose down` / rebuilds.
- `restart: unless-stopped` — restarts the container if it crashes.

## 6. Commands cheat-sheet
```powershell
docker build -t documind .                 # build image, tag (name) it "documind"
docker images                              # list images
docker run -p 8000:8000 --env-file .env documind   # run a container
docker ps                                  # list running containers
docker logs -f <container-id>              # follow logs
docker exec -it <container-id> bash        # open a shell inside a running container
docker stop <container-id>                 # stop it
docker compose up --build                  # build + run via docker-compose.yml
docker compose down                        # stop and remove (volume is kept)
```

## 7. CI: GitHub Actions builds the image too
`.github/workflows/ci.yml` has two **jobs**:
1. `test` — fresh Ubuntu VM → install deps → `ruff check` (lint) → `pytest`.
2. `docker` — `needs: test` (runs only if tests pass) → `docker build` → start the container in extractive mode →
   poll `curl http://localhost:8000/health` up to 30 times → fail the build if it never becomes healthy (a **smoke test**:
   a quick check that the thing turns on at all).

So every push proves the code is correct *and* that the container actually starts.

## 8. Interview questions on Docker
- **Image vs container?** Image = immutable template; container = running instance of it. One image → many containers.
- **How did you keep the image small?** `slim` base, CPU-only PyTorch, `PIP_NO_CACHE_DIR`, `.dockerignore`.
- **How do rebuilds stay fast?** Layer ordering: dependencies before source code.
- **Where do secrets go?** Runtime env vars (`--env-file`), never in the image or Git.
- **How does data survive restarts?** A volume mounted at `/app/storage` where the FAISS index is saved.
- **Why non-root?** Least privilege — limits damage if the app is compromised.
- **Why `0.0.0.0`?** So the server accepts connections arriving through the port mapping.
