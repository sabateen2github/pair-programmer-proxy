# Standard Operating Procedure (SOP): AI Pair Programmer Proxy

## 1. System Overview
This system is a localized, intelligent AI proxy built with **FastAPI** and **LiteLLM**. It sits between your terminal/editor and the **DeepInfra API**, providing the following features automatically:
*   **Intelligent Routing:** Classifies requests as "simple" or "complex" and routes them to `Meta-Llama-3.1-8B-Instruct` or `Llama-3.3-70B-Instruct`.
*   **Semantic Caching (FAISS):** Instantly answers repeated queries (>= 0.9 similarity) without calling DeepInfra, saving time and money.
*   **Long-Term Context (FAISS):** Overflows large conversation histories into a local vector database, retrieving only the most relevant chunks to fit within token budgets.
*   **Persistent Sessions:** Saves all chat history and vectors to disk (`/tmp/ai_pair_sessions/`).

---

## 2. Environment Setup (How it was built)
*If you ever need to recreate this environment on a new machine, follow these steps.*

**1. Create the Directory & Virtual Environment**
```bash
mkdir -p ~/pair-programmer-proxy && cd ~/pair-programmer-proxy
uv venv
source .venv/bin/activate
```

**2. Install Dependencies**
```bash
uv pip install fastapi uvicorn "litellm[proxy]" faiss-cpu numpy tiktoken aiohttp python-dotenv
```

**3. Configure Environment Variables**
Create a `.env` file in `~/pair-programmer-proxy`:
```env
DEEPINFRA_API_KEY=your_actual_api_key_here
```

**4. Core Files**
The system relies on three main Python files located in `~/pair-programmer-proxy`:
*   `litellm_config.yaml`: The dummy LiteLLM config hook.
*   `litellm_custom_router.py`: Contains the logic for the Semantic Cache, Token Chunking, Context Retrieval, and Model Classification.
*   `server.py`: The FastAPI web server that intercepts requests and applies the router logic.

---

## 3. How to Start the Proxy
To run the proxy so it is available to all terminal sessions, you should run it in the background using `nohup` (so it doesn't die when you close your current terminal) or inside a multiplexer like `tmux`.

**Option A: Background Process (Recommended)**
```bash
cd ~/pair-programmer-proxy
source .venv/bin/activate
export $(cat .env | xargs)
nohup python server.py > proxy.log 2>&1 &
```
*The server will now listen on `http://0.0.0.0:8000`. You can view live logs by running `tail -f ~/pair-programmer-proxy/proxy.log`.*

**Option B: Interactive/Debug Mode**
```bash
cd ~/pair-programmer-proxy
source .venv/bin/activate
export $(cat .env | xargs)
python server.py
```
*(Press `CTRL+C` to stop).*

---

## 4. How to Stop the Proxy
If the proxy is running in the background, you can shut it down by killing the process occupying port 8000:

```bash
kill -9 $(lsof -t -i:8000)
```
*If it complains about permissions, use `sudo kill -9 $(sudo lsof -t -i:8000)`.*

---

## 5. How to Use Across Multiple Terminal Sessions
Because the proxy binds to `0.0.0.0:8000`, **any terminal session, AI CLI tool, or IDE on this machine** can utilize it simultaneously. 

### For AI CLI Tools (like Aider, OpenHands, Cline)
Set your environment variables in your `~/.bashrc` or `~/.zshrc` to point tools to your local proxy instead of directly to OpenAI/DeepInfra:
```bash
export OPENAI_API_BASE="http://localhost:8000/v1"
export OPENAI_API_KEY="dummy-key-not-needed"
```
*(The proxy already has your DeepInfra key securely loaded, so clients can pass anything for the API key).*

### For Direct cURL Usage
You can ping it from any terminal tab using `curl`. 
*Note: To share memory/context between two different terminal tabs, pass the exact same `session_id` inside the `metadata` object.*

**Terminal 1:**
```bash
curl -s -X POST "http://localhost:8000/v1/chat/completions" \
-H "Content-Type: application/json" \
-d '{
  "model": "auto-router",
  "messages": [{"role": "user", "content": "My name is Alice."}],
  "metadata": {"session_id": "shared-terminal-session"}
}'
```

**Terminal 2:**
```bash
curl -s -X POST "http://localhost:8000/v1/chat/completions" \
-H "Content-Type: application/json" \
-d '{
  "model": "auto-router",
  "messages": [{"role": "user", "content": "What is my name?"}],
  "metadata": {"session_id": "shared-terminal-session"}
}'
```
*(Terminal 2 will successfully answer "Alice" because both hit the same local proxy and shared the same `session_id` context).*

---

## 6. Maintenance & Data Storage
All conversation history, FAISS vectors, and caches are persisted to disk.
*   **Storage Location:** `/tmp/ai_pair_sessions/<session_id>/`
*   **To wipe a specific session's memory:** 
    `rm -rf /tmp/ai_pair_sessions/my-session-name`
*   **To wipe ALL memory:** 
    `rm -rf /tmp/ai_pair_sessions/*`

*(Note: Because `/tmp/` is cleared upon system reboot on most Linux distributions, your history will reset if the physical server restarts. If you want permanent persistence across reboots, modify `SESSIONS_DIR` in `litellm_custom_router.py` to point to a folder like `/home/ubuntu/.ai_sessions`).*