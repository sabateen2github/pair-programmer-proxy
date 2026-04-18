import os
import json
import time
import asyncio
import faiss
import numpy as np
import tiktoken
import aiohttp
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
import litellm

# --- Constants & Configuration ---
DEEPINFRA_API_KEY = os.environ.get("DEEPINFRA_API_KEY", "")
DEEPINFRA_BASE = "https://api.deepinfra.com/v1/openai"
SESSIONS_DIR = "/tmp/ai_pair_sessions"

EMBEDDING_MODEL = "BAAI/bge-m3"
CLASSIFIER_MODEL = "deepinfra/meta-llama/Llama-3.2-3B-Instruct"

CONTEXT_LIMIT = 128000
SENIOR_RETRIEVAL_LIMIT = int(CONTEXT_LIMIT * 0.30)
JUNIOR_RETRIEVAL_LIMIT = int(CONTEXT_LIMIT * 0.50)

CHUNK_SIZE_SENIOR = 512
CHUNK_SIZE_JUNIOR = 256

tokenizer = tiktoken.get_encoding("cl100k_base")
session_locks = defaultdict(asyncio.Lock)
os.makedirs(SESSIONS_DIR, exist_ok=True)

# --- Helper Functions ---
def count_tokens(text: str) -> int:
    return len(tokenizer.encode(text))

def count_messages_tokens(messages: List[Dict]) -> int:
    return sum(count_tokens(m.get("content", "")) for m in messages if isinstance(m.get("content"), str))

async def deepinfra_embed(texts: List[str]) -> np.ndarray:
    headers = {"Authorization": f"Bearer {DEEPINFRA_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": EMBEDDING_MODEL, "input": texts}
    async with aiohttp.ClientSession() as session:
        async with session.post(f"{DEEPINFRA_BASE}/embeddings", headers=headers, json=payload) as resp:
            data = await resp.json()
            return np.array([item["embedding"] for item in data["data"]]).astype('float32')

async def classify_complexity(user_message: str) -> str:
    prompt = f"Classify the following user request as 'simple' or 'complex'. Reply with only one word.\n\nUser: {user_message}"
    try:
        response = await litellm.acompletion(
            model=CLASSIFIER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=10,
            api_key=DEEPINFRA_API_KEY
        )
        return response.choices[0].message.content.strip().lower()
    except Exception as e:
        print(f"Classifier error: {e}")
        return "simple"

def semantic_chunk(messages: List[Dict], chunk_size: int) -> List[Dict]:
    if not messages: return []
    overlap = int(chunk_size * 0.15)
    flat_text = ""
    message_boundaries = []
    
    for idx, msg in enumerate(messages):
        turn = f"{msg.get('role', 'unknown')}: {msg.get('content', '')}\n"
        start = len(flat_text)
        flat_text += turn
        end = len(flat_text)
        message_boundaries.append((start, end, idx))
        
    token_list = tokenizer.encode(flat_text)
    stride = chunk_size - overlap
    chunks = []
    
    for start_token in range(0, len(token_list), stride):
        end_token = min(start_token + chunk_size, len(token_list))
        chunk_tokens = token_list[start_token:end_token]
        chunk_text = tokenizer.decode(chunk_tokens)
        
        start_char = len(tokenizer.decode(token_list[:start_token]))
        end_char = len(tokenizer.decode(token_list[:end_token]))
        
        msg_indices = {idx for (s, e, idx) in message_boundaries if s < end_char and e > start_char}
        
        chunks.append({
            "text": chunk_text,
            "start_idx": min(msg_indices) if msg_indices else 0,
            "end_idx": max(msg_indices) if msg_indices else 0,
            "token_count": len(chunk_tokens)
        })
        if end_token == len(token_list): break
    return chunks

class SessionManager:
    def __init__(self, session_id: str):
        self.dir = os.path.join(SESSIONS_DIR, session_id)
        self.msgs_file = os.path.join(self.dir, "messages.json")
        self.chunks_file = os.path.join(self.dir, "chunks.json")
        self.index_file = os.path.join(self.dir, "index.faiss")
        os.makedirs(self.dir, exist_ok=True)
        
    def load_messages(self) -> List[Dict]:
        return json.load(open(self.msgs_file, 'r')) if os.path.exists(self.msgs_file) else []
        
    def save_messages(self, messages: List[Dict]):
        with open(self.msgs_file, 'w') as f: json.dump(messages, f)
            
    async def get_or_build_index(self, messages: List[Dict], chunk_size: int) -> Tuple[Any, List[Dict]]:
        chunks = json.load(open(self.chunks_file, 'r')) if os.path.exists(self.chunks_file) else []
        rebuild = not chunks or (len(messages) > max((c["end_idx"] for c in chunks), default=0) * 1.2)
        index = faiss.read_index(self.index_file) if not rebuild and os.path.exists(self.index_file) else None
            
        if rebuild or index is None:
            chunks = semantic_chunk(messages, chunk_size)
            if not chunks: return None, []
            embeddings = await deepinfra_embed([c["text"] for c in chunks])
            index = faiss.IndexFlatIP(embeddings.shape[1])
            faiss.normalize_L2(embeddings)
            index.add(embeddings)
            with open(self.chunks_file, 'w') as f: json.dump(chunks, f)
            faiss.write_index(index, self.index_file)
        return index, chunks

# --- LiteLLM Custom Pre-Call Hook ---
class ContextAndRouterHook(litellm.integrations.custom_logger.CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict: dict, cache: litellm.Cache, data: dict, call_type: str):
        if call_type != "completion":
            return data

        messages = data.get("messages", [])
        metadata = data.get("metadata", {})
        session_id = metadata.get("session_id", "default")
        last_user_msg = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")

        async with session_locks[session_id]:
            session = SessionManager(session_id)
            history = session.load_messages()
            
            new_msgs = [m for m in messages if m not in history]
            full_messages = history + new_msgs
            
            difficulty = await classify_complexity(last_user_msg)
            is_complex = (difficulty == "complex")
            
            # Route model
            target_model = "deepinfra/meta-llama/Llama-3.3-70B-Instruct" if is_complex else "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct"
            data["model"] = target_model
            
            chunk_size = CHUNK_SIZE_SENIOR if is_complex else CHUNK_SIZE_JUNIOR
            retrieval_limit = SENIOR_RETRIEVAL_LIMIT if is_complex else JUNIOR_RETRIEVAL_LIMIT
            total_tokens = count_messages_tokens(full_messages)
            
            final_messages = full_messages
            
            if total_tokens > CONTEXT_LIMIT:
                index, chunks = await session.get_or_build_index(history, chunk_size)
                if index and index.ntotal > 0:
                    query_emb = await deepinfra_embed([last_user_msg])
                    faiss.normalize_L2(query_emb)
                    k = min(int(retrieval_limit / chunk_size), index.ntotal)
                    distances, indices = index.search(query_emb, k)
                    retrieved = sorted([chunks[i] for i in indices[0] if i != -1], key=lambda x: x["start_idx"])
                    context_text = "\n---\n".join([c["text"] for c in retrieved])
                    final_messages = [
                        {"role": "system", "content": f"Relevant prior context:\n{context_text}"},
                        {"role": "user", "content": last_user_msg}
                    ]
            
            session.save_messages(full_messages)
            data["messages"] = final_messages
            
        return data

# Initialize the hook
router_hook = ContextAndRouterHook()

import pickle
from pathlib import Path

class SemanticCache:
    def __init__(self, session_dir: str, embedding_dim: int = 1024, threshold: float = 0.9):
        self.session_dir = Path(session_dir)
        self.dim = embedding_dim
        self.threshold = threshold
        self.index_path = self.session_dir / "cache_index.faiss"
        self.responses_path = self.session_dir / "cache_responses.pkl"
        
        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            with open(self.responses_path, "rb") as f:
                self.responses = pickle.load(f)
        else:
            self.index = faiss.IndexFlatIP(self.dim)
            self.responses = []
    
    def _save(self):
        faiss.write_index(self.index, str(self.index_path))
        with open(self.responses_path, "wb") as f:
            pickle.dump(self.responses, f)
    
    async def get(self, query_embedding: np.ndarray):
        """Return cached response if similar query exists, else None."""
        if self.index.ntotal == 0:
            return None
        faiss.normalize_L2(query_embedding)
        scores, indices = self.index.search(query_embedding, 1)
        if scores[0][0] >= self.threshold:
            idx = indices[0][0]
            return self.responses[idx]["response"]
        return None
    
    async def set(self, query_embedding: np.ndarray, query_text: str, response: str):
        """Store query embedding and response."""
        faiss.normalize_L2(query_embedding)
        self.index.add(query_embedding)
        self.responses.append({
            "query": query_text,
            "response": response,
            "timestamp": time.time()
        })
        self._save()
