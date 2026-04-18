import os
import time
import uuid
import uvicorn
import numpy as np
from fastapi import FastAPI, Request
from litellm_custom_router import (
    router_hook, 
    DEEPINFRA_API_KEY, 
    SESSIONS_DIR, 
    SessionManager, 
    SemanticCache, 
    deepinfra_embed
)
import litellm

app = FastAPI()

# Configure litellm internally for our models
litellm.api_key = DEEPINFRA_API_KEY
litellm.api_base = "https://api.deepinfra.com/v1/openai"
litellm.callbacks = [router_hook]

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    data = await request.json()
    
    messages = data.get("messages", [])
    metadata = data.get("metadata", {})
    session_id = metadata.get("session_id", "default")
    last_user_msg = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    
    session_dir = os.path.join(SESSIONS_DIR, session_id)
    os.makedirs(session_dir, exist_ok=True)
    
    # 1. Initialize Semantic Cache and Embed Query
    cache = SemanticCache(session_dir, embedding_dim=1024, threshold=0.9)
    query_emb = await deepinfra_embed([last_user_msg])
    
    # 2. Check Cache
    cached_response = await cache.get(query_emb.copy())
    if cached_response:
        print(f"[{session_id}] Cache HIT for query: '{last_user_msg}'")
        
        # Update history natively with both User and Assistant responses
        session = SessionManager(session_id)
        history = session.load_messages()
        history.append({"role": "user", "content": last_user_msg})
        history.append({"role": "assistant", "content": cached_response})
        session.save_messages(history)
        
        # Return mock OpenAI response
        return {
            "id": "chatcmpl-" + str(uuid.uuid4()),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "semantic-cache-faiss",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": cached_response
                },
                "finish_reason": "stop"
            }]
        }

    print(f"[{session_id}] Cache MISS for query: '{last_user_msg}'")
    
    # 3. Cache miss -> Proceed to normal flow
    processed_data = await router_hook.async_pre_call_hook(
        user_api_key_dict={},
        cache=None,
        data=data,
        call_type="completion"
    )
    
    model_to_use = processed_data.get("model", "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct")
    processed_messages = processed_data.get("messages", [])
    
    # Route to deepinfra via litellm
    response = await litellm.acompletion(
        model=model_to_use,
        messages=processed_messages,
        api_base=litellm.api_base,
        api_key=litellm.api_key
    )
    
    response_dict = response.model_dump()
    assistant_content = response_dict["choices"][0]["message"]["content"]
    
    # 4. Save Assistant Response (pre-hook only saves the User message)
    session = SessionManager(session_id)
    history = session.load_messages()
    if history and history[-1]["role"] == "user":
        history.append({"role": "assistant", "content": assistant_content})
        session.save_messages(history)
        
    # 5. Store new response in Cache
    await cache.set(query_emb.copy(), last_user_msg, assistant_content)
    
    return response_dict

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
