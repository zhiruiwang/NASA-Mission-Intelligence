from typing import Dict, List
from openai import OpenAI

def generate_response(openai_key: str, user_message: str, context: str,
                     conversation_history: List[Dict], model: str = "gpt-3.5-turbo") -> str:
    """Generate response using OpenAI with context"""

    # System prompt: NASA mission expert who cites retrieved sources
    system_prompt = (
        "You are a NASA space mission expert assistant. Your role is to answer questions "
        "about NASA missions (e.g., Apollo 11, Apollo 13, Challenger) using only the provided "
        "retrieved context. Always cite your sources by referring to the document or mission "
        "when giving facts. If the context does not contain enough information to answer "
        "a question, say so clearly and indicate uncertainty. Do not make up or infer facts "
        "beyond what is in the context."
    )

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]

    # Inject retrieved context when available
    if context and context.strip():
        messages.append({
            "role": "system",
            "content": f"Use the following retrieved context to answer the user. Cite sources when possible.\n\nContext:\n{context}"
        })

    # Add conversation history (role + content per turn)
    for turn in conversation_history:
        role = turn.get("role", "user")
        content = turn.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})

    # Add current user message
    messages.append({"role": "user", "content": user_message})

    client = OpenAI(
        base_url="https://openai.vocareum.com/v1",
        api_key=openai_key,
    )
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.3,
        max_tokens=1024,
    )
    return response.choices[0].message.content or ""
