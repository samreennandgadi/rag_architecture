
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv(override=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env")

client = Groq(api_key=GROQ_API_KEY)

MODEL = "openai/gpt-oss-20b"


client = Groq(api_key=GROQ_API_KEY)


def build_prompt(question, retrieved_chunks):

    context = ""

    for i, chunk in enumerate(retrieved_chunks):

        metadata = chunk.get("metadata", {})

        source = metadata.get("source", "Unknown")
        page = metadata.get("page", "Unknown")

        context += f"""
[S{i + 1}]
Source: {source}
Page: {page}

Content:
{chunk["content"]}
"""

    prompt = f"""
You are an Enterprise RAG Assistant.

Answer the user's question using only
the supplied document context.

Rules:
1. Do not invent information.
2. If the answer is unavailable, say:
   "I could not find this information
   in the available documents."
3. Cite supporting information using
   [S1], [S2], etc.
4. Do not create fake source references.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    return prompt


def generate_answer(question, retrieved_chunks):

    if not retrieved_chunks:
        return "I could not find relevant information in the available documents."

    prompt = build_prompt(question, retrieved_chunks)

    response = client.chat.completions.create(
    model=MODEL,
    messages=[
        {
            "role": "system",
            "content": "You are an enterprise RAG assistant. Answer questions using only the provided context. If the answer is not in the context, say you do not have enough information."
        },
        {
            "role": "user",
            "content": prompt
        }
    ],
    max_completion_tokens=1024
)
    return response.choices[0].message.content

if __name__ == "__main__":

    sample_chunks = [
        {
            "content": "Employees are eligible for 20 days of leave.",
            "metadata": {
                "source": "employee_handbook.pdf",
                "page": 1
            }
        }
    ]

    answer = generate_answer(
        "How many days of leave are available?",
        sample_chunks
    )

    print(answer)