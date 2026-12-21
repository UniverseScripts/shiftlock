"""[ILLUSTRATIVE] Support bot: classifies tickets and looks up orders."""

from openai import OpenAI

client = OpenAI()
MODEL = "gpt-4.1"


def classify(ticket: str) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": "Classify the ticket. Reply with JSON only."},
            {"role": "user", "content": ticket},
        ],
        response_format={"type": "json_object"},
    )
    return response.choices[0].message.content or "{}"
