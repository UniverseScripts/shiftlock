// [ILLUSTRATIVE] Summarises a support thread for the agent dashboard.
import OpenAI from "openai";

const client = new OpenAI();

export async function summarize(thread: string): Promise<string> {
  const response = await client.chat.completions.create({
    model: "gpt-4.1",
    max_tokens: 200,
    messages: [{ role: "user", content: `Summarise this thread:\n${thread}` }],
  });
  return response.choices[0].message.content ?? "";
}
