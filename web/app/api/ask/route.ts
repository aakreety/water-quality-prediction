import { NextResponse } from "next/server";
import { getStore } from "@/lib/store";
import type { AskRequest, AskResponse } from "@/lib/types";

const API_URL = process.env.API_URL ?? "http://localhost:8000";

export async function POST(req: Request) {
  const body = (await req.json()) as AskRequest;
  if (!body.question || body.question.trim().length < 3) {
    return NextResponse.json({ error: "Please enter a question." }, { status: 400 });
  }

  let res: Response;
  try {
    res = await fetch(`${API_URL}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch {
    return NextResponse.json({ error: "The Python API is not running." }, { status: 502 });
  }

  const data = await res.json();
  if (!res.ok) {
    const detail = typeof data.detail === "string" ? data.detail : "Invalid input.";
    return NextResponse.json({ error: detail }, { status: res.status });
  }

  const result: AskResponse = {
    question: body.question,
    answer: data.answer,
    sources: data.sources ?? [],
    prediction: data.prediction,
  };
  return NextResponse.json(await getStore().add(result));
}
