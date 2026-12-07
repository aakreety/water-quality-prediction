import { MongoClient } from "mongodb";
import type { AskResponse, HistoryItem } from "./types";

// Saves question/answer history in MongoDB, or in memory when MONGODB_URI is not set.

interface Store {
  add(item: AskResponse): Promise<HistoryItem>;
  list(limit?: number): Promise<HistoryItem[]>;
}

const memory: HistoryItem[] = [];

const memoryStore: Store = {
  async add(item) {
    const saved = { ...item, id: crypto.randomUUID(), createdAt: new Date().toISOString() };
    memory.unshift(saved);
    return saved;
  },
  async list(limit = 20) {
    return memory.slice(0, limit);
  },
};

let clientPromise: Promise<MongoClient> | null = null;

function mongoStore(uri: string): Store {
  clientPromise ??= new MongoClient(uri).connect();
  const collection = async () => (await clientPromise!).db("water_quality").collection("history");

  return {
    async add(item) {
      const doc = { ...item, createdAt: new Date().toISOString() };
      const { insertedId } = await (await collection()).insertOne(doc);
      return { ...doc, id: insertedId.toString() };
    },
    async list(limit = 20) {
      const docs = await (await collection()).find().sort({ createdAt: -1 }).limit(limit).toArray();
      return docs.map(({ _id, ...rest }) => ({ ...(rest as unknown as AskResponse), id: _id.toString(), createdAt: rest.createdAt as string }));
    },
  };
}

export function getStore(): Store {
  return process.env.MONGODB_URI ? mongoStore(process.env.MONGODB_URI) : memoryStore;
}
