import { TwelveLabs } from "twelvelabs-js";
import { getUserApiKey } from "./userConfig";

/**
 * TwelveLabs Pegasus integration.
 *
 * Pegasus is a video understanding model that analyzes the *full* video
 * (visual frames + audio), not just a caption transcript. This is an opt-in
 * alternative to the default Supadata transcript -> LLM pipeline and is useful
 * for videos where the spoken words don't capture everything (demos, tutorials
 * with on-screen text, sports, music videos, silent footage, etc.).
 *
 * Workflow:
 * 1. Reuse (or create) a Pegasus-enabled index for the user.
 * 2. Upload the YouTube video by URL and wait for indexing to finish.
 * 3. Analyze the indexed video with a summary prompt and return the text.
 */

/** Pegasus model used for analysis. */
const PEGASUS_MODEL = "pegasus1.2";

/** Name of the index this app creates and reuses for Pegasus analysis. */
const INDEX_NAME = "youtube-summarizer-pegasus";

/**
 * Per-user client cache to avoid recreating clients (mirrors lib/glm.ts).
 */
const twelveLabsClients: Map<string, TwelveLabs> = new Map();

/**
 * Per-user index id cache so we don't list/create the index on every request.
 */
const indexIdCache: Map<string, string> = new Map();

/**
 * Error thrown when TwelveLabs analysis fails.
 */
export class TwelveLabsError extends Error {
  constructor(
    message: string,
    public readonly code: string
  ) {
    super(message);
    this.name = "TwelveLabsError";
  }
}

/**
 * Gets or creates a TwelveLabs client for a user.
 *
 * @param userId - The user's ID to fetch their API key
 * @returns Promise<TwelveLabs | null> - The client, or null if no API key is configured
 */
export async function getTwelveLabsClient(
  userId: string
): Promise<TwelveLabs | null> {
  const cached = twelveLabsClients.get(userId);
  if (cached) {
    return cached;
  }

  const apiKey = await getUserApiKey(userId, "twelvelabs");
  if (!apiKey) {
    return null;
  }

  const client = new TwelveLabs({ apiKey });
  twelveLabsClients.set(userId, client);
  return client;
}

/**
 * Clears the cached TwelveLabs client for a user. Call when the API key changes.
 *
 * @param userId - The user's ID
 */
export function clearTwelveLabsClient(userId: string): void {
  twelveLabsClients.delete(userId);
  indexIdCache.delete(userId);
}

/**
 * Checks if TwelveLabs is configured for a user.
 *
 * @param userId - The user's ID
 * @returns Promise<boolean> - true if a TwelveLabs API key is configured
 */
export async function isTwelveLabsConfigured(userId: string): Promise<boolean> {
  const apiKey = await getUserApiKey(userId, "twelvelabs");
  return apiKey !== null && apiKey.length > 0;
}

/**
 * Finds an existing Pegasus index for the user, or creates one.
 */
async function getOrCreateIndex(
  client: TwelveLabs,
  userId: string
): Promise<string> {
  const cached = indexIdCache.get(userId);
  if (cached) {
    return cached;
  }

  // Reuse an existing index with our name if one is available.
  const indexes = await client.indexes.list({ indexName: INDEX_NAME });
  for await (const index of indexes) {
    if (index.id) {
      indexIdCache.set(userId, index.id);
      return index.id;
    }
  }

  // Otherwise create a new Pegasus-enabled index (visual + audio).
  const created = await client.indexes.create({
    indexName: INDEX_NAME,
    models: [{ modelName: PEGASUS_MODEL, modelOptions: ["visual", "audio"] }],
  });

  if (!created.id) {
    throw new TwelveLabsError(
      "Failed to create TwelveLabs index",
      "INDEX_CREATE_FAILED"
    );
  }

  indexIdCache.set(userId, created.id);
  return created.id;
}

/**
 * Response from a Pegasus video summary.
 */
export interface PegasusSummaryResult {
  /** The generated summary text (Markdown). */
  summary: string;
  /** Number of output tokens used, if reported. */
  tokensUsed?: number;
}

/**
 * Summarizes a YouTube video with Pegasus by analyzing the full video
 * (visual + audio) rather than only the caption transcript.
 *
 * Note: indexing a video is asynchronous and can take a few minutes depending
 * on the video length. The caller should surface progress to the user.
 *
 * @param videoUrl - A publicly accessible video URL (e.g. a YouTube URL)
 * @param prompt - The analysis prompt that guides the summary format
 * @param userId - The user's ID (required for API key lookup)
 * @param options - Optional configuration
 * @param options.maxTokens - Maximum response length in tokens (default 4096)
 * @param options.onProgress - Callback invoked with the indexing status string
 * @returns The generated summary text
 * @throws TwelveLabsError if TwelveLabs is not configured or analysis fails
 */
export async function summarizeVideoWithPegasus(
  videoUrl: string,
  prompt: string,
  userId: string,
  options: {
    maxTokens?: number;
    onProgress?: (status: string) => void;
  } = {}
): Promise<PegasusSummaryResult> {
  const client = await getTwelveLabsClient(userId);
  if (!client) {
    throw new TwelveLabsError(
      "TwelveLabs is not configured. Please add your TwelveLabs API key in settings.",
      "TWELVELABS_NOT_CONFIGURED"
    );
  }

  const { maxTokens = 4096, onProgress } = options;

  const indexId = await getOrCreateIndex(client, userId);

  // Upload the video by URL and wait for indexing to finish.
  const task = await client.tasks.create({ indexId, videoUrl });
  if (!task.id) {
    throw new TwelveLabsError(
      "Failed to create TwelveLabs indexing task",
      "TASK_CREATE_FAILED"
    );
  }

  const completed = await client.tasks.waitForDone(task.id, {
    sleepInterval: 5,
    callback: (t) => onProgress?.(t.status ?? "processing"),
  });

  if (completed.status !== "ready" || !completed.videoId) {
    throw new TwelveLabsError(
      `Video indexing did not complete successfully (status: ${completed.status ?? "unknown"})`,
      "INDEXING_FAILED"
    );
  }

  // Analyze the indexed video with Pegasus.
  const analysis = await client.analyze({
    videoId: completed.videoId,
    modelName: PEGASUS_MODEL,
    prompt,
    maxTokens,
  });

  if (!analysis.data) {
    throw new TwelveLabsError(
      "TwelveLabs returned an empty analysis",
      "EMPTY_ANALYSIS"
    );
  }

  return {
    summary: analysis.data,
    tokensUsed: analysis.usage?.outputTokens,
  };
}
