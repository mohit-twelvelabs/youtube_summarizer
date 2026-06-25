import {
  summarizeVideoWithPegasus,
  isTwelveLabsConfigured,
  clearTwelveLabsClient,
  TwelveLabsError,
} from '@/lib/twelvelabs';
import { getUserApiKey } from '@/lib/userConfig';

// Mock the user API key lookup so no database/encryption is required.
jest.mock('@/lib/userConfig', () => ({
  getUserApiKey: jest.fn(),
}));

// Mock the TwelveLabs SDK so the unit test makes no network calls.
const mockIndexesList = jest.fn();
const mockIndexesCreate = jest.fn();
const mockTasksCreate = jest.fn();
const mockTasksWaitForDone = jest.fn();
const mockAnalyze = jest.fn();

jest.mock('twelvelabs-js', () => ({
  TwelveLabs: jest.fn().mockImplementation(() => ({
    indexes: { list: mockIndexesList, create: mockIndexesCreate },
    tasks: { create: mockTasksCreate, waitForDone: mockTasksWaitForDone },
    analyze: mockAnalyze,
  })),
}));

const mockedGetUserApiKey = getUserApiKey as jest.MockedFunction<
  typeof getUserApiKey
>;

const USER_ID = 'test-user';
const VIDEO_URL = 'https://www.youtube.com/watch?v=dQw4w9WgXcQ';

describe('lib/twelvelabs', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    clearTwelveLabsClient(USER_ID);
    // Default: an existing index is available (async-iterable list).
    mockIndexesList.mockReturnValue({
      async *[Symbol.asyncIterator]() {
        yield { id: 'index-123' };
      },
    });
    mockTasksCreate.mockResolvedValue({ id: 'task-1' });
    mockTasksWaitForDone.mockResolvedValue({
      status: 'ready',
      videoId: 'video-1',
    });
    mockAnalyze.mockResolvedValue({
      data: '# Summary\n\nA full-video summary.',
      usage: { outputTokens: 42 },
    });
  });

  describe('isTwelveLabsConfigured', () => {
    it('returns true when an API key is set', async () => {
      mockedGetUserApiKey.mockResolvedValue('tlk_secret');
      await expect(isTwelveLabsConfigured(USER_ID)).resolves.toBe(true);
    });

    it('returns false when no API key is set', async () => {
      mockedGetUserApiKey.mockResolvedValue(null);
      await expect(isTwelveLabsConfigured(USER_ID)).resolves.toBe(false);
    });
  });

  describe('summarizeVideoWithPegasus', () => {
    it('throws when TwelveLabs is not configured', async () => {
      mockedGetUserApiKey.mockResolvedValue(null);
      await expect(
        summarizeVideoWithPegasus(VIDEO_URL, 'Summarize', USER_ID)
      ).rejects.toThrow(TwelveLabsError);
    });

    it('indexes the video and returns the Pegasus summary', async () => {
      mockedGetUserApiKey.mockResolvedValue('tlk_secret');

      const result = await summarizeVideoWithPegasus(
        VIDEO_URL,
        'Summarize this video',
        USER_ID
      );

      expect(result.summary).toContain('full-video summary');
      expect(result.tokensUsed).toBe(42);

      // Uploaded the video by URL into the existing index...
      expect(mockTasksCreate).toHaveBeenCalledWith({
        indexId: 'index-123',
        videoUrl: VIDEO_URL,
      });
      // ...waited for indexing...
      expect(mockTasksWaitForDone).toHaveBeenCalledWith(
        'task-1',
        expect.any(Object)
      );
      // ...and analyzed the indexed video with Pegasus.
      expect(mockAnalyze).toHaveBeenCalledWith(
        expect.objectContaining({
          videoId: 'video-1',
          modelName: 'pegasus1.2',
          prompt: 'Summarize this video',
        })
      );
      // No index was created since one already existed.
      expect(mockIndexesCreate).not.toHaveBeenCalled();
    });

    it('creates an index when none exists', async () => {
      mockedGetUserApiKey.mockResolvedValue('tlk_secret');
      mockIndexesList.mockReturnValue({
        async *[Symbol.asyncIterator]() {
          // no existing indexes
        },
      });
      mockIndexesCreate.mockResolvedValue({ id: 'new-index' });

      await summarizeVideoWithPegasus(VIDEO_URL, 'Summarize', USER_ID);

      expect(mockIndexesCreate).toHaveBeenCalledWith(
        expect.objectContaining({
          models: [
            { modelName: 'pegasus1.2', modelOptions: ['visual', 'audio'] },
          ],
        })
      );
      expect(mockTasksCreate).toHaveBeenCalledWith({
        indexId: 'new-index',
        videoUrl: VIDEO_URL,
      });
    });

    it('throws when indexing does not complete successfully', async () => {
      mockedGetUserApiKey.mockResolvedValue('tlk_secret');
      mockTasksWaitForDone.mockResolvedValue({ status: 'failed' });

      await expect(
        summarizeVideoWithPegasus(VIDEO_URL, 'Summarize', USER_ID)
      ).rejects.toThrow(/indexing did not complete/i);
    });
  });
});
