import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { UploadButton } from "../components/UploadButton";
import * as apiModule from "../services/api";

describe("UploadButton", () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("rejects binary image files immediately", () => {
    const onUploaded = vi.fn();
    const onError = vi.fn();
    render(<UploadButton onUploaded={onUploaded} onError={onError} />);

    const input = screen.getByTestId("file-upload-input") as HTMLInputElement;
    const imgFile = new File(["png"], "photo.png", { type: "image/png" });
    fireEvent.change(input, { target: { files: [imgFile] } });

    expect(onError).toHaveBeenCalledWith(expect.stringContaining("Unsupported binary file"));
    expect(onUploaded).not.toHaveBeenCalled();
  });

  it("uploads any supported file and polls until READY", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    vi.spyOn(apiModule, "uploadFileToBackend").mockResolvedValue({
      documentId: "doc-123",
      filename: "notes.md",
      fileType: "md",
      status: "PROCESSING",
      pages: 0,
      chunkCount: 0,
      sizeBytes: 1000,
      createdAt: "2026-01-01T00:00:00Z",
    });

    const getDocSpy = vi
      .spyOn(apiModule.api, "getDocument")
      .mockResolvedValueOnce({
        documentId: "doc-123",
        filename: "notes.md",
        fileType: "md",
        status: "PROCESSING",
        pages: 0,
        chunkCount: 0,
        sizeBytes: 1000,
        createdAt: "2026-01-01T00:00:00Z",
      })
      .mockResolvedValueOnce({
        documentId: "doc-123",
        filename: "notes.md",
        fileType: "md",
        status: "READY",
        pages: 1,
        chunkCount: 3,
        sizeBytes: 1000,
        createdAt: "2026-01-01T00:00:00Z",
      });

    const onUploaded = vi.fn();
    const onError = vi.fn();
    render(<UploadButton onUploaded={onUploaded} onError={onError} />);

    const input = screen.getByTestId("file-upload-input") as HTMLInputElement;
    const mdFile = new File(["# Notes"], "notes.md", { type: "text/markdown" });
    fireEvent.change(input, { target: { files: [mdFile] } });

    await waitFor(() => expect(onUploaded).toHaveBeenCalledTimes(1));

    await vi.advanceTimersByTimeAsync(1600);
    expect(getDocSpy).toHaveBeenCalledTimes(1);

    await vi.advanceTimersByTimeAsync(1600);
    expect(getDocSpy).toHaveBeenCalledTimes(2);
    expect(onUploaded).toHaveBeenCalledTimes(2);
    expect(onError).not.toHaveBeenCalled();
  });
});
