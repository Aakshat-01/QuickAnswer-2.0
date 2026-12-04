import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { CitationChip } from "../components/CitationChip";

describe("CitationChip", () => {
  it("renders filename and page/section and expands to show excerpt on click", async () => {
    const user = userEvent.setup();
    render(
      <CitationChip
        citation={{
          index: 1,
          filename: "paper.pdf",
          page: 3,
          chunkId: "p3_c4",
          excerpt: "The Transformer uses sine and cosine positional encodings.",
          score: 0.89,
        }}
      />
    );

    const chip = screen.getByRole("button", { name: "[1] paper.pdf · p.3" });
    expect(chip).toHaveAttribute("aria-expanded", "false");
    expect(screen.queryByText(/positional encodings/i)).not.toBeInTheDocument();

    await user.click(chip);
    expect(chip).toHaveAttribute("aria-expanded", "true");
    expect(screen.getByText(/paper\.pdf — Page 3/)).toBeInTheDocument();
    expect(screen.getByText(/positional encodings/i)).toBeInTheDocument();
  });
});
