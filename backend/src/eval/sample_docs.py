"""Synthetic non-personal sample documents and pure-Python PDF builder for evaluations."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SampleDoc:
    filename: str
    pages: list[str]


SAMPLE_DOCUMENTS: dict[str, SampleDoc] = {
    "attention_paper.pdf": SampleDoc(
        filename="attention_paper.pdf",
        pages=[
            (
                "Page 1: Transformer Architecture Overview. "
                "The Transformer model dispenses entirely with recurrence and convolutions, relying solely on "
                "self-attention mechanisms to draw global dependencies between input and output. "
                "The encoder consists of a stack of N=6 identical layers, each containing a multi-head "
                "self-attention sub-layer and a position-wise fully connected feed-forward network. "
                "Residual connections and layer normalization are applied around each sub-layer."
            ),
            (
                "Page 2: Scaled Dot-Product Attention and Multi-Head Attention. "
                "Scaled dot-product attention computes Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V. "
                "Dividing by sqrt(d_k) prevents the dot products from growing large in magnitude when d_k is large, "
                "which would push the softmax function into regions with extremely small gradients. "
                "Multi-head attention uses h=8 parallel attention heads with d_model=512 and d_k=d_v=64."
            ),
            (
                "Page 3: Positional Encoding and Training Details. "
                "Because the Transformer contains no recurrence, positional encodings using sine and cosine "
                "functions of different frequencies are added to the input embeddings at the bottoms of the "
                "encoder and decoder stacks. The model was trained using the Adam optimizer with beta1=0.9, "
                "beta2=0.98, and epsilon=10^-9, with a learning rate warmup over the first 4,000 steps."
            ),
            (
                "Page 4: WMT Translation Benchmarks and Ablation Results. "
                "On the WMT 2014 English-to-German translation task, the big Transformer achieved a BLEU score "
                "of 28.4, outperforming previously reported ensembles by more than 2.0 BLEU. On English-to-French, "
                "it reached 41.8 BLEU after training for 3.5 days on 8 P100 GPUs. Dropout of 0.1 was applied "
                "to the output of each sub-layer and label smoothing of epsilon_ls=0.1 was used during training."
            ),
        ],
    ),
    "remote_work_policy.pdf": SampleDoc(
        filename="remote_work_policy.pdf",
        pages=[
            (
                "Page 1: Eligibility and Core Working Hours. "
                "Full-time engineering and product employees who have completed their 90-day onboarding period "
                "are eligible for hybrid or fully remote work arrangements with manager approval. "
                "All remote employees must maintain core collaboration hours between 10:00 AM and 3:00 PM "
                "in their assigned team timezone for synchronous standups and design reviews."
            ),
            (
                "Page 2: Home Office Stipend and Hardware Security. "
                "Eligible employees receive a one-time home office setup stipend of $500 USD upon joining "
                "for an ergonomic chair, desk, or monitor, plus $40 per month for high-speed internet. "
                "Company-issued laptops must use full-disk encryption, automatic screen lock after 5 minutes "
                "of inactivity, and VPN access when connecting from public Wi-Fi networks."
            ),
            (
                "Page 3: Paid Time Off, Expenses, and Travel Reimbursement. "
                "Employees accrue 20 days of paid time off (PTO) per calendar year and 10 paid public holidays. "
                "When remote employees travel to quarterly company offsites, economy airfare and hotel stays "
                "up to $220 per night are reimbursed within 14 business days of submitting receipts."
            ),
        ],
    ),
    "distributed_systems_ch1.pdf": SampleDoc(
        filename="distributed_systems_ch1.pdf",
        pages=[
            (
                "Page 1: Failure Models and Partial Failures. "
                "Unlike single-machine programs that typically crash cleanly or succeed, distributed systems "
                "suffer from partial failures where some nodes or network links fail while others continue "
                "operating. Common fault models include crash-stop, crash-recovery, and Byzantine faults "
                "where nodes may behave arbitrarily or maliciously."
            ),
            (
                "Page 2: Consensus, Raft, and Leader Election. "
                "Consensus ensures that a cluster of nodes agrees on a single sequence of state transitions "
                "despite node crashes. Raft decomposes consensus into leader election, log replication, and "
                "safety. A cluster of 2f + 1 nodes can tolerate up to f crash failures; for example, a "
                "5-node Raft cluster tolerates 2 simultaneous node failures while preserving quorum."
            ),
            (
                "Page 3: CAP Theorem and Consistency Trade-offs. "
                "The CAP theorem states that during a network partition (P), a distributed data store must "
                "choose between linearizable consistency (C) and total availability (A). Systems that prioritize "
                "consistency reject writes on the minority side of a partition, whereas available systems accept "
                "writes and reconcile conflicts later using techniques such as vector clocks or CRDTs."
            ),
        ],
    ),
}


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_minimal_pdf(pages: list[str]) -> bytes:
    """Create a valid, text-extractable PDF 1.4 byte payload using pure Python."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages
    page_ids = [3 + idx * 2 for idx in range(len(pages))]
    font_id = 3 + len(pages) * 2

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode("ascii"))

    for idx, page_text in enumerate(pages):
        page_id = 3 + idx * 2
        content_id = page_id + 1
        # Wrap into short lines so text renders cleanly inside the PDF page
        words = page_text.split()
        lines: list[str] = []
        cur = ""
        for w in words:
            if len(cur) + len(w) + 1 > 80:
                lines.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        if cur:
            lines.append(cur)

        stream_lines = ["BT", "/F1 11 Tf", "50 750 Td", "14 TL"]
        for line in lines:
            stream_lines.append(f"({_escape_pdf_text(line)}) Tj T*")
        stream_lines.append("ET")
        stream_bytes = "\n".join(stream_lines).encode("latin-1", errors="replace")

        objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        objects.append(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )

    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj_num, obj_body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        buf.extend(obj_body)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    buf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "ascii"
        )
    )
    return bytes(buf)
