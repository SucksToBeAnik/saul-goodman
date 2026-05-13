"""Flatten complex HTML tables into row-per-line text for embedding.

Handles rowspan and colspan correctly so each cell is paired with its
column header(s) — which is what lets embeddings actually retrieve
specific row+column lookups like "X's score in column Y".
"""

from __future__ import annotations

import re
from html.parser import HTMLParser


def html_table_to_text(html: str, max_header_rows: int = 2) -> str:
    """Convert an HTML table (possibly with rowspan/colspan) to row-per-line text.

    Strategy:
      1. Parse the table into a 2-D grid, expanding rowspan/colspan so each
         logical cell occupies its real (row, col) coordinates.
      2. Treat the first `max_header_rows` rows as headers. For each column,
         join its header cells top-to-bottom to form a compound header
      3. Emit each body row as "Col1Header: val | Col2Header: val | ...",
         skipping empty cells. The leftmost column's value goes first
         without a header label (it's typically the row's identifier).
    """
    if not html or "<table" not in html.lower():
        return ""

    try:
        grid = _parse_to_grid(html)
    except Exception:
        return _crude_strip(html)

    if not grid:
        return _crude_strip(html)

    # Determine actual header row count: scan for the first row that
    # contains numeric data — everything above it is header.
    n_header_rows = _detect_header_rows(grid, max_header_rows)

    header_rows = grid[:n_header_rows]
    body_rows = grid[n_header_rows:]

    # Build compound column headers
    n_cols = max(len(r) for r in grid)
    column_headers: list[str] = []
    for col_idx in range(n_cols):
        parts = []
        seen = set()
        for hrow in header_rows:
            if col_idx < len(hrow):
                val = _clean(hrow[col_idx])
                if val and val not in seen:
                    parts.append(val)
                    seen.add(val)
        column_headers.append(" ".join(parts))

    # Render body rows
    lines: list[str] = []
    for row in body_rows:
        cells = [_clean(c) for c in row]
        # Pad to full column width
        while len(cells) < n_cols:
            cells.append("")
        if not any(cells):
            continue

        # The leftmost non-empty cell is treated as the row identifier
        row_id = cells[0] if cells[0] else ""
        pairs: list[str] = []
        if row_id:
            label = column_headers[0] or "Row"
            pairs.append(f"{label}: {row_id}")

        for col_idx in range(1, n_cols):
            val = cells[col_idx]
            if not val:
                continue
            header = column_headers[col_idx] or f"Col{col_idx}"
            pairs.append(f"{header}: {val}")

        if pairs:
            lines.append(" | ".join(pairs))

    # Also emit a header line so the model sees the schema once explicitly
    header_line = " | ".join(h for h in column_headers if h)
    if header_line:
        lines.insert(0, header_line)
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Internal: parse HTML table into a fully-expanded 2D grid
# --------------------------------------------------------------------------- #


class _GridParser(HTMLParser):
    """Parse a <table> into a 2D list, expanding rowspan/colspan."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.grid: list[list[str]] = []
        self._row: list[str] | None = None
        self._row_idx: int = -1
        self._col_idx: int = 0
        self._cell_buf: list[str] = []
        self._in_cell: bool = False
        self._cur_rowspan: int = 1
        self._cur_colspan: int = 1
        # Track pending rowspans: (row_idx_when_started, col_idx, value, remaining)
        self._pending: list[dict] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "tr":
            self._row_idx += 1
            self._col_idx = 0
            # Ensure grid has this row
            while len(self.grid) <= self._row_idx:
                self.grid.append([])
            # Fill in any cells from earlier rowspans that occupy this row
            self._fill_pending_for_current_row()
        elif tag in ("td", "th"):
            self._in_cell = True
            self._cell_buf = []
            d = dict(attrs)
            try:
                self._cur_rowspan = max(1, int(d.get("rowspan") or 1))
            except (TypeError, ValueError):
                self._cur_rowspan = 1
            try:
                self._cur_colspan = max(1, int(d.get("colspan") or 1))
            except (TypeError, ValueError):
                self._cur_colspan = 1

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in ("td", "th"):
            value = "".join(self._cell_buf).strip()
            self._in_cell = False
            # Advance past any columns already occupied by pending rowspans
            while self._cell_occupied(self._row_idx, self._col_idx):
                self._col_idx += 1
            # Place this cell, expanded across colspan; record rowspan-pending columns
            for c_off in range(self._cur_colspan):
                target_col = self._col_idx + c_off
                self._place(self._row_idx, target_col, value)
                if self._cur_rowspan > 1:
                    self._pending.append({
                        "col": target_col,
                        "value": value,
                        "remaining": self._cur_rowspan - 1,
                    })
            self._col_idx += self._cur_colspan
            self._cur_rowspan = 1
            self._cur_colspan = 1

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell_buf.append(data)

    # ---- helpers ----

    def _place(self, row: int, col: int, value: str) -> None:
        while len(self.grid) <= row:
            self.grid.append([])
        row_list = self.grid[row]
        while len(row_list) <= col:
            row_list.append("")
        row_list[col] = value

    def _cell_occupied(self, row: int, col: int) -> bool:
        if row >= len(self.grid):
            return False
        return col < len(self.grid[row]) and self.grid[row][col] != ""

    def _fill_pending_for_current_row(self) -> None:
        """Apply rowspans carried from previous rows."""
        still_pending = []
        for p in self._pending:
            if p["remaining"] > 0:
                self._place(self._row_idx, p["col"], p["value"])
                p["remaining"] -= 1
                if p["remaining"] > 0:
                    still_pending.append(p)
            # if remaining == 0, drop
        self._pending = still_pending


def _parse_to_grid(html: str) -> list[list[str]]:
    p = _GridParser()
    p.feed(html)
    # Normalize: every row to the same width
    if not p.grid:
        return []
    width = max(len(r) for r in p.grid)
    for r in p.grid:
        while len(r) < width:
            r.append("")
    # Drop entirely-empty rows
    return [r for r in p.grid if any(c.strip() for c in r)]


def _detect_header_rows(grid: list[list[str]], maximum: int) -> int:
    """Header rows are leading rows with no numeric values."""
    if not grid:
        return 0
    n = 0
    for row in grid[:maximum]:
        # If any cell looks like a number/decimal, this is data, not header.
        if any(_looks_numeric(c) for c in row):
            break
        n += 1
    return max(1, n)  # at least one header row


_NUMERIC_RE = re.compile(r"\d+\.\d+|\d{2,}")


def _looks_numeric(cell: str) -> bool:
    cell = _clean(cell)
    if not cell:
        return False
    return bool(_NUMERIC_RE.search(cell))


def _clean(cell: str) -> str:
    """Strip whitespace and simplify LaTeX-style scientific notation."""
    s = (cell or "").strip()
    if not s:
        return ""
    # Convert "$1.0 \cdot 10^{20}$" → "1.0·10^20" for readability
    s = re.sub(r"\$([^$]+)\$", r"\1", s)
    s = s.replace(r"\cdot", "·").replace(r"\times", "×")
    s = re.sub(r"\^\s*\{\s*([^}]+)\s*\}", r"^\1", s)
    s = re.sub(r"\{\s*\\?mathbf\s*\{([^}]+)\}\s*\}", r"\1", s)
    s = re.sub(r"\\mathbf\s*\{([^}]+)\}", r"\1", s)
    s = re.sub(r"[{}]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _crude_strip(html: str) -> str:
    s = re.sub(r"<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", s).strip()