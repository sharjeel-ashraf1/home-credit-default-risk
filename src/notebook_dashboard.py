"""Safely display the saved contents of an uploaded Jupyter notebook."""

from __future__ import annotations

import base64
import json
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


MAX_UPLOAD_BYTES = 25 * 1024 * 1024


class _TableParser(HTMLParser):
    """Extract basic HTML tables without rendering uploaded HTML in a browser."""

    def __init__(self) -> None:
        super().__init__()
        self.tables: list[list[list[str]]] = []
        self._in_table = False
        self._in_row = False
        self._in_cell = False
        self._cell_parts: list[str] = []
        self._row: list[str] = []
        self._table: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "table" and not self._in_table:
            self._in_table = True
            self._table = []
        elif self._in_table and tag == "tr":
            self._in_row = True
            self._row = []
        elif self._in_row and tag in {"th", "td"}:
            self._in_cell = True
            self._cell_parts = []

    def handle_data(self, data: str) -> None:
        if self._in_cell:
            self._cell_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._in_cell and tag in {"th", "td"}:
            self._row.append(" ".join("".join(self._cell_parts).split()))
            self._in_cell = False
        elif self._in_row and tag == "tr":
            if self._row:
                self._table.append(self._row)
            self._in_row = False
        elif self._in_table and tag == "table":
            if self._table:
                self.tables.append(self._table)
            self._in_table = False


def _as_text(value: Any) -> str:
    """Notebook MIME values may be strings or lists of strings."""
    if isinstance(value, list):
        return "".join(str(part) for part in value)
    return str(value) if value is not None else ""


def _render_output(output: dict[str, Any]) -> None:
    output_type = output.get("output_type")

    if output_type == "stream":
        text = _as_text(output.get("text"))
        if text:
            st.code(text, language=None)
        return

    if output_type == "error":
        traceback = "\n".join(output.get("traceback", []))
        if traceback:
            st.error("Notebook saved an error output:")
            st.code(traceback, language=None)
        return

    data = output.get("data", {})
    image_data = data.get("image/png")
    if image_data:
        try:
            st.image(base64.b64decode(_as_text(image_data)))
        except (ValueError, TypeError):
            st.warning("This saved image output could not be decoded.")

    html = _as_text(data.get("text/html"))
    rendered_table = False
    if html:
        parser = _TableParser()
        parser.feed(html)
        for rows in parser.tables:
            if not rows:
                continue
            header, *body = rows
            if body and len(header) == max(map(len, rows)):
                frame = pd.DataFrame(body, columns=header)
            else:
                frame = pd.DataFrame(rows[1:], columns=rows[0])
            st.dataframe(frame, hide_index=True, use_container_width=True)
            rendered_table = True

    # Use the saved plain-text representation for other rich outputs. Uploaded
    # HTML is parsed only for tables and is never rendered as executable markup.
    plain_text = _as_text(data.get("text/plain"))
    if plain_text and not rendered_table:
        st.code(plain_text, language=None)
    elif not image_data:
        st.caption("This output type is not displayed by the notebook viewer.")


def _read_notebook(raw: bytes) -> dict[str, Any]:
    notebook = json.loads(raw.decode("utf-8"))
    if not isinstance(notebook, dict) or not isinstance(notebook.get("cells"), list):
        raise ValueError("The uploaded file is not a valid notebook structure.")
    return notebook


def main() -> None:
    st.set_page_config(
        page_title="Home Credit Notebook Dashboard",
        page_icon="📊",
        layout="wide",
    )
    st.title("Home Credit Default Risk | Notebook Dashboard")
    st.write(
        "Upload the saved project notebook to browse its analysis, charts, and "
        "results. The dashboard displays saved outputs and never runs notebook code."
    )

    uploaded = st.file_uploader(
        "Choose the executed Jupyter notebook (.ipynb)",
        type=["ipynb"],
        max_upload_size=25,
    )
    show_code = st.checkbox("Show notebook code cells", value=False)

    if uploaded is None:
        st.info("Upload Final_Project.ipynb to view its saved content.")
        return

    if uploaded.size > MAX_UPLOAD_BYTES:
        st.error("The notebook is larger than the 25 MB upload limit.")
        return

    try:
        notebook = _read_notebook(uploaded.getvalue())
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        st.error(f"Could not read this notebook: {exc}")
        return

    cells = notebook["cells"]
    code_cells = [cell for cell in cells if cell.get("cell_type") == "code"]
    executed = sum(cell.get("execution_count") is not None for cell in code_cells)
    output_count = sum(len(cell.get("outputs", [])) for cell in code_cells)

    st.subheader(Path(uploaded.name).name)
    metric_columns = st.columns(3)
    metric_columns[0].metric("Notebook cells", len(cells))
    metric_columns[1].metric("Executed code cells", f"{executed} / {len(code_cells)}")
    metric_columns[2].metric("Saved outputs", output_count)

    if executed == 0:
        st.warning("This notebook has no saved execution results to display yet.")

    st.divider()
    for index, cell in enumerate(cells, start=1):
        cell_type = cell.get("cell_type")
        source = _as_text(cell.get("source"))

        if cell_type == "markdown":
            if source.strip():
                st.markdown(source)
            continue

        if cell_type != "code":
            continue

        if show_code and source.strip():
            with st.expander(f"Code cell {index}", expanded=False):
                st.code(source, language="python")

        for output in cell.get("outputs", []):
            _render_output(output)


if __name__ == "__main__":
    main()
