"""Build the report from the executed notebook and written-answer source."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import subprocess
import unicodedata

import fitz
import nbformat
from nbconvert import LatexExporter
from nbconvert.writers import FilesWriter

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "tmp" / "pdfs" / "latex_report"
OUTPUT = ROOT / "HW5_Report.pdf"
NOTEBOOK = ROOT / "HW5.ipynb"
WRITTEN = ROOT / "hw5_written.tex"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(text):
    compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
    return compact.replace("\u21aa", "").replace("\u2423", "")


def compile_latex(path):
    for run in range(2):
        result = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error", path.name],
            cwd=BUILD, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=180,
        )
        (BUILD / f"{path.stem}_xelatex_{run + 1}.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(result.stdout[-7000:] + result.stderr[-2000:])
    return path.with_suffix(".pdf")


def export_notebook():
    nb = nbformat.read(NOTEBOOK, as_version=4)
    nbformat.validate(nb)
    for cell in nb.cells:
        if cell.cell_type == "code":
            assert cell.execution_count is not None
            assert not any(o.output_type == "error" for o in cell.outputs)
    # Keep notebook content unchanged while using a consistent print heading hierarchy.
    section = ""
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            if cell.source.startswith("# "):
                section = cell.source.splitlines()[0]
            if section in {"# Part I: Data loading", "# Kaggle submission"}:
                cell.source = re.sub(r"^### ", "## ", cell.source, flags=re.MULTILINE)
            cell.source = re.sub(r"^(#{2,3}) \d+\.\s+", r"\1 ", cell.source, flags=re.MULTILINE)
    exporter = LatexExporter()
    resources = {"metadata": {"name": "HW5"}, "unique_key": "HW5", "output_files_dir": "HW5_files"}
    latex, resources = exporter.from_notebook_node(nb, resources=resources)
    # Result tables fit on one page; keep their native output boxes together.
    latex = latex.replace(
        r"\begin{tcolorbox}[breakable, size=fbox, boxrule=.5pt",
        r"\begin{tcolorbox}[size=fbox, boxrule=.5pt",
    )
    # Latin Modern lacks the terminal progress-bar block; use an ASCII bar in print.
    latex = latex.replace("\u2588", "#")
    if r"\date{" not in latex:
        latex = latex.replace(r"\begin{document}", "\\date{November 28, 2026}\n\\begin{document}", 1)
    else:
        latex = latex.replace(r"\date{\today}", r"\date{November 28, 2026}")
    # Start the download cell, score record, and reference together.
    download_heading = r"\subsection{Download the CSV}"
    latex = latex.replace(download_heading, "\\clearpage\n" + download_heading, 1)
    tex_path = Path(FilesWriter(build_directory=str(BUILD)).write(latex, resources, notebook_name="HW5"))
    pdf_path = compile_latex(tex_path)
    with fitz.open(pdf_path) as pdf:
        # Page numbers can occur inside a wrapped output line across a page break.
        text = "\n".join(page.get_text(clip=fitz.Rect(0, 0, page.rect.width, page.rect.height - 55)) for page in pdf)
        compact = normalized(text)
        missing_code = [line for cell in nb.cells if cell.cell_type == "code"
                        for line in cell.source.splitlines()
                        if line.strip() and normalized(line) not in compact]
        missing_metrics = [line for cell in nb.cells for output in cell.get("outputs", [])
                           if output.output_type == "stream"
                           for line in output.text.splitlines()
                           if "val_macro_f1=" in line and normalized(line) not in compact]
        expected_images = sum("image/png" in output.get("data", {}) for cell in nb.cells for output in cell.get("outputs", []))
        actual_images = sum(len(page.get_images()) for page in pdf)
        stats = {
            "pages": len(pdf), "cells": len(nb.cells),
            "code_cells": sum(cell.cell_type == "code" for cell in nb.cells),
            "expected_images": expected_images, "actual_images": actual_images,
            "missing_code": missing_code, "missing_metrics": missing_metrics,
        }
        (BUILD / "export_checks.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        assert not missing_code, f"Code omitted from export: {missing_code}"
        assert not missing_metrics, f"Metrics omitted from export: {missing_metrics}"
        assert actual_images >= expected_images
    print(f"Exported all notebook code and metrics to {stats['pages']} pages.", flush=True)
    return pdf_path, stats


def build_contacts(pdf):
    for start in range(0, len(pdf), 6):
        with fitz.open() as contact:
            sheet = contact.new_page(width=900, height=1740)
            for offset, page_index in enumerate(range(start, min(start + 6, len(pdf)))):
                col, row = offset % 2, offset // 2
                box = fitz.Rect(col * 450 + 8, row * 580 + 22, (col + 1) * 450 - 8, (row + 1) * 580 - 6)
                sheet.show_pdf_page(box, pdf, page_index)
                sheet.insert_text((col * 450 + 12, row * 580 + 15), f"Page {page_index + 1}", fontsize=10)
            sheet.get_pixmap(matrix=fitz.Matrix(1, 1)).save(BUILD / f"contact_{start // 6 + 1:02d}.png")


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    sources = [NOTEBOOK, ROOT / "HW5_Code.zip", ROOT / "submission_final.csv"]
    before = {str(path): digest(path) for path in sources}
    notebook_pdf, stats = export_notebook()
    written_tex = BUILD / WRITTEN.name
    shutil.copy2(WRITTEN, written_tex)
    written_pdf = compile_latex(written_tex)

    result = fitz.open()
    with fitz.open(written_pdf) as written:
        result.insert_pdf(written, from_page=0, to_page=0)
        with fitz.open(notebook_pdf) as programming:
            result.insert_pdf(programming)
        written_start = len(result) + 1
        result.insert_pdf(written, from_page=1)

    bookmarks = [[1, "Cover", 1], [1, "Programming Exercises", 2]]
    headings = [
        ("Part I: Data loading", "Part I: Data loading"),
        ("Part II: Multilayer perceptrons", "Part II: Multilayer perceptrons"),
        ("Part III: Convolutional neural networks", "Part III: CNNs"),
        ("(g) Structural modification: BlurPool", "CNN (g): BlurPool"),
        ("Kaggle submission", "Kaggle submission"),
        ("Submission record", "Kaggle scores"),
        ("References", "References"),
    ]
    for needle, title in headings:
        for index in range(1, written_start - 1):
            if needle in result[index].get_text():
                bookmarks.append([2, title, index + 1])
                break
    bookmarks.append([1, "Written Exercises: Question 1(a)-(b)", written_start])
    result.set_toc(bookmarks)

    for index in range(1, len(result)):
        page = result[index]
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    box = fitz.Rect(span["bbox"])
                    if box.y0 > page.rect.height - 55 and span["text"].strip().isdigit():
                        page.add_redact_annot(box + (-2, -1, 2, 1), fill=(1, 1, 1))
        page.apply_redactions()
        page.insert_textbox(
            fitz.Rect(40, page.rect.height - 29, page.rect.width - 40, page.rect.height - 12),
            str(index), fontname="helv", fontsize=8, align=1, color=(0.35, 0.40, 0.45),
        )
    result.set_metadata({
        "title": "Homework 5: Programming and Written Exercises",
        "author": "",
        "subject": "CS5785 / ORIE5750 / ECE5414; latest public Macro-F1 0.42241",
    })
    result.save(OUTPUT, garbage=4, deflate=True)
    result.close()

    with fitz.open(OUTPUT) as report:
        assert not report.metadata.get("author")
        for index, page in enumerate(report):
            assert page.get_text().strip(), f"Empty page {index + 1}"
            page.get_pixmap(matrix=fitz.Matrix(1.25, 1.25)).save(BUILD / f"page_{index + 1:02d}.png")
        build_contacts(report)
        manifest = {
            "pages": len(report), "written_start_page": written_start,
            "report": str(OUTPUT), "notebook_export": stats,
            "source_hashes": before, "bookmarks": report.get_toc(),
        }
    assert before == {str(path): digest(path) for path in sources}, "Source files changed"
    (BUILD / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"pages": manifest["pages"], "written_start_page": written_start, "report": str(OUTPUT)}), flush=True)


if __name__ == "__main__":
    main()
