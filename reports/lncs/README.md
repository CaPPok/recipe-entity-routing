# Evaluating Adaptive Routing for Recipe Entity Extraction

The English paper source is [main.tex](main.tex). Build it from this directory with the saved tables and figures. To rebuild held-out artifacts on the experiment host, run `python -m scripts.heldout_tables` from the repository root. This command reads saved aggregates only. The source imports Member A's [dataset and preprocessing section](dataset_and_preprocessing.tex) and [dataset bibliography](dataset_sources.bib) unchanged. Keep the sibling `figures` directory with `lncs` so that image paths resolve.

Use the official Springer [LNCS template](https://www.overleaf.com/latex/templates/springer-lecture-notes-in-computer-science/kzwwpvhwnvfj) with `llncs.cls` and `splncs04.bst` installed. Do not adjust the template's text area or base font size. Run from the repository root on a TeX installation with those files available.

```powershell
Push-Location reports/lncs
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
Pop-Location
```

## Portable manuscript

The [held-out source archive](../lncs_heldout.zip) places `main.tex` at the root. It contains the manuscript, both bibliographies, all generated tables and the figures. Only figure paths are adjusted in the archive. To compile on Overleaf, start with the official Springer LNCS project, keep its class and bibliography style, and add the extracted archive contents. Set `main.tex` as the main document. Use pdfLaTeX and BibTeX. Review page breaks, floats, unresolved citations and any overfull boxes.

The [held-out reading copy](heldout_review.pdf) uses ReportLab 4.4.9 and Windows Times fonts. It simplifies equations and typesetting. Recreate it using `python -m scripts.reading_proof` with those extra dependencies. Tectonic on the experiment host lacks its default bundle and could not download it. This copy cannot serve as the official Springer submission. The prior [validation proof](reading_proof.pdf) and [validation archive](../lncs_source.zip) remain historical snapshots.

## Submission checks

Confirm the author names and affiliation, citations, resource attribution and AI disclosure. Verify the assignment and sample PDFs directly. This draft relied on the copies of their requirements and structural guidance in the repository. Keep the [pre-test procedural amendment](../../docs/protocol/test_lock.md) and all primary and supplementary operating points visible. Exclude private datasets, identifiers, raw predictions and review records from the paper upload.
