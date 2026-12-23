# =============================================================================
# TethysFlow manuscript and package build
#
#   make              regenerate figures and build TethysFlow.pdf
#   make figures      regenerate all manuscript figures in media/
#   make pdf          build TethysFlow.pdf
#   make html         build a standalone HTML version
#   make docx         build a Word version
#   make epub         build an EPUB version
#   make test         run the Julia test suite
#   make instantiate  instantiate the Julia project environment
#   make view         open the PDF
#   make clean        remove LaTeX and pandoc intermediates
#
# Requirements: Julia (for figures and tests), pandoc, and a LaTeX
# installation providing xelatex (for the PDF target).
# =============================================================================

PAPER       = TethysFlow
MD          = $(PAPER).md
PDF         = $(PAPER).pdf
HTML        = $(PAPER).html
DOCX        = $(PAPER).docx
EPUB        = $(PAPER).epub
BIB         = references.bib
FIGDIR      = media
FIG_SCRIPT  = $(FIGDIR)/generate_figures.jl
PROJECT    ?= .
FIG_PROJECT ?= $(PROJECT)

PANDOC     ?= pandoc
PDFENGINE  ?= xelatex
JULIA      ?= julia

PANDOC_COMMON = --from=markdown+tex_math_dollars+tex_math_single_backslash --citeproc --bibliography=$(BIB)
PANDOC_PDF    = $(PANDOC_COMMON) --standalone --pdf-engine=$(PDFENGINE) --syntax-highlighting=none
PANDOC_HTML   = $(PANDOC_COMMON) --standalone --to=html5 --mathjax --embed-resources

.PHONY: all figures pdf html docx epub test instantiate view clean

all: pdf

# ---- Figures and documents --------------------------------------------------

# Figures are regenerated before the PDF so that the manuscript never embeds
# stale images. The Julia script is idempotent.
figures:
	$(JULIA) --project=$(FIG_PROJECT) $(FIG_SCRIPT)

pdf: $(PDF)
html: $(HTML)
docx: $(DOCX)
epub: $(EPUB)

$(PDF): $(MD) $(BIB) figures
	$(PANDOC) $(MD) $(PANDOC_PDF) --output=$(PDF)

$(HTML): $(MD) $(BIB)
	$(PANDOC) $(MD) $(PANDOC_HTML) --output=$(HTML)

$(DOCX): $(MD) $(BIB)
	$(PANDOC) $(MD) $(PANDOC_COMMON) --to=docx --output=$(DOCX)

$(EPUB): $(MD) $(BIB)
	$(PANDOC) $(MD) $(PANDOC_COMMON) --to=epub --toc --output=$(EPUB)

# ---- Environment and tests --------------------------------------------------

instantiate:
	$(JULIA) --project=$(PROJECT) -e "using Pkg; Pkg.instantiate()"

test:
	$(JULIA) --project=$(PROJECT) -e "using Pkg; Pkg.test()"

# ---- Utilities --------------------------------------------------------------

ifeq ($(OS),Windows_NT)
view: $(PDF)
	powershell -NoProfile -Command "Start-Process '$(PDF)'"

clean:
	powershell -NoProfile -Command "Remove-Item -Force -ErrorAction SilentlyContinue *.aux, *.bbl, *.bcf, *.blg, *.log, *.out, *.run.xml, *.spl, *.toc, *.lof, *.lot, *.fls, *.fdb_latexmk"
else
view: $(PDF)
	xdg-open $(PDF)

clean:
	rm -f *.aux *.bbl *.bcf *.blg *.log *.out *.run.xml *.spl *.toc *.lof *.lot *.fls *.fdb_latexmk
endif
