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
#   make hindcast     run 1996-2026 Scotian Shelf hindcast one year at a time
#   make hindcast-dry-run  preview the yearly hindcast schedule without running
#   make gh-pages     publish the temperature animation to the gh-pages branch
#   make view         open the PDF
#   make clean        remove LaTeX and pandoc intermediates
#
# Requirements: Julia (for figures and tests), pandoc, and a LaTeX
# installation providing pdflatex (for the PDF target).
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
PDFENGINE  ?= pdflatex
JULIA      ?= julia

# GitHub Pages animation publication.
ANIM_SRC        ?= ../lakehouse/TethysFlow/scotian_shelf/outputs/hydrodynamic_temperature_animation.mp4
ANIM_NAME        = hydrodynamic_temperature_animation.mp4
ANIM_INDEX      ?= $(FIGDIR)/animation_index.html
GH_PAGES_REMOTE ?= origin
GH_PAGES_DIR    ?= .gh-pages
PAGES_BRANCH    ?= gh-pages

# Multi-year Scotian Shelf hindcast (1996-2026, one year per directory).
HINDCAST_YEARS  ?= 1996:2026
HINDCAST_CONFIG ?= configs/scotian_shelf_hindcast.toml
HINDCAST_OUT    ?= ../lakehouse/TethysFlow/scotian_shelf_hindcast
HINDCAST_FLAGS  ?=

PANDOC_COMMON = --from=markdown+tex_math_dollars+tex_math_single_backslash --citeproc --bibliography=$(BIB)
PANDOC_PDF    = $(PANDOC_COMMON) --standalone --pdf-engine=$(PDFENGINE) --listings
PANDOC_HTML   = $(PANDOC_COMMON) --standalone --to=html5 --mathjax --embed-resources

.PHONY: all figures pdf html docx epub test instantiate hindcast hindcast-dry-run gh-pages view clean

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

# ---- Multi-year Scotian Shelf hindcast (1996-2026) --------------------------

hindcast:
	$(JULIA) --project=$(PROJECT) scripts/run_scotian_shelf_hindcast.jl \
		--config=$(HINDCAST_CONFIG) \
		--output-root=$(HINDCAST_OUT) \
		--years=$(HINDCAST_YEARS) $(HINDCAST_FLAGS)

hindcast-dry-run:
	$(JULIA) --project=$(PROJECT) scripts/run_scotian_shelf_hindcast.jl \
		--config=$(HINDCAST_CONFIG) \
		--output-root=$(HINDCAST_OUT) \
		--years=$(HINDCAST_YEARS) $(HINDCAST_FLAGS) --dry-run

# ---- Animation publication --------------------------------------------------
# Publishes the hydrodynamic temperature animation, viewer index.html, and
# .nojekyll to gh-pages using a temporary git worktree so the main working tree
# never leaves its current branch.

ifeq ($(OS),Windows_NT)
gh-pages:
	powershell -NoProfile -Command "$$ErrorActionPreference = 'Stop'; if (-not (Test-Path -LiteralPath '$(ANIM_SRC)')) { throw 'Missing $(ANIM_SRC).' }; if (-not (Test-Path -LiteralPath '$(ANIM_INDEX)')) { throw 'Missing $(ANIM_INDEX).' }; git ls-remote --exit-code --heads '$(GH_PAGES_REMOTE)' '$(PAGES_BRANCH)' *> $$null; $$rc = $$LASTEXITCODE; if ($$rc -ne 0 -and $$rc -ne 2) { throw ('git ls-remote failed with exit code ' + $$rc) }; if (Test-Path '$(GH_PAGES_DIR)') { Remove-Item -Recurse -Force '$(GH_PAGES_DIR)' }; git worktree prune; if ($$rc -eq 0) { git fetch '$(GH_PAGES_REMOTE)' '$(PAGES_BRANCH)'; if ($$LASTEXITCODE -ne 0) { exit $$LASTEXITCODE }; git worktree add --force --detach '$(GH_PAGES_DIR)' '$(GH_PAGES_REMOTE)/$(PAGES_BRANCH)' } else { git show-ref --verify --quiet 'refs/heads/$(PAGES_BRANCH)'; if ($$LASTEXITCODE -eq 0) { git worktree add --force '$(GH_PAGES_DIR)' '$(PAGES_BRANCH)' } else { Write-Host 'Creating orphan $(PAGES_BRANCH) branch'; git worktree add --force --orphan -b '$(PAGES_BRANCH)' '$(GH_PAGES_DIR)' } }; if ($$LASTEXITCODE -ne 0) { exit $$LASTEXITCODE }; Copy-Item -Force -LiteralPath '$(ANIM_SRC)' -Destination '$(GH_PAGES_DIR)/$(ANIM_NAME)'; Copy-Item -Force -LiteralPath '$(ANIM_INDEX)' -Destination '$(GH_PAGES_DIR)/index.html'; if (-not (Test-Path '$(GH_PAGES_DIR)/.nojekyll')) { New-Item -ItemType File -Path '$(GH_PAGES_DIR)/.nojekyll' | Out-Null }; Push-Location '$(GH_PAGES_DIR)'; git add 'index.html' '$(ANIM_NAME)' '.nojekyll'; git diff --cached --quiet; if ($$LASTEXITCODE -ne 0) { git commit -m 'Publish TethysFlow hydrodynamic temperature animation'; if ($$LASTEXITCODE -ne 0) { Pop-Location; exit $$LASTEXITCODE } }; git push '$(GH_PAGES_REMOTE)' 'HEAD:$(PAGES_BRANCH)'; $$pushRc = $$LASTEXITCODE; Pop-Location; git worktree remove --force '$(GH_PAGES_DIR)'; exit $$pushRc"
else
gh-pages:
	@test -f '$(ANIM_SRC)' || { echo 'Missing $(ANIM_SRC).' >&2; exit 1; }
	@test -f '$(ANIM_INDEX)' || { echo 'Missing $(ANIM_INDEX).' >&2; exit 1; }
	@git ls-remote --exit-code --heads $(GH_PAGES_REMOTE) $(PAGES_BRANCH) >/dev/null 2>&1; rc=$$?; \
	if [ $$rc -eq 0 ]; then \
	  git fetch $(GH_PAGES_REMOTE) $(PAGES_BRANCH) || exit $$?; \
	  rm -rf $(GH_PAGES_DIR); git worktree prune; \
	  git worktree add --force --detach $(GH_PAGES_DIR) $(GH_PAGES_REMOTE)/$(PAGES_BRANCH) || exit $$?; \
	elif [ $$rc -eq 2 ]; then \
	  rm -rf $(GH_PAGES_DIR); git worktree prune; \
	  if git show-ref --verify --quiet refs/heads/$(PAGES_BRANCH); then \
	    git worktree add --force $(GH_PAGES_DIR) $(PAGES_BRANCH) || exit $$?; \
	  else \
	    echo "Creating orphan $(PAGES_BRANCH) branch"; \
	    git worktree add --force --orphan -b $(PAGES_BRANCH) $(GH_PAGES_DIR) || exit $$?; \
	  fi; \
	else \
	  echo "git ls-remote failed with exit code $$rc" >&2; exit $$rc; \
	fi
	@cp -f '$(ANIM_SRC)' '$(GH_PAGES_DIR)/$(ANIM_NAME)'
	@cp -f '$(ANIM_INDEX)' '$(GH_PAGES_DIR)/index.html'
	@touch '$(GH_PAGES_DIR)/.nojekyll'
	@cd $(GH_PAGES_DIR) && git add index.html $(ANIM_NAME) .nojekyll && \
	  (git diff --cached --quiet || git commit -m "Publish TethysFlow hydrodynamic temperature animation") && \
	  git push $(GH_PAGES_REMOTE) HEAD:$(PAGES_BRANCH)
	@git worktree remove --force $(GH_PAGES_DIR)
endif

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
