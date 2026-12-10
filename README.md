# pdf2epub

Self-hosted web app that turns PDFs (scientific articles in particular) into reflowable EPUBs for e-readers.

[marker](https://github.com/datalab-to/marker) extracts the text, layout and OCR. The app then rebuilds the document structure: headings, footnotes, figures with captions, tables, lists, quotations, math and references. Each conversion produces two files:

- `.kepub.epub` for Kobo devices
- `.epub` for every other reader

## Run

```sh
docker compose up -d
```

Then open <http://localhost:7860>. You need an NVIDIA GPU with the container toolkit installed. Without a GPU, the app falls back to CPU for PDFs that have a text layer.

Volumes:

- `./library`: cached extractions, edits and outputs, keyed by file hash
- `./model_cache`: model weights

## Use

- **Wizard**: upload a PDF, review and edit the Markdown, then build the EPUB.
- **From Markdown**: on the Upload tab, upload a `.md` file (along with the images it references, if any) or open an empty editor and paste your text. Then edit and build as usual. The title comes from the YAML front matter (with author, date and so on), else from the first `# heading`. These sessions are temporary and are deleted after a day.
- **Bulk Convert**: upload several PDFs and get the EPUBs straight away, plus a zip of all of them. This skips the edit step. Edits you saved earlier in the wizard are still applied.

Repeat runs of the same PDF reuse the cached extraction. Only one marker run happens at a time; other jobs queue first come, first served.

## Configuration

Set these as environment variables in `docker-compose.yml`.

| Variable | Default | Purpose |
|---|---|---|
| `CPU_FALLBACK` | `auto` | `auto` (CPU only for PDFs with a text layer), `always`, `never` |
| `GPU_WAIT_TIMEOUT_S` | `900` | How long to wait for a busy GPU |
| `GPU_SAFETY_MARGIN_GB` | `1.0` | VRAM left free for other processes |
| `MARKER_BASE_VRAM_GB` | `3.5` | marker's base VRAM use; tune it from the "GPU peak" log line |
| `MARKER_CPU_THREADS` | half the cores | CPU threads for marker |
| `MATH_RENDER` | `svg` | `svg` (works on all readers) or `mathml` |

## Development

- `app.py`: Gradio UI, job queue, marker runs
- `structure.py`: turns marker's JSON into Pandoc Markdown
- `pdfanalysis.py`: reads the PDF text layer and geometry
- `epubbuild.py`, `mathrender.py`, `epub.css`: EPUB output
- `gpu.py`: GPU probing and batch sizing

Changes to `structure.py` require bumping `STRUCTURE_VERSION` in `app.py`, so cached documents are restructured.

### Regression corpus

Every document in the library doubles as a test case: marker's JSON and the PDF are already there, so the corpus grows with every upload. Approved snapshots of the structure step's output are kept in `library/.regress/<hash>/` (the app ignores that folder). Run the check from a checkout, in the image, against the running app's library:

```sh
docker run --rm --volumes-from pdf-to-epub-gpu -v "$PWD:/src" -w /src \
    --entrypoint /venv/bin/python ghcr.io/gymnae/pdf2epub tests/regress.py run
```

- `run` converts every document again with the checkout's code and shows changed paragraphs word by word, plus changed stats, titles and image sizes. Documents uploaded since the last run are listed as `NEW`.
- `accept <case>` (hash prefix or part of the file name), `accept --new` or `accept --all` makes the current output the snapshot. Snapshots are a baseline, not ground truth: accept a change when the output got better.
- `skip <case>` leaves a document out, `list` shows every document and its state.

Run it before every change to `structure.py` or `pdfanalysis.py`.

To check that the built image works:

```sh
docker run --rm --entrypoint /venv/bin/python ghcr.io/gymnae/pdf2epub selftest.py
```

GitHub Actions builds and publishes the image (`.github/workflows/docker.yml`).
