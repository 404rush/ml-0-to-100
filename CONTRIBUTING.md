# Contributing

Corrections are welcome, from a typing mistake to a clearer explanation. For a new project, open an issue first.

## Where things live

The pages in `docs/projects/` are the only source. The notebooks and `.py` files are generated from them, so never edit those by hand.

```bash
pip install -r requirements.txt -r requirements-site.txt
python scripts/build_notebooks.py --run 03   # run project 3 and refresh its outputs
python scripts/build_notebooks.py            # rebuild all starter notebooks and .py files
mkdocs serve                                 # look at the site on http://localhost:8000
```

The text at the top of `scripts/build_notebooks.py` explains how a page is read. Leave an `Output` block empty and the script fills it in.

## What a workbook contains

1. A table with what you build, what you learn, the data, the time and what comes before.
2. Days of about an hour, with tasks, hints and full solutions.
3. An explanation of each important method, parameter and decision.
4. A baseline, a fair comparison, and one look at the test set.
5. Common mistakes, questions with answers, limits, and a checklist.
6. The source and licence of the data.

## Rules

- A reader can finish alone. Nothing asks them to hand something in or wait for feedback.
- Explain a term before you use it.
- Use `print` for everything that should be seen, so that the code also works in a plain `.py` file.
- Never write an output by hand. Run the code.
- Everything that learns from data happens after the split and inside a pipeline.
- Put advanced topics in an optional part.
- Write short, plain sentences.

## Before a pull request

- [ ] The project runs from top to bottom without errors or warnings
- [ ] The text matches the numbers in the outputs
- [ ] `mkdocs build --strict` passes
- [ ] New data has a source and a licence in `data/README.md`

## Publish your own copy

1. Fork the repo. If your copy has another name or owner, run `python scripts/rename_repo.py owner/name`. It updates every link. Commit and push the changes.
2. Open **Settings > Pages** and set **Source** to **GitHub Actions**.
3. Run the *Site* workflow from the **Actions** tab, or push a change. On a fork, GitHub asks you to turn on workflows there first.
