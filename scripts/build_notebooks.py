"""Build the notebooks and .py files from the workbook pages.

The Markdown in docs/projects is the only place the text and code live.
Everything in notebooks/ and solutions/ is generated from it.

    python scripts/build_notebooks.py             starter notebooks and .py files
    python scripts/build_notebooks.py --run       also run every solution, save the
                                                  solution notebooks, and refresh the
                                                  Output blocks and figures in docs/
    python scripts/build_notebooks.py --run 02    only project 02

How a page is read:
  - a ```python block is a code cell, run in page order
  - a ```python block inside <details> with the summary "Solution" is the answer
    to a task. The starter notebook gets an empty cell in its place
  - a ```text title="Output" block after a code block holds what it prints
  - an image from assets/figures after a code block is the chart it draws
  - <!-- skip --> on the line before a block leaves it out of the notebooks
  - <!-- file: app/app.py --> does the same and copies that file into the block
  - <!-- cells: A | B --> gives the starter notebook a heading and an empty cell for each part
  - text and code between <!-- answers --> and <!-- end answers --> stay out of the starter

Exit code 1 means that a project crashed. The others still run.
Exit code 2 means that a warning needs attention. Notices about changes in future
library versions are printed and do not count as a failure.

A task has to name everything from its answer that later code relies on. The script
checks this and prints a warning for each name that is missing.
"""

import argparse
import ast
import base64
import builtins
import os
import re
import sys
from pathlib import Path

import nbformat
from nbclient.exceptions import CellExecutionError
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parent.parent
PAGES = ROOT / "docs" / "projects"
REPO = "404rush/ml-0-to-100"
OWNER, NAME = REPO.split("/")
SITE = f"https://{OWNER}.github.io/{NAME}/"
RAW_DATA = f"https://raw.githubusercontent.com/{REPO}/main/data/"

# A library says that something will change in a later version. The code still works.
CHANGES_AHEAD = {"FutureWarning", "DeprecationWarning", "PendingDeprecationWarning"}

FENCE = re.compile(r"^```(\w*)\s*(.*)$")
FIGURE = re.compile(r"^!\[.*\]\(\.\./assets/figures/((?!p09-app)[\w.-]+)\)$")


def read_blocks(text):
    """Split a page into text, code, output, figure and details markers."""
    lines = text.splitlines()
    blocks = []
    buffer = []
    summary = None
    skip = False
    i = 0

    def flush():
        if "\n".join(buffer).strip():
            blocks.append({"kind": "text", "body": "\n".join(buffer).strip("\n"), "summary": summary})
        buffer.clear()

    while i < len(lines):
        line = lines[i]
        fence = FENCE.match(line)
        marker = re.match(r"^<!-- (cells: .+|answers|end answers) -->$", line)
        if marker:
            flush()
            blocks.append({"kind": "marker", "body": marker[1], "summary": None})
            i += 1
            continue
        if line.startswith("<details"):
            flush()
            summary = re.sub("<.*?>", "", lines[i + 1]).strip()
            i += 2
            continue
        if line.startswith("</details>"):
            flush()
            blocks.append({"kind": "end", "summary": summary})
            summary = None
            i += 1
            continue
        if line.strip() == "<!-- skip -->" or line.startswith("<!-- file:"):
            skip = True
            i += 1
            continue
        if fence:
            start = i
            i += 1
            while not lines[i].startswith("```"):
                i += 1
            body = "\n".join(lines[start + 1 : i])
            is_output = fence[1] == "text" and "Output" in fence[2]
            if (fence[1] == "python" and not skip) or is_output:
                flush()
                blocks.append({"kind": "output" if is_output else "code", "body": body,
                               "summary": summary, "start": start, "end": i})
            else:
                buffer.extend(lines[start : i + 1])
            skip = False
            i += 1
            continue
        figure = FIGURE.match(line)
        if figure:
            flush()
            blocks.append({"kind": "figure", "file": figure[1], "summary": summary, "start": i, "end": i})
            i += 1
            continue
        buffer.append(line)
        i += 1
    flush()
    return blocks


def copy_files(text):
    """Fill the blocks marked <!-- file: ... --> with the current file."""
    def fill(match):
        body = (ROOT / match[1]).read_text(encoding="utf-8").rstrip("\n")
        return f"<!-- file: {match[1]} -->\n{match[2]}\n{body}\n```"
    return re.sub(r"<!-- file: (\S+) -->\n(```\w*)\n.*?```", fill, text, flags=re.S)


def stored_names(node):
    """Names that a statement creates, without looking inside functions."""
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {(alias.asname or alias.name).split(".")[0] for alias in node.names}
    found = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    return found


def needed_names(code):
    """Names that a block uses but does not create itself, and names it creates."""
    known = set()
    needed = set()
    for statement in ast.parse(code).body:
        used = {n.id for n in ast.walk(statement) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
        local = {n.arg for n in ast.walk(statement) if isinstance(n, ast.arg)}
        local |= {n.id for n in ast.walk(statement) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
                  and not isinstance(statement, (ast.Assign, ast.AugAssign))}
        local |= {n.id for part in ast.walk(statement) if isinstance(part, ast.comprehension)
                  for n in ast.walk(part.target) if isinstance(n, ast.Name)}
        if isinstance(statement, ast.FunctionDef):
            local.add(statement.name)
        needed |= used - local - known - set(dir(builtins))
        known |= stored_names(statement)
    return needed, known


def check_names(blocks, page):
    """A task must name everything from its answer that later code relies on."""
    problems = []
    given = set()
    from_task = {}
    columns = {}
    task = text = ""
    for block in blocks:
        if block["kind"] == "text" and not block["summary"]:
            for part in re.split(r"(?=^#{2,3} )", block["body"], flags=re.M):
                heading = re.match(r"#{2,3} (.+)", part)
                if heading:
                    task, text = heading[1], part
                else:
                    text += part
        if block["kind"] != "code":
            continue
        needed, created = needed_names(block["body"])
        words = {n.value for n in ast.walk(ast.parse(block["body"]))
                 if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        for column in sorted(words & set(columns)):
            source, named = columns[column]
            if source != task and not named:
                problems.append(f"{page.stem}, {source}: say that later code uses the column {column} ({task})")
        for name in sorted(needed & set(from_task)):
            source, named, imported = from_task[name]
            if source == task:
                continue
            if imported:
                problems.append(f"{page.stem}, {task}: import {name} here, it only comes from the answer to {source}")
            elif not named:
                problems.append(f"{page.stem}, {source}: say that later code uses {name} ({task})")
        imports = {name for part in ast.parse(block["body"]).body
                   if isinstance(part, (ast.Import, ast.ImportFrom)) for name in stored_names(part)}
        for name in created:
            if block["summary"]:
                if name not in given or name in ("X_train", "X_test", "y_train", "y_test"):
                    named = re.search(rf"`[^`\n]*\b{re.escape(name)}\b[^`\n]*`", text)
                    from_task[name] = (task, bool(named), name in imports)
            else:
                given.add(name)
                from_task.pop(name, None)
        for part in ast.walk(ast.parse(block["body"])):
            if isinstance(part, ast.Subscript) and isinstance(part.ctx, ast.Store) \
                    and isinstance(part.slice, ast.Constant) and isinstance(part.slice.value, str):
                column = part.slice.value
                if not block["summary"]:
                    columns.pop(column, None)
                elif column not in columns:
                    columns[column] = (task, f"`{column}`" in text)
    return problems


def is_solution(block):
    return (block["summary"] or "").startswith("Solution")


def notebook_text(text):
    """Prepare page text for a notebook: full links, and prices that stay prices."""
    def swap(match):
        target = match[1]
        if re.match(r"^(https?:|#|mailto:)", target):
            return match[0]
        page = (PAGES / target.split("#")[0]).resolve().relative_to(ROOT / "docs")
        anchor = "#" + target.split("#")[1] if "#" in target else ""
        path = str(page)
        if path.endswith(".md"):
            path = "" if path == "index.md" else path[:-3] + "/"
        return f"]({SITE}{path}{anchor})"
    text = re.sub(r"\]\(([^)\s]+)\)", swap, text)
    # Jupyter reads "$10 ... $" as a formula, so prices need a backslash
    parts = re.split(r"(```.*?```|`[^`\n]*`)", text, flags=re.S)
    parts[::2] = [re.sub(r"(?<![\\$])\$(?=\d)", r"\\$", part) for part in parts[::2]]
    return "".join(parts)


def drop_front_matter(text):
    return re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.S)


def starter(blocks, page):
    cells = []
    placed = False
    details = []
    hidden = False
    link = f"{SITE}projects/{page.stem}/"
    has_code = set()
    for number, block in enumerate(blocks):
        if block["kind"] == "code" and block["summary"]:
            has_code.add(next(n for n in range(number, len(blocks)) if blocks[n]["kind"] == "end"))
    for number, block in enumerate(blocks):
        summary = block["summary"]
        if block["kind"] == "marker":
            if block["body"].startswith("cells: "):
                for name in block["body"][7:].split(" | "):
                    cells.append(new_markdown_cell(f"### {name}\n\nWrite your notes here."))
                    cells.append(new_code_cell("# Your code here\n"))
            elif block["body"] == "answers":
                hidden = True
                cells.append(new_markdown_cell(f"The solution is on the [project page]({link}). "
                                               "Finish your own version first."))
            else:
                hidden = False
            continue
        if hidden:
            continue
        end = next((n for n in range(number, len(blocks)) if blocks[n]["kind"] == "end"), None)
        if summary and is_solution(block) and end in has_code:
            if block["kind"] == "code" and not placed:
                cells.append(new_code_cell("# Your code here\n"))
                placed = True
            if block["kind"] == "end":
                placed = False
            continue
        if summary:
            if block["kind"] == "end":
                body = "\n\n".join(details)
                if summary.startswith(("Solution", "Answer")):
                    if '```python\n"""' in body:  # the answer is a whole file
                        cells.append(new_markdown_cell("*Write this one as a file on your computer.*"))
                    else:
                        cells.append(new_markdown_cell("*Double-click here and write your answer.*"))
                        if "```python" in blocks[max(0, number - 2)]["body"]:
                            cells.append(new_code_cell("# Your code here\n"))
                cells.append(new_markdown_cell(f"<details>\n<summary>{summary}</summary>\n\n{body}\n\n</details>"))
                details = []
            elif block["kind"] == "text":
                details.append(notebook_text(block["body"]))
            elif block["kind"] == "code":
                details.append(f"```python\n{block['body']}\n```")
            continue
        if block["kind"] == "text":
            cells.append(new_markdown_cell(notebook_text(block["body"])))
        elif block["kind"] == "code":
            cells.append(new_code_cell(block["body"]))
    note = (f"> This is the starter notebook. Write your code in the empty cells. "
            f"The answers are in the [workbook page]({link}) and in the "
            f"[solution notebook](https://github.com/{REPO}/blob/main/solutions/{page.stem}.ipynb).")
    cells.insert(1, new_markdown_cell(note))
    return cells


def full(blocks):
    cells = []
    for number, block in enumerate(blocks):
        if block["kind"] == "text":
            body = notebook_text(block["body"])
            if block["summary"]:
                body = f"**{block['summary']}**\n\n{body}"
            cells.append(new_markdown_cell(body))
        elif block["kind"] == "code":
            cell = new_code_cell(block["body"])
            cell.metadata["block"] = number
            cells.append(cell)
    return cells


def script(blocks, page):
    parts = [f'"""Every code block from docs/projects/{page.name}, in order.\n\n'
             f'Generated by scripts/build_notebooks.py. Edit the page, not this file.\n"""']
    for block in blocks:
        if block["kind"] == "text":
            for heading in re.findall(r"^#{2,3} (.+)$", block["body"], flags=re.M):
                parts.append(f"# %% {heading}")
        elif block["kind"] == "code":
            parts.append(block["body"])
    return "\n\n".join(parts) + "\n"


def notebook(cells):
    for number, cell in enumerate(cells):
        cell["id"] = f"cell-{number:03d}"
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


def run(page, text, blocks):
    from nbclient import NotebookClient

    nb = notebook(full(blocks))
    local = (ROOT / "data").as_posix() + "/"
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.source = cell.source.replace(RAW_DATA, local)
    prelude = ("import sys, matplotlib\n"
               f"sys.path.insert(0, {str(ROOT / 'scripts')!r})\n"
               "import offline\n"
               "%matplotlib inline\n"
               "matplotlib.rcParams['figure.dpi'] = 110\n")
    nb.cells.insert(0, new_code_cell(prelude))
    work = ROOT / ".build"
    work.mkdir(exist_ok=True)
    NotebookClient(nb, timeout=1800, kernel_name="python3", extra_arguments=["--log-level=ERROR"],
                   resources={"metadata": {"path": str(work)}}).execute()
    nb.cells.pop(0)

    lines = text.splitlines()
    edits = []
    problems = []
    notices = []
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        cell.source = cell.source.replace(local, RAW_DATA)
        number = cell.metadata.pop("block")
        cell.metadata.pop("execution", None)
        printed = "".join(o.text for o in cell.outputs if o.output_type == "stream" and o.name == "stdout")
        noise = "".join(o.text for o in cell.outputs if o.output_type == "stream" and o.name == "stderr")
        charts = [o.data["image/png"] for o in cell.outputs if "image/png" in o.get("data", {})]
        if noise:
            place = f"{page.stem}, block at line {blocks[number]['start'] + 1}"
            kinds = set(re.findall(r"(\w+Warning): ", noise))
            if kinds and kinds <= CHANGES_AHEAD:
                message = re.search(r"\w+Warning: .+", noise)[0]
                notices.append(f"{place}: {message[:300]}")
            else:
                problems.append(f"{place}: {noise.strip()[:300]}")
        for after in blocks[number + 1 : number + 4]:
            if after["kind"] in ("text", "code", "end"):
                break
            if after["kind"] == "figure":
                if not charts:
                    problems.append(f"{page.stem}: no chart for {after['file']}")
                    continue
                target = ROOT / "docs" / "assets" / "figures" / after["file"]
                target.write_bytes(base64.b64decode(charts.pop(0)))
            if after["kind"] == "output":
                clean = "\n".join(part.rstrip() for part in printed.rstrip().splitlines())
                edits.append((after["start"], after["end"], clean))
    for start, end, body in sorted(edits, reverse=True):
        lines[start + 1 : end] = body.splitlines()
    page.write_text("\n".join(lines) + "\n", encoding="utf-8")
    nbformat.write(nb, ROOT / "solutions" / f"{page.stem}.ipynb")
    return problems, notices


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("only", nargs="*", help="project numbers, for example 02 05")
    parser.add_argument("--run", action="store_true", help="run the solutions and refresh the outputs")
    args = parser.parse_args()

    github = bool(os.environ.get("GITHUB_ACTIONS"))
    crashes = []
    problems = []
    notices = []
    for page in sorted(PAGES.glob("[0-9][0-9]-*.md")):
        if args.only and page.stem[:2] not in args.only:
            continue
        text = copy_files(page.read_text(encoding="utf-8"))
        page.write_text(text, encoding="utf-8")
        blocks = read_blocks(drop_front_matter(text))
        problems += check_names(blocks, page)
        nbformat.write(notebook(starter(blocks, page)), ROOT / "notebooks" / f"{page.stem}.ipynb")
        (ROOT / "solutions" / f"{page.stem}.py").write_text(script(blocks, page), encoding="utf-8")
        if args.run:
            print("running", page.stem, flush=True)
            front = len(text) - len(drop_front_matter(text))
            head, body = text[:front], text[front:]
            body_blocks = read_blocks(body)
            try:
                found, soon = run(page, body, body_blocks)
            except CellExecutionError as error:
                print(error, flush=True)
                crashes.append(f"{page.stem} crashed: {error.ename}: {str(error.evalue)[:300]}")
                continue
            page.write_text(head + page.read_text(encoding="utf-8"), encoding="utf-8")
            problems += found
            notices += soon
    # On GitHub, "::notice::" puts the line on the page of the run
    prefix = "::notice::" if github else "NOTICE "
    for notice in notices:
        print(prefix + notice)
    for problem in problems:
        print(("::warning::" if github else "WARNING ") + problem)
    for crash in crashes:
        print(("::error::" if github else "CRASH ") + crash)
    return 1 if crashes else 2 if problems else 0


if __name__ == "__main__":
    os.environ.setdefault("PYTHONWARNINGS", "default")
    sys.exit(main())
