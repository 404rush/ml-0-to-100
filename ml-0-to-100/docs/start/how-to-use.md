---
title: How to use the workbooks
description: How a workbook is built and how to get the most out of it.
---

# How to use the workbooks

## What each project looks like

A project is split into days. A day is about an hour of work. If it takes you two, that is fine.

Inside a day you find three things:

1. **An explanation with code.** Run it and compare your output with the one on the page.
2. **A task.** Solve it yourself. Where later code needs your result, the task tells you which variable names to use.
3. **A hint and a solution**, folded away. Open the hint when you have been stuck for about ten minutes, and the solution when the hint did not help.

At the end there are questions with answers, a checklist, the limits of the model and ideas for going on.

## Starter and solution

Each project has these files:

| File | Use |
|---|---|
| `notebooks/...ipynb` | Starter notebook with the text and empty cells for your answers |
| `solutions/...ipynb` | The same project with all answers and outputs |
| `solutions/...py` | All the code in one plain Python file, for editors without notebooks |

The links are at the top of each project page.

## If a task depends on one you could not solve

Copy the solution into your notebook, run it and go on. Come back the next day and try again without looking.

## Are my numbers wrong?

Small differences are normal. The outputs on the pages come from pandas 3.0 and scikit-learn 1.9. Another version can change the third digit of a score, and the boosting models in Projects 5, 6 and 8 a little more. If your number is far off, look for a skipped cell first. In a notebook, choose "Restart and run all" to check that everything works from the top.

## Habits that help

- Type the code. Copying teaches you very little.
- Change something and guess what will happen before you run it.
- After each project, explain it to somebody in five sentences, or write them down.
- Keep your notebooks in a GitHub repo of your own. [Git basics](https://pocket-ml.vercel.app/#/tools/git-saving-your-work) are in Pocket ML.

## When you want to look something up

[Pocket ML](https://pocket-ml.vercel.app) is a set of cheat sheets that goes with these projects. The projects link to the matching section. Use it for "how do I write this again?", and use the [theory pages](../theory/ml-basics.md) here for "what does this mean?".
