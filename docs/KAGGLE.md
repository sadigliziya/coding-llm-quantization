# Running experiments on Kaggle

We keep one Kaggle notebook per model we plan to run. Each notebook clones this
repo and runs a single script at the project root, so to run an experiment you
just write that script, push it, and start the matching notebook.

## Prerequisites

- Access to our Kaggle group (the notebooks are shared there).
- Your experiment committed and pushed to our remote repo.

## Write your experiment

1. Copy `main.sh` from this repo and put your experiment in it (see the comments
   in [`main.sh`](../main.sh) for where things go — dependency install, which model
   to serve, and how the script is invoked).
2. Push your new script to our remote repo.

## Run it on Kaggle

1. Open the notebook for the model you want to run via the shared resources of
   our Kaggle group. The **7B int4** version is the fastest.
2. Click **Edit** (top right).
3. In the first cell, replace `main.sh` with your script name (the `SCRIPT`
   variable). If you pushed to a branch other than `main`, set `BRANCH` too.
4. Click **Save Version** (top right).
5. In the **Version name** box, enter a descriptive text, e.g.
   *"security experiment first run with only 10 samples"*.
6. The settings should already be correct — see the image at the bottom if you
   want to double-check.
7. Click **Save** (bottom right).

## While it runs

- A popup appears at the bottom left showing your active events. Wait there for
  the experiment to finish.
- Click the event to see the terminal output, which gives an indication of
  progress.
- You can run multiple experiments in parallel (the exact cap is unknown).

## Get the results

1. Once the experiment finishes, click on it.
2. In the **Output** tab you can browse the file system with our repo and the
   output files of your experiment, and download them from there.

<!-- TODO: add the screenshot of the correct notebook settings referenced above -->
