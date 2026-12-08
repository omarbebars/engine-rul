# Running the training on Google Colab

Your laptop is for writing and testing code. Colab is a free Google computer in the cloud with
more memory (and a GPU, needed in Week 2). The code is the same in both places.

## One-time setup: a GitHub token (5 minutes)

The repo is private, so Colab needs a key to download it. Create one that can only **read**
this one repo:

1. Open https://github.com/settings/personal-access-tokens/new
2. **Token name:** `colab-engine-rul`. **Expiration:** 90 days.
3. **Repository access:** *Only select repositories*, choose `engine-rul`.
4. **Permissions > Repository permissions > Contents:** *Read-only*. Leave everything else.
5. Click **Generate token** and copy it (starts with `github_pat_`). Keep it in a password
   manager or a private note. Never paste it into a file, a chat or the notebook itself.

## Every time you want to train

1. Open https://colab.research.google.com
2. **File > Open notebook > GitHub** tab. Tick *Include private repos* (allow access the first
   time). Search `omarbebars/engine-rul` and click `colab.ipynb`.
3. **Runtime > Run all.**
4. Step 1 asks for the token: paste it, press Enter.
5. Step 6 asks for Google Drive access: allow it.
6. Wait about 20 minutes. Leave the tab open.

## How to know it worked

Every step prints a line starting with **OK** when its check passes, or stops with an error:

| Step | What it checks | What "OK" proves |
|---|---|---|
| 1 Get the code | The download from GitHub succeeded | You are running the latest code |
| 2 Install | Python is 3.12 or newer, libraries installed | The environment matches the laptop |
| 3 Tests | `8 passed` | Labels, leakage protection, features and scores are correct |
| 4 Data | File fingerprint and row counts match NASA's dataset | The data is the real, untouched dataset |
| 5 Train | 20 results; for every subset XGBoost beats linear, which beats the average | Training finished and the results make sense |
| 6 Save | Files copied to *My Drive/engine-rul-results/<date>* | Results survive after Colab closes |

If any step fails, copy the red error text and send it to Claude.

## Why these checks are enough to trust the numbers

- **Step 3** proves the code does what it should (no leakage, correct labels and scores).
- **Step 4** proves the input is NASA's original data, not a corrupted or different file.
- **Step 5** catches nonsense results: a model that cannot beat "always guess the average" is
  broken.
- The training uses a fixed random seed (42), so running it again gives the same numbers on the
  same machine.

What the checks cannot prove: that the model would work on real engines. It is trained on
simulated data. That is a limitation to state, not a bug.
