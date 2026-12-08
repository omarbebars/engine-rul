# Running the training on Google Colab

Your laptop is for writing and testing code. Colab is a free Google computer in the cloud with
more memory and a GPU. All training runs there, never on the laptop. The code is the same in
both places.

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
3. **Runtime > Change runtime type > T4 GPU**, then Save. (The LSTM needs the GPU.)
4. **Runtime > Run all.**
5. Step 1 asks for the token: paste it, press Enter.
6. Step 7 downloads a zip to your Downloads folder (allow the download if the browser asks).
   No Google Drive needed.
7. Wait about 45 to 60 minutes. Leave the tab open.

## How to know it worked

Every step prints a line starting with **OK** when its check passes, or stops with an error:

| Step | What it checks | What "OK" proves |
|---|---|---|
| 1 Get the code | The download from GitHub succeeded | You are running the latest code |
| 2 Install | Python is 3.12 or newer, libraries installed | The environment matches the laptop |
| 3 Tests | `14 passed` | Labels, leakage protection, features, LSTM sequences, intervals and scores are correct |
| 4 Data | File fingerprint and row counts match NASA's dataset | The data is the real, untouched dataset |
| 5 Cross-validate | 24 results; for every subset XGBoost beats linear, which beats the average | Model comparison finished and makes sense |
| 6 Final | 24 test scores; XGBoost beats the average on every subset | Final models are trained, saved and scored once on the official test set |
| 7 Download | A zip with results, models and MLflow log is downloaded | Results survive after Colab closes |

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
