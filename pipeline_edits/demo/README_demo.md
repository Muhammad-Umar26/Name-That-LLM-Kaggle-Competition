# Demo notebook: full pipeline on our own paragraphs (run tonight, ~2 h on GPU)

## 1. Generate the paragraphs (~15 min)
Use the same prompt in each app, with a different topic each time:

> Write a single paragraph of about 150 words about **<topic>**, with no title or headings.

- Make 2 paragraphs each from Claude, ChatGPT and Gemini (6 in total). Use a **new chat** for each one.
- Before generating, open the app's **model picker** and write down the exact model. It has to be one of the 18 labels below; if an app only offers a model that isn't on the list, skip that app.
- Copy the paragraph exactly as written (keep the dashes and quotes: they are part of the signal).

The 18 labels: claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5, gemini-3.1-pro-preview,
gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash, glm-5.3, glm-5.3-flash, gpt-5.5, gpt-5.6-luna, gpt-5.6-sol,
gpt-5.6-terra, gpt-6-astra, kimi-k3, qwen3.8-max

## 2. Make the demo notebook (~10 min)
1. Open your fork (the competition notebook) → **Copy & Edit**, and name the copy `Name That LLM - Demo`. The competition fork stays untouched.
2. Add a code cell **right after** the cell starting `# OUR CONTRIBUTIONS: find the lab-notebook output` and paste `1_demo_data_cell.py`.
   Paste the 6 paragraphs into it, and set each `source` to the exact label of the model you used.
3. At the **very end** of the notebook, add a code cell and paste `2_demo_results_and_live_cell.py`.
4. Check that the accelerator is **GPU T4 x2**, then **Save Version → Save & Run All**. This takes ~1.5-2 h.

## 3. When it finishes
The log ends with a table: for each paragraph, the true model, the **full pipeline's** prediction (with its top 3), and the fast
stage's prediction. It is also saved as `demo_results.csv` in the Output tab. Download it and send it to me for the slides.

## 4. In class (live part, ~1 min)
1. Open the demo notebook → **Edit** (starts an interactive session).
2. Run these cells in order:
   - `%%writefile pinned_assets.py`
   - `# Environment Bootstrap ...`
   - `# OUR CONTRIBUTIONS: find the lab-notebook output ...`
   - `%%writefile ntl660_readout.py`
3. Paste a fresh paragraph into `LIVE_TEXT = r""" ... """` in the last cell and run **only that cell**.
   It prints the prediction, top 3, family and which typography rules fired, in a few seconds.

Start the session ~5 minutes before your slot; the setup cells need about a minute.
