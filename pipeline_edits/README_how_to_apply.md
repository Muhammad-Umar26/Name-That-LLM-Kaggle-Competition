# Submission A: edits to the forked 0.730 notebook

Do these only **after** the lab notebook `ntl_lab_C1_C2_C3` has finished successfully.
Cells are identified by their **first line** (Kaggle doesn't show cell numbers).

## 0. Attach the lab output
Right panel → **Add Input** → **Your Work** → Notebooks → `ntl_lab_C1_C2_C3` → Add.

## 1. New cell after the setup cell
Setup cell's first line: `# Environment Bootstrap: install offline bitsandbytes, verify model/dataset assets & prepare open pool`
Hover below it → **+ Code** → paste `1_new_cell_after_setup.py`.

## 2. Replace the corrector cell
Cell whose first line is `%%writefile pngy_residual.py`: select all of its text, delete, paste `2_replace_pngy_residual_cell.py`.

## 3. One-line change: more time for Stage 3
Cell whose first line is `# Initialize Stage-2 GLM likelihood directories ...`:
`V1_DEADLINE_H = 8.85` → `V1_DEADLINE_H = 8.75`

## 4. New cell after the v1_stage cell (SUBMISSION B ONLY: skip this for A)
After A is committed and submitted, add this cell, commit again, and submit that version as B.
Cell whose first line is `%%writefile /kaggle/temp/v1/v1_stage.py` → add a code cell **right after it** → paste `3_new_cell_after_v1_stage.py`.

## 5. One-line change: Stage 3 must not crash the submission
Cell whose first line is `# Stage-3 All-GLM-Out Guard, Mass-Preserving Sibling Residual & Typographic Invariants`.
Near the middle (Ctrl+F `_e_v2`), change:
```python
    except Exception as _e_v2:
        raise
```
to:
```python
    except Exception as _e_v2:
        print('Stage 3 failed, keeping the Stage-2 submission:', repr(_e_v2))
```

## 6. New cell after the Stage-3 cell
Add a code cell **right after** the Stage-3 cell (before the "Credits" markdown) → paste `4_new_cell_after_stage3.py`.

## 7. Commit and check the log
**Save Version → Save & Run All**. When it finishes (~10 min), open the log and check that it contains:
- `NTL_OURS = /kaggle/input/...` (not `NOT FOUND`) and the sklearn version
- `C2: specialists loaded ...` and `C2: specialist evidence used on 3 texts`
- `C1 smoke ok: ...`
- B only: `C3 patch applied` and `C3: PB115 blend weights {'lr': 0.0, 'lda': 0.2584, 'lgb': 0.2391, 'svc': 0.5026}`

If they are all there, **submit this version** (Submit to competition). Send me the log lines above if anything looks off.
