# CAGE AI

**Windows:** double-click `Start_CAGE_AI.bat`. **macOS:** double-click `Start_CAGE_AI.command`. Both create a private `.venv`,
install the packages on the first run (and offer the optional sentence-embedding package), then start the app. To reinstall the
packages delete the `.venv` folder.

Or run `python app.py` (Tkinter folder picker) or `python app.py --cli <exam_folder>`.
Install: `pip install -r requirements.txt`  (Tkinter ships with Python).

## macOS quick start
1. Install Python 3.10-3.12 from https://www.python.org/downloads/macos/ (includes Tkinter).
   With Homebrew instead: `brew install python-tk`.
2. Unzip, then double-click `Start_CAGE_AI.command` (first time: right-click > Open, since it is unsigned; or
   `chmod +x Start_CAGE_AI.command` in Terminal). It creates a `.venv`, installs the packages and starts the app.
3. For accurate ML scores also run `pip install sentence-transformers` (or `fastembed`) inside the `.venv` (see *Notes*).
Terminal alternative: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && python app.py`.
Hidden folders/files (`.DS_Store`, `._S123.txt`) in the exam folder are ignored.

## Setup
1. Edit `appconfig.json`: `llm_url` (OpenAI-compatible base URL; presets in the LLM Settings tab), `api_key`, `model`.
2. Put the trained models (`*_best_<RefScore>.joblib`) in `MLModels/` next to `app.py`, or pick another folder with **ML models folder → Browse** in the AI tab (it shows how many models were found and warns before a run with none). If ML columns are blank, the red *Notes* line in the Manual tab and the Notes column of `Results/segment_scores.csv` give the reason.
3. Exam folder layout: `Exam/Q1/RefCode.txt, RefCode2.txt, S12345.txt ...`, `Exam/Q2/...`, `Exam/QList/...`.
   A student file starting with `/*RefCode2*/` is graded against `RefCode2*`, otherwise against `RefCode`.

## Options on the AI Assessment tab
- **Use existing segment annotations**: if a student file already contains the `/** ASSESSMENT */` blocks (e.g. segmented
  earlier by hand or with the original CAGE) and their number equals the reference's number of segments, the file is used as
  the annotated file and **no LLM call is made for segmentation**. Files with a different number of blocks, or none, are
  segmented by the LLM as usual. With "LLM estimation" unticked, no LLM settings are needed at all. Config key:
  `use_existing_annotations`.
- **Default RefCode** (same box on the Manual Assessment tab): the reference used when a student file has no `/*RefCodeN*/`
  tag. It is matched against the reference file names (exact name first, then "contains"). Config key: `default_ref`.
- The run stops at the first fatal LLM error (wrong key, unknown/retired model, wrong URL) and tells you what to check,
  instead of failing for every student.

## What it does (per question folder)
1. LLM inserts the reference's `/** ASSESSMENT ... */` blocks into each student file ->
   `Q1/Assessment/S12345_annotated.txt` (rejected and retried if the student code was altered or the block count is wrong).
2. Splits student and reference files into `Q1/Assessment/segment_1/`, `segment_2/`, ... (`S12345.txt`, `RefCode.txt`).
3. Extracts features (student segment vs reference segment) and predicts with the model whose name ends in
   `_best_<RefScore of that segment>.joblib`.
4. Asks the LLM for a 0..RefScore score for each segment (same prompt for all questions; see `prompts.py`).
5. Writes to `<Exam>/Results/`:
   - `Output_ML.csv`, `Output_LLM.csv`  - same layout as Output_example.csv
   - `segment_scores.csv`  (exam, student, question, segment: ML + LLM + annotation grade + notes)
   - `question_scores.csv` (exam, student, question) and `exam_scores.csv` (exam, student)

Re-running reuses saved annotations and LLM scores; tick "Redo everything" to ignore them.

## Manual Assessment tab (grading workflow of the original CAGE tool)
Left: the exam folder as a tree (with filename search). Right: editor with line numbers (ASSESSMENT lines in red),
a grade table (RefScore / final / ML / LLM per segment) and a feedback tree.

- **Open / << Previous / Next >>**: Next/Previous save automatically and move through the students of the question.
- **File-name colour**: red = number of ASSESSMENT blocks differs from the reference, blue = right count but a `@grade` is empty,
  green = complete. "Number of Segments" shows the reference's count.
- **Check Segments**: lists annotated files with a wrong segment count, empty/invalid `@grade`, or grade above the maximum
  (double-click an entry to open the file).
- **Code Segmentation** mode (read-only text): double-click a line to insert an empty ASSESSMENT block, double-click a block's
  first line to delete it (asks if it was already graded), double-click a `@grade` line to set it to 0.
  Blocks cannot be placed inside if/for/while/... bodies.
- **Code Grading** mode (editable): click in a segment; the feedback tree on the right lists every (grade, feedback) already used
  for that segment by other students with the same RefCode (LLM annotations included). Double-click one to apply it; hover/click
  shows the code it was given for. "REUSED FEEDBACKS" counts reuse per grader (`stats/<grader>_stats.txt`).
- **Detect violations**: in grading mode, files using external data structures (ArrayList, HashMap, std::vector ...) or modifying
  arrays/collections get `// WARNING!` lines at the top (they are ignored by the pipeline).
- Undo with Ctrl/Cmd+Z, font size, Save (a `.bak` of the original annotation is kept), "Update final scores"
  rebuilds `Results/final_scores.csv` and `Results/Output_Final.csv` from the annotated files.
Not ported from the Java tool: e-mailing results, its own CSV export (CAGE AI writes the Results CSVs) and the automatic
split-line suggestions (the LLM places the segments instead).

Re-running the assessment keeps your edited annotations unless "Redo everything" is ticked.

## Export Excel and Send Mails (both tabs)
`Export Excel` is on both the **AI Assessment** and the **Manual Assessment** tab; `Send Mails` is on the **Manual Assessment** tab only (as in CAGE).
- **Export Excel** writes `Results/Grades_AI_<time>.xlsx` (sheets ML, LLM, Segments, Summary) or
  `Results/Grades_Manual_<time>.xlsx` (sheets Final, Segments, Summary), in the CAGE layout
  `Student ID | Q1 | Q1 Scores | ... | Total Grade` with the RefCode maximums in the first row. Students listed in
  `student_mails.txt` without any grade appear with empty cells. Manual = grades in the annotated files (after your edits).
- **Send Mails** e-mails every student of `student_mails.txt` (lines `StudentID,email`; in the exam folder, else the app folder):
  the scores (final grades), the annotated code with feedback and the reference code.
  Set `smtp_host`, `smtp_port`, `smtp_security` (starttls/ssl/none), `smtp_user`, `smtp_password` in `appconfig.json`
  (Gmail needs an app password). "Dry run" lists the recipients without sending. Students without files are skipped.

## LLM (Gemini)
`appconfig.json` is set to Gemini (`gemini-3.8-flash`). Change `api_key` and `model` in the LLM Settings tab. Keep the key private.

## Notes
- If no model exists for a segment's RefScore, the nearest model is used and its output rescaled; this is flagged in `Notes`.
  Train/add a model for every RefScore you use.
- **Feature extraction** (`features.py`) is a port of your training pipeline (scripts 2.1 and 2.3), so the models see
  the same kind of numbers they were trained on:
  - student and reference segments are stripped and lower-cased; AST / CFG / DDG are built with the same line-based rules
    (no parser) and written to the same text format; GED, code metrics and the `F_*` features follow the scripts
    (`F_X = |student - ref| / ref`, 0 when ref <= 0);
  - the graph kernels are GraKeL's own code with the training parameters (`grakel_lite/`, vendored, pure Python - no
    compiler and no `grakel` install needed; the real `grakel` is not used);
  - NeighborhoodHash, Propagation and GraphletSampling are randomised in GraKeL (the training script's `seed` option is
    ignored by GraKeL). The app seeds them (`KERNEL_SEED` in `features.py`) so one segment always gets the same grade;
  - `*_Embedding_Cosine_Distance` (really the cosine similarity) and `*_Embedding_Euclidean_Distance` use the
    `all-MiniLM-L6-v2` sentence model on the graph text. **Install it for accurate ML scores:**
    `pip install sentence-transformers` (needs PyTorch; first use downloads about 90 MB), or the lighter
    `pip install fastembed` (ONNX, same weights, not tested here). Without either, a hashed bag-of-words stand-in is used
    and the log says so - about a quarter of the models' feature importance depends on these features.
  - PyramidMatch uses eigenvectors of directed graphs whose eigenvalues are often tied, so it varies slightly from run to
    run (as it did when the training set was built).
  - To use a completely different extractor, set `"custom_feature_extractor": "my_extractor.py:extract_features"`
    (signature `extract_features(student_code, ref_code, feature_names) -> {feature_name: value}`).

## Grades from ML / LLM, cleaning, language
- **Grades written into annotated files** (AI tab): ML scores (default), LLM scores, or keep the LLM annotation grades; the chosen scores are written as `@grade` during the run, for newly created annotated files (existing ones are kept; use *Redo everything* or *Write ML/LLM scores* to replace their grades). The *Write ML/LLM scores* buttons do the same for an already finished run. In the Manual tab, *Use ML scores* / *Use LLM scores* fill the grades of the open file (press Save to keep them).
- **Old scores are discarded**: assessment blocks, scores, feedback and `// WARNING!` lines already present in an original student file are removed before the file goes to the LLM, and never reach the ML/LLM estimators. With *Use existing segment annotations*, only the block positions are kept; all grades are reset to 0.
- **Java / C++** is detected automatically per RefCode (file extension, else the code itself) and used for parsing and feature extraction; force it with `"language": "java"` or `"cpp"` in `appconfig.json`. The language used is shown in the `Language` column of `segment_scores.csv`.

- **Language box** (AI tab): filled from the RefCode files (`.java` / `.cpp` extension, else their content) when you pick the exam folder; change it to `java`, `cpp` or `auto` if it is wrong.

## Segmentation
Default = **Code splitting** (improved) (`smartsplit.py`). It places one assessment block per reference segment:
- split points are top-level statements only (never inside an if/for/while body); comment lines stay with the previous segment;
- the best split is chosen by comparing the content of each student segment with the matching reference segment (statement keywords, called methods, types, operators, first statement, loops/branches/return);
- **a segment may be empty**: when the student wrote nothing for segment 2 of 3, block 2 is placed directly in front of block 3, at the place where the code of segment 3 starts (blocks 2 and 3 are stacked); trailing empty segments are stacked before the closing brace. Empty segments get ML = 0 and LLM = 0 without an LLM call;
- unbalanced braces, a closing brace on a code line (`return x; }`), a BOM, Windows-1254 (Turkish) files and a missing closing brace are handled;
- multi-line `/* ... */` comments are ignored when looking for split points (braces or code inside them no longer shift the segments); like one-line comments, they stay with the segment above;
- if the student wrapped the method in a class or wrote helper methods above it, the blocks are placed inside the method that has the reference method's name (code after that method ends up in the last segment).
Measured against the grader's own block positions in two exams: Midterm1 (Java, 92 student files): improved splitter exact for 83 files (90%), classic port 10 (11%, 29 failures); Midterm3 (C++, 105 files, never used for tuning): improved 67 (64%, 79% of the individual split points), classic 33 (31%, 22 failures). Where it differs from the grader it is usually off by one statement - graders are not consistent about declarations above the first block - so check the result in the Manual Assessment tab (segmentation mode) when it matters.
- **Segmentation** box (AI tab) / `"segmentation"` in `appconfig.json`: `rules` = *Code splitting*, `llm` = *LLM splitting*, `rules_llm` = *Code splitting (LLM Supported)* (code splitting; the LLM only for files where it fails), `llm_rules` = *LLM Splitting (Code splitting Supported)* (LLM splitting; code splitting for files where the LLM fails). `"splitter_method": "classic"` in `appconfig.json` switches code splitting to the original QuestionSplitter logic.
- `"splitter_calculator"` (`line`/`weighted`) applies to the classic method only.
- Blocks created this way start with `@grade 0 pts` and an empty feedback; the ML/LLM option fills the grades.
- Mail: if `appconfig.json` still has the placeholder SMTP login, `<exam>/app_config.txt` (first line `host,user,password`, as in CAGE) is used.

- Segment definitions already present in an original student file are **discarded** whenever new segmented files are created (code splitting or LLM). They are used only if you tick *Use existing segment annotations*, and even then their grades and feedback are reset.

## scikit-learn version
The supplied models were saved with scikit-learn 1.6.1. Newer versions print an `InconsistentVersionWarning`; the app hides it and logs one short note instead. Predictions normally still work, but only the original version is guaranteed identical. For exact results create an environment with Python 3.12 or 3.13 and `pip install scikit-learn==1.6.1` (version 1.6.1 has no wheels for Python 3.14).

## Result files, features, XGBoost
- Every run writes **date-stamped files** into `<Exam>/Results/`: `segment_scores_<YYYYmmdd_HHMMSS>.csv`, `Output_ML_…`, `Output_LLM_…`, `question_scores_…`, `exam_scores_…`, `final_scores_…`, `Output_Final_…`, `features_…`, `errors_….txt`. Older runs are kept; the app always reads the newest `segment_scores_*.csv`. (Excel exports were already date-stamped.)
- `features_<date>.csv` holds the feature values the model used for every segment (25 for the supplied models; models retrained without `DDG_GED` / `AST_PyramidMatch_Similarity` need fewer - the app computes exactly the features each model lists, so new and old models can be mixed in one folder), so they can be compared with your training data (`"save_features": false` turns it off).
- An ML model that cannot be used (for example an XGBoost file saved with a newer xgboost: `XGBoostError: input stream corrupted`) is skipped with a clear message in the log (`pip install -U xgboost` fixes the cause); the nearest working model is used instead, rescaled, and the Notes column says so.
- Whitespace-only lines are ignored by the code splitting, so a segment can no longer be empty because of them.

## Model Selection and LLM Settings tabs
- **Model Selection**: lists every segment of the exam (from the RefCode files) with the model used for its ML score. The default
  is the best model of the segment's RefScore (`*_best_<RefScore>.joblib`). Select one or more segments, pick another model file
  of the ML folder (tuned models named `<Class>_<RefScore>.joblib` are listed too; tick the box to also offer models of other
  RefScores - their output is rescaled) and press *Apply*. Choices are saved in `<exam>/model_selection.json` and used by the next
  run (also by `--cli`). Chosen segments are shown in blue.
- **LLM Settings**: API address, API key, model (plus temperature, requests per minute and parallel requests), with provider
  presets, *Save* (writes `appconfig.json`) and *Test connection*.

## ML confidence
`segment_scores_<date>.csv` has an `ML_Confidence` column: the model's probability for the class it predicted (empty for
models without probabilities, e.g. hard-voting ensembles). The Manual Assessment grade table shows it next to the ML score
and colours it orange below 50% - those segments are the ones worth checking by hand first. The score itself is unchanged.

## Manual Assessment: safety and shortcuts
- Files are saved atomically (temp file + rename), keeping the file's encoding (UTF-8 / Windows-1254) and line endings. If
  the text contains a character the original encoding cannot store, the file is saved as UTF-8 and the status line says so.
- If a file was changed by another program after you opened it (e.g. an AI Assessment run or *Write ML scores*), *Save* asks
  before overwriting. After an AI run an open file without unsaved changes is reloaded automatically.
- Applied grades / feedback are one undo step (Ctrl/Cmd+Z). Enter in a grade box applies the grades; Ctrl/Cmd+S saves from a
  grade box too; Enter on a selected feedback applies it; Alt+Left / Alt+Right = Previous / Next (Windows/Linux).
- Next / Previous skip the RefCode files and say when the first / last student is reached.

## Tests
`python -m unittest discover -s tests -v` checks, among others, that the feature extractor still produces the exact values of
the training-script port (the ML models depend on them).

## Manual Assessment on original and annotated files
Segmenting (*Code Segmentation* mode) and grading (*Code Grading* mode, grade table, reusable feedbacks, ML / LLM score buttons) work on original
student files (`S#####.txt`) as well as on `Assessment/*_annotated.txt` files. On an original file the RefScore column comes from its
RefCode; a `.bak` copy is made before the first save. Blocks you place in originals can be reused by the AI tab with *Use existing
segment annotations*. The grader name defaults to the computer name and *Detect violations* is off by default. Every button has a hover hint.

## Notes on model fallbacks
- If the models folder has no model for an exam's RefScore, the nearest model is used and its predicted class is decoded as an
  expected value (from predict_proba) and rescaled; the Notes column says so. Put `*_best_<RefScore>.joblib` files for every
  RefScore of the exam into `MLModels` for exact results.
- When a model cannot be loaded, the reason (e.g. the xgboost version) is written to the Notes column, not only to the log.
- Custom classes pickled from the training script's `__main__` are replaced by a generic stand-in when unknown.

## Company gateways (SSL errors)
`CERTIFICATE_VERIFY_FAILED ... self-signed certificate in certificate chain` means a company proxy/gateway re-signs HTTPS traffic.
In the LLM Settings tab untick **Verify SSL certificate**, or enter the path of your company's CA file (.pem) (`ssl_verify`, `ca_bundle` in `appconfig.json`).
