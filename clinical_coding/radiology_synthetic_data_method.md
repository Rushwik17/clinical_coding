# Synthetic Radiology Report Generation with Gold Coding Labels

Complete method, as implemented in the `synth_coding` project. Scope: ultrasound reports only (USG Abdomen and USG KUB). The older discharge-summary templates exist in the code but are switched off and are not described here.

---

## 1. Goal

Produce synthetic ultrasound reports that

1. follow the layout and tone of two real hospital templates (USG Abdomen, USG KUB),
2. carry **gold labels** (ICD-10-CM code, assertion status, evidence span) that are correct by construction and then verified by code,
3. contain no real patient identifiers and no copied sample text,
4. can be generated on a free GPU (Kaggle 2x T4) with an open model (Qwen3.5-9B, plain `transformers`, no server).

The synthetic reports are meant for rare-code augmentation and edge-case testing of a clinical coding model. Headline results should still be reported on real data (see section 14).

---

## 2. Design principle: the plan is the label

The central idea is that **labels are decided before any text is written**.

```
sample_plan  ->  make_patient  ->  generator writes report  ->  deterministic checks  ->  auditor  ->  record
 (labels)        (identifiers)      (text + evidence)            (verify the labels)      (quality)    (text + labels)
```

- A random generator picks the clinical scenario and the exact list of conditions, each with an assertion status. This is the ground truth.
- The language model is only asked to *express* that plan as a realistic report and to point at the exact words that show each condition.
- Code, not the model, verifies that the report really matches the plan and computes all character offsets. The model never supplies offsets.
- A second persona of the same model audits plausibility and style.

This avoids the usual weakness of "generate text, then label it": here the label cannot drift from the text, because every plan item is checked against the report, and a report with a hidden extra diagnosis is rejected.

---

## 3. Pipeline overview

| Step | Component | Who does it | Output |
|---|---|---|---|
| 1 | `sample_plan(seed)` | Python (seeded RNG) | Scenario, age, sex, sections, indication, measurements, condition list with assertions |
| 2 | `make_patient(seed, age, sex)` | Python + Faker `en_IN` | Name, patient ID, accession number, referring doctor, study date |
| 3 | Generator persona | LLM | Report text and an evidence snippet per condition |
| 4 | `check_record(...)` | Python | Pass or a list of specific errors |
| 5 | Revision loop | LLM | Corrected report (up to `max_revisions`) |
| 6 | Auditor persona | LLM (same weights, low temperature) | Scores and issues |
| 7 | Offset computation and write | Python | One JSONL record with annotations |

Everything is deterministic for a given seed up to the LLM sampling. The same seed always produces the same plan and the same patient identifiers.

Two run modes exist:

- **Direct mode** (`use_tools=False`, used for `transformers` and on Kaggle): the harness runs `sample_plan` and `make_patient` itself and puts the results in the prompt. The model only writes the report. This is what small local models handle best.
- **Tool mode** (`use_tools=True`, for an OpenAI-compatible server with tool calling): the model itself calls `sample_plan`, `make_patient` and `check_note`. The seed, rare-code rate and blocklist are fixed by the pipeline, so the model cannot reroll the plan or skip the checks.

---

## 4. Templates

Two templates, derived from the two sample PDFs. Each is stored as a **fill-in skeleton** with `<PLACEHOLDERS>`. No readable sample text is kept in the project.

### 4.1 `usg_abdomen`

Header block, then sections that open as `* LABEL : findings`. Continuation lines start with a space.

```
Patient ID: <PATIENT ID> Patient Name: <PATIENT NAME>
Age: <AGE> Sex: <M OR F>
Accession Number: <ACCESSION NUMBER>
Modality: US
Referring Physician: <REFERRING DOCTOR>
Study: Ultrasound Abdomen
Study Date: <STUDY DATE>
ULTRASONOGRAPHY ABDOMEN
* INDICATION : <INDICATION>
* LIVER : <LIVER FINDINGS>
 <MORE LIVER FINDINGS, ONE PER LINE, IF NEEDED>
* G B : <GALLBLADDER FINDINGS>
* C B D : <CBD FINDINGS>
* PANCREAS : <PANCREAS FINDINGS>
* SPLEEN : <SPLEEN FINDINGS>
* KIDNEYS : <KIDNEY FINDINGS>
 RK - <RIGHT KIDNEY SIZE>, LK - <LEFT KIDNEY SIZE>
* URINARY BLADDER : <BLADDER FINDINGS>
 Prevoid : <PREVOID VOLUME>
 Postvoid : <POSTVOID VOLUME>
* PROSTATE : <PROSTATE FINDINGS WITH SIZE>          (male patients only)
* <STATEMENT ON PERITONEAL OR PELVIC FLUID>
IMPRESSION :
* <ONE LINE PER ABNORMAL FINDING, OR A STATEMENT THAT NO ABNORMALITY WAS DETECTED>
```

Sections: INDICATION, LIVER, G B, C B D, PANCREAS, SPLEEN, KIDNEYS, URINARY BLADDER, PROSTATE (male only), IMPRESSION.

### 4.2 `usg_kub`

Same header, with `Study: Ultrasound KUB (Kidneys Ureters Bladder)` and the title `ULTRASOUND K U B`. No INDICATION line (as in the sample).

Sections: FINDINGS, Right kidney, Left kidney, URINARY BLADDER, then **PROSTATE for males** or **UTERUS and OVARIES for females**, then IMPRESSION.

### 4.3 Sex-dependent layout

| Template | Male | Female |
|---|---|---|
| `usg_abdomen` | includes PROSTATE | no PROSTATE |
| `usg_kub` | PROSTATE | UTERUS, OVARIES |

Note: the abdomen sample is a male patient and the KUB sample is a female patient. The female abdomen layout and the male KUB layout are extrapolations. Confirm them with a radiologist.

### 4.4 Section parsing

Radiology sections are recognised by a header regex on each line (`* LABEL :` with an optional asterisk). Labels are normalised by removing spaces and dots and ignoring case, so `G B`, `GB` and `G.B.` all match. Findings can follow the colon on the same line, so each section body starts right after the colon. Lines such as `Prevoid : 396 cc` match the regex but are ignored because they are not section names.

---

## 5. The label catalog

### 5.1 Conditions

Each condition has an ICD-10-CM code, a description, an organ, surface forms (the wording the model must use), and an optional sex restriction. Forms are **site-specific on purpose** ("RENAL CALCULUS", not "CALCULUS") so the checker can tell a kidney stone from a bladder stone.

| Code | Description | Organ | Surface forms | Sex |
|---|---|---|---|---|
| N20.0 | Calculus of kidney | kidney | renal calculus, renal calculi, kidney stone, nephrolithiasis | any |
| N20.1 | Calculus of ureter | kidney | ureteric calculus, ureteric calculi, ureteric stone, ureteral calculus | any |
| N21.0 | Calculus in bladder | bladder | vesical calculus, bladder calculus, bladder stone, vesical calculi | any |
| N13.30 | Unspecified hydronephrosis | kidney | hydronephrosis, hydroureteronephrosis | any |
| N28.1 | Cyst of kidney, acquired | kidney | renal cortical cyst, simple renal cyst, renal cyst | any |
| K76.0 | Fatty (change of) liver, NEC | liver | fatty liver, hepatic steatosis | any |
| K74.60 | Unspecified cirrhosis of liver | liver | cirrhosis of liver, cirrhosis | any |
| R16.0 | Hepatomegaly, NEC | liver | hepatomegaly | any |
| R16.1 | Splenomegaly, NEC | spleen | splenomegaly | any |
| R18.8 | Other ascites | peritoneum | free intraperitoneal fluid, ascites, free fluid | any |
| K80.20 | Calculus of gallbladder without cholecystitis without obstruction | gb | gallstones, cholelithiasis, gallbladder calculus | any |
| K81.9 | Cholecystitis, unspecified | gb | cholecystitis | any |
| N40.0 | BPH without lower urinary tract symptoms | prostate | prostatomegaly, benign prostatic hyperplasia, enlarged prostate | M |
| R33.9 | Retention of urine, unspecified | bladder | urinary retention, significant postvoid residue | any |
| D25.9 | Leiomyoma of uterus, unspecified | uterus | uterine fibroid, uterine leiomyoma, fibroid uterus | F |
| N83.209 | Unspecified ovarian cyst, unspecified side | ovary | ovarian cyst, functional ovarian cyst | F |
| Z90.710 | Acquired absence of both cervix and uterus | uterus | post hysterectomy status, status post hysterectomy, post hysterectomy | F |
| Z96.0 | Presence of urogenital implants | kidney | DJ stent, double J stent | any |
| Z90.49 | Acquired absence of other specified parts of digestive tract | gb | post cholecystectomy status, post cholecystectomy | any |

The last three are **status** findings (a post-surgical state or an implant). They are labelled PRESENT and are coded.

### 5.2 Incompatible pairs (`CONFLICTS`)

Never placed in the same plan:

- Z90.710 (post hysterectomy) with D25.9 (fibroid uterus)
- Z90.49 (post cholecystectomy) with K80.20 or K81.9
- K76.0 (fatty liver) with K74.60 (cirrhosis)
- N40.0 (BPH without LUTS) with R33.9 (retention)
- K74.60 with R16.0
- K81.9 with K80.20 (stones with cholecystitis is a different code, K80.1x)

### 5.3 Assertion statuses

| Status | Meaning | How it must read |
|---|---|---|
| PRESENT | Finding is seen | Stated in its organ section and repeated as an IMPRESSION bullet |
| NEGATED | Explicitly absent | Only inside a negation, e.g. "No renal calculus seen". Not repeated in IMPRESSION |
| UNCERTAIN | Hedged | e.g. "Probable ureteric calculus", repeated with the hedge in IMPRESSION. Never stated as confirmed |
| PRESENT (status) | Implant or post-surgical state | Plain statement, e.g. "DJ stent noted", listed in IMPRESSION |

`coded` is `true` for PRESENT and HISTORY, `false` for NEGATED and UNCERTAIN. This follows the outpatient rule that a "probable" finding is not coded. Settle that rule with your coder (section 14).

### 5.4 Scenarios

A scenario is a coherent clinical story. Sampling inside it keeps reports plausible, which a random draw from the whole catalog would not.

| Scenario | Weight | Template | Sex | Age | Core | Optional (count) | Status | Uncertain | Negated (count) |
|---|---|---|---|---|---|---|---|---|---|
| `us_checkup_normal` | 2 | abdomen | any | 25-65 | none | K76.0, K80.20 (0-1) | Z90.49 (p 0.08) | none | N20.0, K80.20, R18.8, N21.0 (0-1) |
| `us_abdomen_pain` | 2 | abdomen | any | 20-70 | none | K80.20, K81.9, K76.0, R16.0, N20.0, R18.8 (1-2) | Z90.49 (p 0.1) | K81.9 or N20.0 (p 0.3) | K80.20, N20.0, N13.30, R18.8, N21.0, K81.9 (1-2) |
| `us_liver_disease` | 1 | abdomen | any | 35-70 | K74.60 | R18.8, R16.1, K80.20 (1-2) | none | none | N20.0, N13.30, K81.9 (0-1) |
| `us_lut_male` | 1.5 | abdomen | M | 50-85 | N40.0 | N21.0, N13.30, N20.0, R33.9 (0-2) | none | none | N21.0, N13.30, N20.0 (1-2) |
| `us_flank_pain` | 1.5 | abdomen | any | 20-70 | one of N20.0 / N20.1 | N13.30, N28.1, N21.0 (0-2) | Z96.0 (p 0.1) | none | N21.0, N13.30, N20.0, N20.1 (0-2) |
| `kub_renal_colic` | 2 | KUB | any | 20-70 | one of N20.0 / N20.1 | N13.30, N21.0, N28.1 (0-2) | Z96.0 (p 0.2) | none | N21.0, N13.30, N20.0, N20.1 (0-2) |
| `kub_stent_followup` | 1.5 | KUB | any | 30-80 | Z96.0 | N13.30, N20.0, N20.1, N28.1 (0-2) | none | none | N21.0, N13.30, N20.0 (1-2) |
| `kub_male_prostate` | 1 | KUB | M | 50-85 | N40.0 | N21.0, N13.30, N20.0, N28.1 (0-2) | none | none | N21.0, N13.30, N20.0 (1-2) |
| `kub_female_gyn` | 1.5 | KUB | F | 30-75 | one of D25.9 / N83.209 / Z90.710 | N20.0, N13.30, N28.1 (0-1) | none | none | N21.0, N13.30, N20.0 (1-2) |

Some scenarios also carry a small `rare` pool (for example N28.1, R16.1) that is injected with probability `rare_p`.

---

## 6. Plan sampling (`sample_plan`)

Deterministic for a given seed (`random.Random(seed)`).

1. **Scenario**: weighted choice among radiology scenarios, unless one is forced with `--scenario`.
2. **Age and sex**: age from the scenario range; sex from the scenario's allowed list (both unless restricted).
3. **Conditions**, taken in this order, each time skipping codes already used, codes restricted to the other sex, and codes that conflict with a code already chosen:
   1. `core` (all of them) and `core_one` (exactly one of a list), role `core`, PRESENT
   2. `optional`, a random count within the scenario's range, PRESENT
   3. `status`, with the scenario's probability, PRESENT
   4. `uncertain`, with the scenario's probability, UNCERTAIN
   5. `rare`, with probability `rare_p`, PRESENT
   6. `negatable`, a random count within the scenario's range, NEGATED
4. **Indication**: one of the scenario's indication strings (abdomen only).
5. **Sections**: the section list for the template and sex.
6. **Measurements**, drawn so the report is internally consistent:

| Key | Normal range | Enlarged range (when) |
|---|---|---|
| liver | 128-160 mm | 168-200 mm (hepatomegaly planned) |
| spleen | 80-112 mm | 128-170 mm (splenomegaly planned) |
| rk | 92-118 x 42-58 mm | |
| lk | 94-120 x 42-60 mm | |
| prostate | 14-28 cc | 38-75 cc (BPH planned) |
| prevoid | 220-460 cc | |
| postvoid | 10-70 cc | 120-280 cc (retention planned) |

Only the keys the template needs for that sex are included (for example the KUB needs `rk`, `lk` and, for males, `prostate`).

Each condition in the plan also carries a `how_to_write` instruction, for example:

> In the KIDNEYS section write a finding using the wording RENAL CALCULUS or KIDNEY STONE. Repeat it in IMPRESSION as its own bullet.

A plan can contain zero abnormal conditions (a normal study). Such a report must say no abnormality was detected.

---

## 7. Patient identifiers (`make_patient`)

Faker with the `en_IN` locale, seeded per record. Fields used in a radiology report:

| Field | Example form |
|---|---|
| name | Indian name in capitals, matched to sex |
| patient_id | `HOSP` + 7 digits (the prefix is configurable with `SYNTH_HOSP_PREFIX`) |
| accession | `ACC` + 10 digits |
| ref_doctor | `Dr. ` + name in capitals |
| study_date | `dd/mm/yyyy` in 2026 |

The report must contain every one of these strings. Identifiers are fake, so no real name, ID or accession number can appear (a blocklist adds a second guard, section 9.9).

---

## 8. Generation: the generator persona

### 8.1 Persona

A consultant radiologist at an Indian multi-specialty hospital, dictating into the radiology information system. Terse, clinical, sentence case, measurements in mm or cc, layout `* ORGAN : findings`.

### 8.2 Prompt structure (direct mode)

```
Write one synthetic ultrasound report for a <age> year old <male|female> patient.

### TEMPLATE      section labels in order, plus the skeleton to fill
### PLAN          the plan as compact JSON (conditions, assertions, sizes, indication, sections)
### PATIENT       name, patient_id, accession, ref_doctor, study_date, age, sex
### CHECKLIST     one line per condition (code, assertion, how_to_write)
                  + exact INDICATION line
                  + each measurement that must appear exactly as given
### OUTPUT        <NOTE> ... </NOTE> and <EVIDENCE> ... </EVIDENCE>
```

The skeleton is shown for layout only. Every `<PLACEHOLDER>` must be replaced. The checklist states: every item must appear as described, no other abnormality may be mentioned, every other organ is normal.

### 8.3 Rules given to the model

- Never write ICD codes in the report.
- Do not add abnormalities that are not in the plan. Organs with no planned finding are described as normal, briefly.
- The sections follow the patient's sex. Never mention the other sex's organs.
- Use the planned measurements exactly. Write the planned indication exactly.
- The free-fluid line above IMPRESSION is a one-line statement about peritoneal or pelvic fluid (normally none is seen). Ascites is written there only if planned.
- IMPRESSION has one bullet per abnormal finding, or a single no-abnormality bullet if nothing abnormal is planned.
- Use the skeleton for layout and tone only. Write fresh wording.

### 8.4 Reply format

Tagged, because small models often break JSON escaping:

```
<NOTE>
(the full report)
</NOTE>
<EVIDENCE>
N20.1 | Probable ureteric calculus
N13.30 | Mild hydronephrosis seen
</EVIDENCE>
```

One snippet per line: code, a pipe, the exact snippet copied from the report. A JSON reply is accepted as a fallback. Thinking blocks are stripped. A truncated reply (no closing `</NOTE>`) is rejected and sent back for revision.

### 8.5 Sampling settings

Generator temperature 0.8 (`top_p` 0.9), at most 2500 new tokens, thinking disabled. In tool mode the model additionally gets `sample_plan`, `make_patient` and `check_note` as tools, and the system prompt describes the five-step workflow.

---

## 9. Deterministic validation (`check_record`)

Runs before any LLM judgement. Every failure returns a specific, fixable message that is fed back to the generator. Checks for radiology:

### 9.1 Structure

- Every required section for this patient's sex is present (as `* LABEL :` at the start of a line).
- No section appears that does not belong to this sex (for example PROSTATE in a female report).
- Sections are in the required order.
- Required header strings are present: `Patient ID:`, `Patient Name:`, `Modality: US`, the `Study:` line, and the report title.
- Every Faker identifier from `make_patient` is in the report.
- The header contains `Sex: M` or `Sex: F` matching the plan, and `Age:` matching the plan.

### 9.2 Plan-supplied content

- The INDICATION line matches the planned text (abdomen).
- Every planned measurement appears (whitespace-insensitive).

### 9.3 Sex consistency

- Female report: no word starting with PROSTAT anywhere.
- Male report: no UTERUS, UTERINE, OVAR*, ENDOMETR*, HYSTERECT* or ADNEXA*.

### 9.4 Evidence snippets

For each planned condition:

1. At least one snippet must be found in the report. The match tries an exact search, then a case- and whitespace-insensitive search.
2. The snippet must carry the right assertion cue (table below).
3. The tight mention (the condition wording) is located inside the snippet for the BIO export. If no known form is inside the snippet, a warning is recorded, not an error.

| Assertion | Rule on the snippet |
|---|---|
| NEGATED | must contain a negation word: NO, NOT, WITHOUT, NIL, ABSENT, NEGATIVE FOR |
| PRESENT | must not read as negated or hedged |
| UNCERTAIN | must contain a hedge: `?`, PROBABLE, POSSIBLE, LIKELY, SUSPECT, S/O, R/O, QUERY, MAY REPRESENT, CANNOT BE EXCLUDED |

### 9.5 IMPRESSION

- Every PRESENT or UNCERTAIN non-status condition must be mentioned.
- If there is none, the IMPRESSION must either list a status finding or state that no abnormality was detected.
- IMPRESSION must not be empty.

### 9.6 Hidden diagnoses

The validator scans every section for every catalog condition that is **not** in the plan. A mention is an error unless a negation appears in the same sentence (before **or after** the term, so "Free fluid is not seen" passes). Leftover `<PLACEHOLDER>` text is masked first, so placeholder words are not read as findings. Status findings are scanned too, so an unplanned "DJ stent" or "post hysterectomy" is caught.

### 9.7 Stray mentions

A NEGATED condition may not be mentioned anywhere without a negation in its sentence. An UNCERTAIN condition may not be mentioned anywhere without a hedge. This catches a report that writes "No renal calculus" in one place and "renal calculus seen" in another.

### 9.8 Copy detection

The report's 8-word phrases are hashed (MD5, 12 hex characters) and compared with the stored hashes of the real sample reports. The overlap ratio must stay under `max(copy_threshold, 0.40)` for radiology. The floor is higher than for discharge notes because ultrasound reports are short and built from standard phrases. Numbers are protected separately, because the plan hands out its own measurements. The stored hashes cannot be reversed into text.

### 9.9 Placeholders and identifiers

- Any leftover `<UPPERCASE PLACEHOLDER>` is an error.
- Any term from `private/blocklist.txt` (real names, IDs, one per line, kept on your own machine) is an error.

---

## 10. Revision loop

If validation fails, the generator receives the specific errors (up to 12) and must resend the full `<NOTE>` and `<EVIDENCE>` blocks. This repeats up to `max_revisions` times (default 2, the Kaggle notebook uses 1). If it still fails, the seed is written to the rejects file with the reasons and the last raw output.

---

## 11. Auditor persona

Only reports that pass all deterministic checks reach the auditor.

- **Persona**: a senior radiologist who also supervises the coding team, sceptical and specific.
- **Same weights, different system prompt**, temperature 0.2, output capped at 600 tokens in the notebook.
- **Scores 1 to 5** on:
  - `label_fidelity`: each planned condition has exactly its assertion status, nowhere contradicted.
  - `no_extra_diagnoses`: no other codable abnormality.
  - `clinical_plausibility`: findings, sizes and IMPRESSION agree with each other and with age and sex (stone and hydronephrosis, stent side, organ sizes, no wrong-sex organs).
  - `style_match`: terse hospital radiology style in the `* ORGAN : findings` layout, not polished prose.
- **Pass** only if the verdict is `pass` and every score is at least `min_score` (4). Failed issues go back to the generator like validator errors.
- **Robustness**: if the output cannot be parsed, it is retried once. If it still cannot be parsed, the report is kept (it passed every deterministic check) and flagged `meta.audit.unparsed = true`. Set `accept_unparsed_audit=False` to reject instead. An unparseable verdict never triggers a rewrite.

---

## 12. Output

### 12.1 Accepted records (`data/synth.jsonl`)

One JSON object per line:

```json
{
  "id": "synth-3",
  "seed": 3,
  "template": "usg_kub",
  "scenario": "kub_stent_followup",
  "text": "Patient ID: HOSP1234567 Patient Name: ...\n...",
  "patient": {"name": "...", "patient_id": "...", "accession": "...", "ref_doctor": "...", "study_date": "..."},
  "annotations": [
    {
      "code": "N13.30",
      "description": "Unspecified hydronephrosis",
      "assertion": "PRESENT",
      "role": "optional",
      "coded": true,
      "spans": [
        {"start": 310, "end": 335, "text": "Moderate hydronephrosis seen",
         "section": "Left kidney",
         "mention_start": 319, "mention_end": 333, "mention_text": "hydronephrosis"}
      ]
    }
  ],
  "meta": {
    "generator": "Qwen/Qwen3.5-9B", "evaluator": "Qwen/Qwen3.5-9B", "revisions": 0,
    "warnings": [], "copy_ratio": 0.12,
    "audit": {"scores": {"label_fidelity": 5, "no_extra_diagnoses": 5,
                         "clinical_plausibility": 4, "style_match": 4},
              "issues": [], "unparsed": false}
  }
}
```

All offsets are computed by the harness from the report text.

### 12.2 Rejects (`data/synth.jsonl.rejects.jsonl`)

One line per failed seed with `reason`, the last `problems` list, and `last_output` (up to 4000 characters of the raw model reply).

### 12.3 Example report (synthetic, written for this document)

```
Patient ID: HOSP4821937 Patient Name: SUNITA REDDY
Age: 58 Sex: F
Accession Number: ACC5530021847
Modality: US
Referring Physician: Dr. RAJESH IYER
Study: Ultrasound KUB (Kidneys Ureters Bladder)
Study Date: 14/03/2026
ULTRASOUND K U B
* FINDINGS :
* Right kidney : Measures 104 x 47 mm. Cortical echoes are preserved.
* Left kidney : Measures 98 x 44 mm. Calyces are moderately dilated.
 Proximal end of DJ stent noted.
* URINARY BLADDER : Smooth walled. Distal end of DJ stent noted.
 No vesical calculus seen.
* UTERUS : Normal in size, outline unremarkable.
* OVARIES : Both ovaries appear unremarkable.
* No free fluid in the pelvis.
IMPRESSION :
* Left sided moderate hydronephrosis.
* DJ stent in situ on the left side.
```

The matching plan holds N13.30 (PRESENT), Z96.0 (PRESENT, status) and N21.0 (NEGATED). Every other organ is described as normal.

---

## 13. Using the data for NER

```
python -m synth.export_bio data/synth.jsonl data/synth.bio.tsv
```

Output: one token per line, three tab-separated columns (token, BIO tag, assertion), a blank line after each line of the report and an extra blank line between reports.

- Tokens are whitespace-split.
- Tags use the tight mention span when found, otherwise the whole snippet.
- All mentions are tagged `PROBLEM` (including negated ones). Assertion is a separate column.
- Only evidence spans the generator supplied are tagged. A repeated mention elsewhere in the same report stays `O`. This is a known limit, not full gold annotation.

---

## 14. Running it

### 14.1 Setup and plumbing test (no GPU)

```bash
pip install -r requirements.txt
python -m pytest -q                                        # 48 tests: validators, revision loop, radiology rules
python -m synth.run --n 40 --mock --out data/mock.jsonl    # whole pipeline with a mock model
python -m synth.run --n 20 --mock --scenario kub_stent_followup --out data/mock.jsonl
```

Mock reports are template-filled placeholders and test the plumbing only. Judge quality from real model output.

### 14.2 Real model, no server (Kaggle notebook `kaggle_run.ipynb`)

1. Sidebar: Accelerator **GPU T4 x2**, Internet **On**, Add Input: the `synth_coding` dataset.
2. Run the cells: copy the project, install `transformers accelerate faker pytest`, run the tests.
3. Load `Qwen/Qwen3.5-9B` in float16 across both T4s (T4 has no bfloat16). About 18 GB, about 19 GB first download. If memory or speed is a problem, use `Qwen/Qwen3.5-4B`, which fits on one T4.
4. The auditor is the same weights with `gen.view(0.2)` and `max_new_tokens = 600`.
5. Start with `N = 5`, check timings and rejects, then raise `N`. The loop appends after every record and skips seeds already done, so you can stop and resume.
6. Config used: `Config(family="radiology", rare_p=0.4, use_tools=False, max_revisions=1)`.
7. Run `python -m synth.export_bio ...` for the NER file. Outputs are in `/kaggle/working/data`. Use Save Version, Save & Run All, to get them in the Output panel.

### 14.3 OpenAI-compatible server (tool mode)

```bash
export SYNTH_BASE_URL=http://localhost:8000/v1 SYNTH_MODEL=Qwen/Qwen3.5-9B
python -m synth.run --n 200 --workers 4 --out data/synth.jsonl
```

For Qwen3.5-9B on vLLM: `--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3`. If the server will not do tool calling, add `--no-tools`.

### 14.4 Command-line options

| Option | Default | Meaning |
|---|---|---|
| `--n` | 20 | number of seeds |
| `--seed-start` | 0 | first seed |
| `--scenario` | random | force one scenario (also selects its family) |
| `--family` | `radiology` | `radiology` or `discharge` |
| `--rare-p` | 0.25 | chance of adding one rare code (per scenario's rare pool) |
| `--max-revisions` | 2 | revision rounds before rejecting |
| `--backend` | `api` | `api`, `hf` or `mock` |
| `--hf-model` | Qwen/Qwen3.5-9B | model for `--backend hf` |
| `--workers` | 4 | parallel records (forced to 1 for `hf`) |

`--uncertain-p` still exists, but radiology scenarios set their own uncertainty probability.

### 14.5 Observed behaviour and time

A first 5-seed run on 2 x T4 with the 9B model: 3 accepted, 2 rejected. Accepted records took 41-70 seconds each. One rejected seed took 371 seconds because of repeated attempts and an auditor that returned unreadable output. Both rejections traced to (a) a leftover placeholder whose words were scanned as a finding and (b) an unparseable auditor reply. Both are fixed (sections 9.6 and 11).

Planning figures: about 1-1.5 minutes per seed once those stalls are gone, and roughly 60-70 percent acceptance. For 50 accepted reports, run about 80 seeds (2 to 2.5 hours). Kaggle sessions and GPU quota are limited, so rely on the resume-safe loop.

---

## 15. Privacy

- The two sample PDFs carry a patient name and identifiers. The templates in the project are skeletons with `<PLACEHOLDERS>`. No readable real text is stored.
- Copy detection uses one-way hashes of 8-word phrases (`synth/reference_hashes.json`), which cannot be turned back into the original text.
- All generated identifiers come from Faker. Put the real names and IDs, one per line, in `private/blocklist.txt` on your own machine. Any report containing one is rejected, and `python -m synth.blocklist_filter in.jsonl out.jsonl` re-checks a finished file locally.
- Kaggle is a third-party service. Keep the blocklist empty there (it would put real identifiers on the service) and filter locally afterwards.
- Do not upload the original PDFs to any external service.

---

## 16. Quality assurance for you and your coder

1. **Code set.** The catalog is a seed list in ICD-10-CM. Verify every code and description against the set your project uses, and switch to WHO ICD-10 if the hospital codes with that.
2. **Uncertain findings.** "Probable" findings are kept with `coded: false`. Confirm this with your coder.
3. **Stone with hydronephrosis.** A stone with hydronephrosis may need the combination code N13.2. The catalog codes them separately for now.
4. **Wording.** The model must use the catalog's site-specific wording. Real reports often say just "calculus". Add forms in `catalog.py` once you see your real data.
5. **Layout.** Confirm the female abdomen and male KUB layouts with a radiologist.
6. **Read a sample.** Manually review 20 to 30 accepted reports for clinical sense, and check that the spans point at the right words.
7. **Use for training and edge cases, not headline numbers.** Synthetic reports come out cleaner than real ones and inherit the generator's habits. Use them for rare-code augmentation and tests, and report main results on real data.

---

## 17. Known limits

- Evidence spans are only the ones the model supplies. The BIO export does not tag repeated mentions elsewhere in the same report.
- The hidden-diagnosis check only knows the catalog's wording. A diagnosis outside the catalog is left to the auditor.
- Only problems (diagnoses and status findings) are tagged. Procedures, measurements and normal findings are not annotated.
- Sentence-level negation can hide a mistake that sits in the same sentence as a negation. The auditor is the second line of defence.
- The auditor is the same model as the generator, so it shares some blind spots. A stronger separate model as auditor would be better if one is available.
- Copy detection is statistical. A 0.40 floor allows standard radiology phrasing, so some wording resemblance to the samples is expected and acceptable.
- The reports are English, in one hospital's layout, with one fixed set of fake identifiers. They will not generalise to other layouts without new templates.

---

## 18. Extending the method

**Add a condition**: add a `_add(code, desc, kind, forms, sex=..., organ=...)` line to `catalog.py`, then include the code in a scenario pool. Add a `CONFLICTS` pair if it cannot coexist with another code.

**Add a scenario**: add an entry to `RAD_SCENARIOS` with template, age, sex, indications, `core` or `core_one`, `optional` and `opt_range`, `status`, `uncertain`, `negatable` and `neg_range`, and `rare`.

**Add a template (for example USG pelvis or thyroid)**: add an entry to `RAD_TEMPLATES` in `templates.py` with skeleton lines (tagged `M` or `F` where sex-dependent), `sections` and `sections_by_sex`, `required_substrings`, `organ_label`, `size_keys`, and `has_indication`. Add hashes of the real sample's 8-word phrases to `reference_hashes.json` for copy detection.

**Tune strictness**: `copy_floor` (templates), `min_score` and `max_revisions` (Config), `accept_unparsed_audit` (Config), `rare_p` (CLI).

---

## 19. File map

| File | Role |
|---|---|
| `synth/catalog.py` | conditions, conflicts, scenarios, `sample_plan`, measurements |
| `synth/templates.py` | skeletons, sections by sex, required header strings, copy floor |
| `synth/tools.py` | `make_patient`, tool schemas, tool dispatch |
| `synth/prompts.py` | generator and auditor personas, task prompt, revision prompt |
| `synth/validate.py` | all deterministic checks and offset computation |
| `synth/pipeline.py` | generation loop, revisions, audit, record assembly |
| `synth/llm.py` | model wrappers (API, local `transformers`), reply parser, mock backends |
| `synth/run.py` | command-line runner |
| `synth/export_bio.py` | token-level BIO export |
| `synth/blocklist_filter.py` | local identifier filter |
| `synth/reference_hashes.json` | one-way hashes of the sample reports |
| `kaggle_run.ipynb` | Kaggle notebook |
| `tests/` | 48 tests |
