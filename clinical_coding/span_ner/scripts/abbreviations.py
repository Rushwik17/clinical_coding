"""Clinical abbreviation expansion used as a second retrieval query.

The report's error analysis showed abbreviations ("ra", "nad", "vs", lab
mnemonics) are the main retrieval failures.  Two sources are combined:

1. a curated table of common discharge-summary abbreviations (below), and
2. abbreviations mined automatically from the training annotations
   (short surface form -> preferred name of its most frequent gold code),
   added at run time by `mined_abbreviations()`.

Expansion is only used to build an *extra* SapBERT query; the raw mention is
always queried too, so a wrong expansion cannot remove the right candidate.
"""
from __future__ import annotations

import re

CURATED = {
    # general / exam
    "nad": "no acute distress", "aox3": "alert and oriented", "a&o": "alert and oriented",
    "aaox3": "alert and oriented", "perrl": "pupils equal round reactive to light",
    "perrla": "pupils equal round reactive to light and accommodation",
    "eomi": "extraocular movements intact", "rrr": "regular rate and rhythm",
    "ctab": "clear to auscultation bilaterally", "cta": "clear to auscultation",
    "ntnd": "non tender non distended", "nt": "non tender", "nd": "non distended",
    "bs": "bowel sounds", "nabs": "normal active bowel sounds", "c/d/i": "clean dry intact",
    "wwp": "warm well perfused", "jvd": "jugular venous distension", "jvp": "jugular venous pressure",
    "heent": "head eyes ears nose throat", "mmm": "moist mucous membranes",
    "cn": "cranial nerves", "dtr": "deep tendon reflexes", "rom": "range of motion",
    "le": "lower extremity", "ue": "upper extremity", "bue": "bilateral upper extremities",
    "ble": "bilateral lower extremities", "luq": "left upper quadrant", "ruq": "right upper quadrant",
    "llq": "left lower quadrant", "rlq": "right lower quadrant",
    "ra": "room air", "vs": "vital signs", "t": "temperature", "hr": "heart rate",
    "bp": "blood pressure", "rr": "respiratory rate", "o2 sat": "oxygen saturation",
    "spo2": "oxygen saturation", "sat": "oxygen saturation", "wt": "body weight",
    "nc": "nasal cannula", "nrb": "non rebreather mask", "bipap": "bilevel positive airway pressure",
    "cpap": "continuous positive airway pressure",
    # history / problems
    "htn": "hypertension", "hld": "hyperlipidemia", "dm": "diabetes mellitus",
    "dm2": "type 2 diabetes mellitus", "t2dm": "type 2 diabetes mellitus", "iddm": "insulin dependent diabetes mellitus",
    "cad": "coronary artery disease", "chf": "congestive heart failure", "hf": "heart failure",
    "hfref": "heart failure with reduced ejection fraction", "hfpef": "heart failure with preserved ejection fraction",
    "afib": "atrial fibrillation", "af": "atrial fibrillation", "a fib": "atrial fibrillation",
    "mi": "myocardial infarction", "stemi": "st elevation myocardial infarction",
    "nstemi": "non st elevation myocardial infarction", "acs": "acute coronary syndrome",
    "copd": "chronic obstructive pulmonary disease", "osa": "obstructive sleep apnea",
    "ckd": "chronic kidney disease", "esrd": "end stage renal disease", "aki": "acute kidney injury",
    "arf": "acute renal failure", "uti": "urinary tract infection", "pna": "pneumonia",
    "cap": "community acquired pneumonia", "hcap": "healthcare associated pneumonia",
    "dvt": "deep vein thrombosis", "pe": "pulmonary embolism", "vte": "venous thromboembolism",
    "cva": "cerebrovascular accident", "tia": "transient ischemic attack", "sah": "subarachnoid hemorrhage",
    "ich": "intracranial hemorrhage", "sdh": "subdural hematoma", "gerd": "gastroesophageal reflux disease",
    "gib": "gastrointestinal bleed", "ugib": "upper gastrointestinal bleed", "lgib": "lower gastrointestinal bleed",
    "sbo": "small bowel obstruction", "brbpr": "bright red blood per rectum", "n/v": "nausea and vomiting",
    "n/v/d": "nausea vomiting diarrhea", "sob": "shortness of breath", "doe": "dyspnea on exertion",
    "cp": "chest pain", "abd": "abdomen", "loc": "loss of consciousness", "ams": "altered mental status",
    "etoh": "alcohol", "ivdu": "intravenous drug use", "hcv": "hepatitis c", "hbv": "hepatitis b",
    "hiv": "human immunodeficiency virus", "bph": "benign prostatic hyperplasia", "ra arthritis": "rheumatoid arthritis",
    "oa": "osteoarthritis", "sle": "systemic lupus erythematosus", "ibd": "inflammatory bowel disease",
    "dka": "diabetic ketoacidosis", "hhs": "hyperosmolar hyperglycemic state", "ards": "acute respiratory distress syndrome",
    "sirs": "systemic inflammatory response syndrome", "mrsa": "methicillin resistant staphylococcus aureus",
    "vre": "vancomycin resistant enterococcus", "cdiff": "clostridium difficile", "c diff": "clostridium difficile",
    "lbbb": "left bundle branch block", "rbbb": "right bundle branch block", "svt": "supraventricular tachycardia",
    "vt": "ventricular tachycardia", "vf": "ventricular fibrillation", "nsr": "normal sinus rhythm",
    "lvh": "left ventricular hypertrophy", "ef": "ejection fraction", "as": "aortic stenosis",
    "mr": "mitral regurgitation", "tr": "tricuspid regurgitation", "ar": "aortic regurgitation",
    "pvd": "peripheral vascular disease", "pad": "peripheral arterial disease", "aaa": "abdominal aortic aneurysm",
    # procedures / tests
    "cxr": "chest x ray", "ct": "computed tomography", "cta chest": "ct angiography chest",
    "mri": "magnetic resonance imaging", "mra": "magnetic resonance angiography", "us": "ultrasound",
    "ekg": "electrocardiogram", "ecg": "electrocardiogram", "tte": "transthoracic echocardiogram",
    "tee": "transesophageal echocardiogram", "echo": "echocardiogram", "egd": "esophagogastroduodenoscopy",
    "ercp": "endoscopic retrograde cholangiopancreatography", "cabg": "coronary artery bypass graft",
    "pci": "percutaneous coronary intervention", "cath": "cardiac catheterization", "lp": "lumbar puncture",
    "ett": "endotracheal tube", "ngt": "nasogastric tube", "peg": "percutaneous endoscopic gastrostomy",
    "picc": "peripherally inserted central catheter", "tpn": "total parenteral nutrition",
    "hd": "hemodialysis", "crrt": "continuous renal replacement therapy", "prbc": "packed red blood cells",
    "ffp": "fresh frozen plasma", "lap chole": "laparoscopic cholecystectomy", "orif": "open reduction internal fixation",
    "tka": "total knee arthroplasty", "tha": "total hip arthroplasty", "ua": "urinalysis",
    "ucx": "urine culture", "bcx": "blood culture", "abg": "arterial blood gas", "vbg": "venous blood gas",
    "pft": "pulmonary function test", "kub": "kidney ureter bladder x ray",
    # labs
    "wbc": "white blood cell count", "rbc": "red blood cell count", "hgb": "hemoglobin", "hb": "hemoglobin",
    "hct": "hematocrit", "plt": "platelet count", "mcv": "mean corpuscular volume",
    "mch": "mean corpuscular hemoglobin", "mchc": "mean corpuscular hemoglobin concentration",
    "rdw": "red cell distribution width", "na": "sodium", "k": "potassium", "cl": "chloride",
    "hco3": "bicarbonate", "bun": "blood urea nitrogen", "urean": "blood urea nitrogen", "cr": "creatinine",
    "creat": "creatinine", "glu": "glucose", "ca": "calcium", "mg": "magnesium", "phos": "phosphate",
    "angap": "anion gap", "ag": "anion gap", "alt": "alanine aminotransferase", "ast": "aspartate aminotransferase",
    "alk phos": "alkaline phosphatase", "alkphos": "alkaline phosphatase", "tbili": "total bilirubin",
    "totbili": "total bilirubin", "dbili": "direct bilirubin", "alb": "albumin", "ldh": "lactate dehydrogenase",
    "ck": "creatine kinase", "cpk": "creatine kinase", "ckmb": "creatine kinase mb", "ck-mb": "creatine kinase mb",
    "trop": "troponin", "tropt": "troponin t", "ctropnt": "troponin t", "bnp": "brain natriuretic peptide",
    "probnp": "pro brain natriuretic peptide", "inr": "international normalized ratio", "pt": "prothrombin time",
    "ptt": "partial thromboplastin time", "a1c": "hemoglobin a1c", "hba1c": "hemoglobin a1c",
    "tsh": "thyroid stimulating hormone", "esr": "erythrocyte sedimentation rate", "crp": "c reactive protein",
    "lact": "lactate", "lactate": "lactate", "neuts": "neutrophils", "lymphs": "lymphocytes", "monos": "monocytes",
    "eos": "eosinophils", "basos": "basophils", "pco2": "partial pressure of carbon dioxide",
    "po2": "partial pressure of oxygen", "ph": "ph", "ldl": "low density lipoprotein", "hdl": "high density lipoprotein",
    "trig": "triglycerides", "chol": "cholesterol", "ammonia": "ammonia",
    # meds / routes / misc
    "asa": "aspirin", "ntg": "nitroglycerin", "abx": "antibiotics", "ppi": "proton pump inhibitor",
    "nsaid": "nonsteroidal anti inflammatory drug", "iv": "intravenous", "po": "by mouth",
    "sq": "subcutaneous", "sc": "subcutaneous", "im": "intramuscular", "prn": "as needed",
    "ivf": "intravenous fluids", "s/p": "status post", "h/o": "history of", "r/o": "rule out",
    "f/u": "follow up", "w/u": "work up", "d/c": "discharge", "icu": "intensive care unit",
    "ed": "emergency department", "or": "operating room", "pt eval": "physical therapy evaluation",
    "ot": "occupational therapy", "snf": "skilled nursing facility", "rehab": "rehabilitation",
}

_TOKEN = re.compile(r"[a-z0-9]+(?:[/&\-][a-z0-9]+)*")


def expand(text_norm: str, table: dict[str, str]) -> str:
    """Whole-string lookup first, then token-wise expansion. Returns '' if
    nothing was expanded."""
    if text_norm in table:
        return table[text_norm]
    changed = False
    out = []
    last = 0
    for m in _TOKEN.finditer(text_norm):
        out.append(text_norm[last:m.start()])
        tok = m.group(0)
        if tok in table and len(tok) >= 2:
            out.append(table[tok])
            changed = True
        else:
            out.append(tok)
        last = m.end()
    out.append(text_norm[last:])
    return "".join(out).strip() if changed else ""


def mined_abbreviations(form_codes: dict[str, dict[str, int]], code_name: dict[str, str],
                        max_len: int = 6, min_count: int = 3, min_purity: float = 0.8) -> dict[str, str]:
    """Short, unambiguous training surface forms -> name of their gold concept."""
    out = {}
    for form, codes in form_codes.items():
        if len(form) > max_len or " " in form:
            continue
        tot = sum(codes.values())
        code, cnt = max(codes.items(), key=lambda x: x[1])
        if tot >= min_count and cnt / tot >= min_purity and code in code_name:
            name = code_name[code].lower()
            if name != form:
                out[form] = name
    return out


def build_table(form_codes=None, code_name=None) -> dict[str, str]:
    table = dict(CURATED)
    if form_codes and code_name:
        for k, v in mined_abbreviations(form_codes, code_name).items():
            table.setdefault(k, v)
    return table
