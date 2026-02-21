# ⚡ LpW Learning Study Tool

A research tool for studying whether **Learning-per-Watt (LpW)** during AI tutoring predicts learning outcomes.

> Based on: *"Inference Energy and Latency in AI-Mediated Education"* — Khemani (2025)

---

## Research Design

| Phase | Duration | What happens |
|---|---|---|
| **Tutoring** | 60 minutes | Student chats with Phi-3 Mini about a topic. Latency & energy measured per response. |
| **Test** | 20 minutes | Student answers researcher-written questions. Scored automatically (MCQ) + AI-graded (short answer). |
| **Output** | — | One CSV row per student + full interaction log |

**Independent variables:** mean latency per session, mean energy per response, session LpW, Power Barrier hits  
**Dependent variable:** test score (%)  
**Hypotheses:** H1: Higher LpW → higher test score; H2: Lower latency → higher test score

---

## Setup (students — one time)

### 1. Install Python
Download from **https://python.org** (3.9+). Check "Add to PATH".

### 2. Install Ollama
Download from **https://ollama.com**. Install and let it run in the background.

### 3. Install dependencies
```bash
pip install requests psutil
```
For NVIDIA GPU power (more accurate energy readings):
```bash
pip install pynvml
```

---

## Running the study

```bash
python study.py
```

**Windows:** double-click `run_windows.bat`  
**Mac/Linux:** run `bash run_mac_linux.sh`

The tool will:
1. Ask for your name and grade
2. Let you pick a topic (from the test bank, or free topic)
3. Check Ollama + download Phi-3 Mini if needed (~2.3 GB, once only)
4. Run the **60-minute tutoring session**
5. Run the **20-minute test**
6. Show your results and save to the `data/` folder

---

## For the researcher — adding tests

Edit `tests/test_bank.json` to add topics. Two question types supported:

```json
{
  "my_topic_key": {
    "topic_label": "Display Name",
    "subject": "Science",
    "grade_level": "9-10",
    "questions": [
      {
        "id": "T_01",
        "type": "mcq",
        "text": "Question text here",
        "options": ["Option A", "Option B", "Option C", "Option D"],
        "answer": 1,
        "marks": 1
      },
      {
        "id": "T_02",
        "type": "short_answer",
        "text": "Question text here",
        "model_answer": "Full model answer for AI grading reference",
        "marks": 3,
        "keywords": ["key", "concept", "words"]
      }
    ],
    "total_marks": 17,
    "time_limit_minutes": 20
  }
}
```

**Recommended test structure (17 marks, 20 min):**
- 7 × MCQ (1 mark each) = 7 marks
- 2 × short answer (3 marks each) = 6 marks  
- 1 × extended answer (4 marks) = 4 marks

---

## Data collected per student

### `data/study_results.csv` — one row per student
```
session_id, timestamp, student_name, student_grade,
topic, os, cpu, gpu, ram_gb,
tutor_duration_min, num_exchanges,
mean_latency_s, mean_net_energy_j, mean_qped_auto,
mean_lpw, session_lpw, power_barrier_hits, total_tokens,
lpw_ratio_vs_fp16,
test_raw_score, test_total_marks, test_score_pct,
test_duration_min, questions_attempted,
mcq_accuracy_pct, short_score_pct
```

### `data/session_<id>.json` — full interaction log
Contains every question asked, every AI response, and per-response metrics (latency, energy, tokens, LpW).

---

## Analyzing collected data (researcher)

Collect the `data/` folders from students into one directory, then:

```bash
python analyze.py --dir path/to/collected/data
```

Outputs:
- **`merged_results.csv`** — clean dataset ready for SPSS / R / Excel
- **`correlations.txt`** — Pearson r and p-values for all key hypotheses

---

## Energy measurement notes

| What | How |
|---|---|
| **Idle baseline** | 5-second measurement before session starts |
| **CPU power** | Estimated from CPU utilisation × TDP (~8W/core) + 5W base |
| **GPU power** | Exact (if NVIDIA GPU + `pynvml` installed), else 0 |
| **Net energy** | `(total_power − idle_power) × latency_seconds` |
| **LpW** | `Qped / (net_energy_J × latency_s)` |

Energy readings are **estimates**, not direct hardware measurements. For publication, note this as a limitation and compare with paper's T4 GPU telemetry.

---

## Troubleshooting

**"Ollama is not running"** → Open Ollama from Applications/Start Menu  
**Slow responses (>30s)** → Normal on CPU-only laptops. This is actually useful data — it tests the Power Barrier effect  
**Model download stuck** → Use a faster network. The model is ~2.3 GB  
**Short-answer grading seems wrong** → AI grading is approximate. Researcher should review `session_*.json` logs and manually re-score for the paper

---

## Privacy

- All data stays on the student's computer in the `data/` folder
- Nothing is sent anywhere automatically
- Students share the `data/` folder with you directly (USB, email, Google Drive, etc.)
