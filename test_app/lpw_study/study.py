"""
LpW Learning Study Tool
=======================
A controlled study tool measuring whether Learning-per-Watt (LpW) during
AI tutoring sessions predicts student test performance.

Research design:
  Phase 1 — 60 min AI tutoring session (student asks questions on a topic)
  Phase 2 — 20 min researcher-written test on the same topic
  Output  — per-student CSV row + full interaction log for analysis

Variables:
  Independent: latency, net_energy_j, lpw (per interaction, per session)
  Dependent:   test_score_pct, test_score_raw
  Controls:    topic, grade, device (cpu/gpu), session_time_actual
"""

import os, sys, json, csv, time, uuid, threading, platform, subprocess, textwrap
from datetime import datetime
from pathlib import Path

# ── auto-install deps ─────────────────────────────────────────────────────────
def ensure(pkg, import_as=None):
    name = import_as or pkg
    try:
        __import__(name)
    except ImportError:
        print(f"  Installing {pkg}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

ensure("requests")
ensure("psutil")

import requests, psutil

GPU_AVAILABLE = False
try:
    import pynvml
    pynvml.nvmlInit()
    GPU_AVAILABLE = True
except Exception:
    pass

# ── config ────────────────────────────────────────────────────────────────────
OLLAMA_URL      = "http://localhost:11434"
MODEL           = "phi3:mini"
MAX_TOKENS      = 300
TEST_BANK_FILE  = Path(__file__).parent / "tests" / "test_bank.json"
DATA_DIR        = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

TUTOR_SYSTEM = """You are a patient, encouraging secondary school tutor.
Your job is to help a student understand their chapter topic.
Keep answers clear, use examples and analogies, scaffold step by step.
Never give more than 5 sentences unless the student asks for more detail.
Always end with a brief check-in question to keep the student thinking."""

STUDY_DURATION_SECS = 60 * 60   # 60 minutes
TEST_DURATION_SECS  = 20 * 60   # 20 minutes
POWER_BARRIER_LAT   = 10        # seconds — from paper
POWER_BARRIER_ENERGY= 1882      # joules  — from paper
PAPER_FP16_LPW      = 7.91e-4

# ── terminal colours ──────────────────────────────────────────────────────────
class C:
    R="\033[0m"; BOLD="\033[1m"; DIM="\033[2m"
    CYAN="\033[96m"; BLUE="\033[94m"; GREEN="\033[92m"
    YELLOW="\033[93m"; RED="\033[91m"; WHITE="\033[97m"
    MAGENTA="\033[95m"; BG="\033[40m"

def c(t, *codes): return "".join(codes)+str(t)+C.R
def hr(ch="─", col=C.DIM, w=66): print(c(ch*w, col))
def box(title, col=C.CYAN):
    hr("═", col); print(c(f"  {title}", col, C.BOLD)); hr("═", col)

def wrap_print(text, width=64, indent="  ", color=None):
    for line in textwrap.wrap(text, width):
        out = indent + line
        print(c(out, color) if color else out)

# ── power monitoring ──────────────────────────────────────────────────────────
class PowerMonitor:
    def __init__(self):
        self.samples=[]; self._on=False; self._t=None
    def _loop(self):
        cores = psutil.cpu_count(logical=False) or 4
        tdp   = min(cores * 8, 95)
        while self._on:
            pct   = psutil.cpu_percent(interval=0.25)
            cpu_w = (pct/100)*tdp + 5
            gpu_w = 0.0
            if GPU_AVAILABLE:
                try:
                    h = pynvml.nvmlDeviceGetHandleByIndex(0)
                    gpu_w = pynvml.nvmlDeviceGetPowerUsage(h)/1000.0
                except: pass
            self.samples.append({"cpu":cpu_w,"gpu":gpu_w,"tot":cpu_w+gpu_w})
    def start(self):
        self.samples=[]; self._on=True
        self._t=threading.Thread(target=self._loop,daemon=True); self._t.start()
    def stop(self):
        self._on=False
        if self._t: self._t.join(timeout=2)
    def mean(self):
        if not self.samples: return 0,0,0
        n=len(self.samples)
        return (sum(s["cpu"] for s in self.samples)/n,
                sum(s["gpu"] for s in self.samples)/n,
                sum(s["tot"] for s in self.samples)/n)

def measure_idle(secs=5):
    print(c(f"\n  📏 Measuring idle power ({secs}s, please wait)...", C.YELLOW))
    mon=PowerMonitor(); mon.start()
    for i in range(secs):
        print(f"     {i+1}/{secs}s", end="\r"); time.sleep(1)
    mon.stop()
    _,_,tot=mon.mean()
    print(c(f"     Idle baseline: {tot:.1f} W              ", C.GREEN))
    return tot

# ── ollama helpers ────────────────────────────────────────────────────────────
def ollama_ok():
    try: return requests.get(f"{OLLAMA_URL}/api/tags",timeout=4).ok
    except: return False

def model_ready():
    try:
        tags=requests.get(f"{OLLAMA_URL}/api/tags",timeout=4).json()
        return any(MODEL.split(":")[0] in m["name"] for m in tags.get("models",[]))
    except: return False

def pull_model():
    print(c(f"\n  ⬇  Pulling {MODEL} (~2.3 GB, first time only)...", C.YELLOW))
    r=requests.post(f"{OLLAMA_URL}/api/pull",json={"name":MODEL,"stream":True},stream=True,timeout=600)
    last=""
    for line in r.iter_lines():
        if line:
            d=json.loads(line); s=d.get("status","")
            if s!=last: print(f"     {s}",end="\r"); last=s
            if d.get("status")=="success": break
    print(c(f"\n     ✅ {MODEL} ready!                   ", C.GREEN))

# ── single inference with measurement ────────────────────────────────────────
def infer(messages, idle_w):
    """Run one chat turn; return (reply_text, metrics_dict)."""
    mon=PowerMonitor()
    spin=["⠋","⠙","⠹","⠸","⠼","⠴","⠦","⠧","⠇","⠏"]
    si=[0]; done=[False]

    def _spin():
        while not done[0]:
            print(c(f"  {spin[si[0]%len(spin)]} Phi-3 thinking...", C.DIM), end="\r")
            si[0]+=1; time.sleep(0.1)
    threading.Thread(target=_spin,daemon=True).start()

    payload={
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "options": {"num_predict": MAX_TOKENS, "temperature": 0}
    }

    mon.start()
    t0=time.perf_counter()
    try:
        resp=requests.post(f"{OLLAMA_URL}/api/chat",json=payload,timeout=300)
        t1=time.perf_counter()
    except Exception as e:
        done[0]=True; mon.stop(); return None, {"error":str(e)}
    done[0]=True; time.sleep(0.1); mon.stop()

    lat = t1-t0
    _,_,tot_w = mon.mean()
    net_w   = max(0, tot_w - idle_w)
    gross_j = tot_w * lat
    net_j   = max(0.01, net_w * lat)

    data = resp.json()
    text = data.get("message",{}).get("content","") or data.get("response","")
    toks = data.get("eval_count", len(text.split()))

    # simple quality heuristic (researcher replaces with rubric ratings)
    q = 5.0
    words = len(text.split())
    if words > 120: q += 1.0
    elif words > 60: q += 0.4
    elif words < 20: q -= 1.5
    for kw in ["step","example","because","therefore","imagine","for instance"]:
        if kw in text.lower(): q += 0.3
    q = round(min(9.5, max(1.0, q)), 2)

    lpw = q / (net_j * lat) if (net_j > 0 and lat > 0) else 0

    return text, {
        "latency_s":    round(lat, 3),
        "net_power_w":  round(net_w, 2),
        "total_power_w":round(tot_w, 2),
        "idle_power_w": round(idle_w, 2),
        "gross_energy_j":round(gross_j, 2),
        "net_energy_j": round(net_j, 2),
        "tokens":       toks,
        "qped_auto":    q,
        "lpw":          round(lpw, 8),
        "power_barrier":int(lat > POWER_BARRIER_LAT or net_j > POWER_BARRIER_ENERGY),
    }

# ── test engine ───────────────────────────────────────────────────────────────
def load_tests():
    if not TEST_BANK_FILE.exists():
        return {}
    with open(TEST_BANK_FILE, encoding="utf-8") as f:
        raw = json.load(f)
    return {k:v for k,v in raw.items() if not k.startswith("_")}

def grade_short_answer(question, student_answer, idle_w):
    """Ask AI to grade a short-answer response, return score 0–marks."""
    prompt = f"""You are grading a student's short-answer response.

Question: {question['text']}
Model answer: {question['model_answer']}
Key concepts required: {', '.join(question.get('keywords',[]))}
Maximum marks: {question['marks']}

Student answered: "{student_answer}"

Grade this response. Award marks based on:
- Accuracy of scientific/factual content
- Presence of key concepts
- Quality of explanation

Reply with ONLY a JSON object like:
{{"score": 2, "feedback": "Good mention of chlorophyll but missed the role of light energy."}}"""

    msgs = [{"role":"user","content":prompt}]
    reply, _ = infer(msgs, idle_w)
    try:
        # extract JSON from reply
        start = reply.find("{"); end = reply.rfind("}")+1
        data = json.loads(reply[start:end])
        score = min(int(data.get("score",0)), question["marks"])
        feedback = data.get("feedback","")
        return score, feedback
    except:
        return 0, "Could not parse AI grading."

def run_test(test_def, idle_w, student_info):
    """Run the 20-minute test. Returns (raw_score, pct_score, responses list)."""
    box(f"📝 TEST — {test_def['topic_label']} | {test_def['time_limit_minutes']} minutes", C.MAGENTA)
    print(c(f"\n  You have {test_def['time_limit_minutes']} minutes.", C.YELLOW))
    print(c("  Answer each question. Type your answer and press Enter.", C.DIM))
    print(c("  For MCQ: type the letter (A/B/C/D).", C.DIM))
    print(c("  For short answer: write as much as you know.", C.DIM))
    input(c("\n  Press Enter when ready to start the timer...", C.CYAN))

    t_start = time.time()
    deadline = t_start + test_def["time_limit_minutes"] * 60
    questions = test_def["questions"]
    total_marks = test_def["total_marks"]
    raw_score = 0
    responses = []

    for i, q in enumerate(questions, 1):
        elapsed = time.time() - t_start
        remaining = max(0, deadline - time.time())
        mins_left = int(remaining // 60); secs_left = int(remaining % 60)

        if time.time() > deadline:
            print(c("\n  ⏰ Time's up!", C.RED, C.BOLD))
            break

        hr()
        print(c(f"\n  Q{i}/{len(questions)}  [{q['id']}]  ⏱ {mins_left}:{secs_left:02d} remaining", C.WHITE, C.BOLD))
        print()
        wrap_print(q["text"], color=C.WHITE)
        print()

        if q["type"] == "mcq":
            letters = ["A","B","C","D"]
            for li, opt in enumerate(q["options"]):
                print(f"     {letters[li]}) {opt}")
            print()
            while True:
                ans = input("  Your answer (A/B/C/D): ").strip().upper()
                if ans in letters: break
                print(c("  Please enter A, B, C, or D.", C.RED))

            chosen_idx = letters.index(ans)
            correct = chosen_idx == q["answer"]
            marks_awarded = q["marks"] if correct else 0
            raw_score += marks_awarded
            feedback = c("✅ Correct", C.GREEN) if correct else c(f"❌ Incorrect. Answer: {letters[q['answer']]}) {q['options'][q['answer']]}", C.RED)
            print(f"  {feedback}  [{marks_awarded}/{q['marks']} marks]\n")

            responses.append({
                "q_id": q["id"], "type": "mcq", "student_answer": ans,
                "correct_answer": letters[q["answer"]], "correct": int(correct),
                "marks_awarded": marks_awarded, "marks_possible": q["marks"],
                "ai_feedback": "",
                "time_taken_s": round(time.time()-t_start-elapsed, 1)
            })

        elif q["type"] == "short_answer":
            print(c(f"  [{q['marks']} marks] Write your answer below. Press Enter twice when done.", C.DIM))
            lines = []
            while True:
                line = input()
                if line == "" and lines and lines[-1] == "":
                    break
                lines.append(line)
            student_ans = "\n".join(lines[:-1] if lines and lines[-1]=="" else lines).strip()

            if not student_ans:
                marks_awarded = 0
                ai_feedback   = "No answer provided."
            else:
                print(c("  ⏳ Grading...", C.DIM))
                marks_awarded, ai_feedback = grade_short_answer(q, student_ans, idle_w)

            raw_score += marks_awarded
            grade_color = C.GREEN if marks_awarded >= q["marks"]*0.7 else C.YELLOW if marks_awarded > 0 else C.RED
            print(c(f"  Score: {marks_awarded}/{q['marks']} marks", grade_color, C.BOLD))
            print(c(f"  Feedback: {ai_feedback}\n", C.DIM))

            responses.append({
                "q_id": q["id"], "type": "short_answer", "student_answer": student_ans,
                "correct_answer": q["model_answer"][:120], "correct": int(marks_awarded >= q["marks"]*0.6),
                "marks_awarded": marks_awarded, "marks_possible": q["marks"],
                "ai_feedback": ai_feedback,
                "time_taken_s": round(time.time()-t_start-elapsed, 1)
            })

    pct = round((raw_score / total_marks) * 100, 1)
    return raw_score, pct, responses

# ── save data ─────────────────────────────────────────────────────────────────
def save_session(session):
    sid = session["meta"]["session_id"]

    # 1. Full interaction log (JSON)
    log_path = DATA_DIR / f"session_{sid}.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(session, f, indent=2, ensure_ascii=False)

    # 2. Summary CSV row (one row per student for cross-student analysis)
    csv_path = DATA_DIR / "study_results.csv"
    meta = session["meta"]
    tutor = session["tutor_metrics"]
    test  = session["test_metrics"]
    row = {
        "session_id":           sid,
        "timestamp":            meta["timestamp"],
        "student_name":         meta["student_name"],
        "student_grade":        meta["student_grade"],
        "topic":                meta["topic"],
        "topic_key":            meta["topic_key"],
        "os":                   meta["os"],
        "cpu":                  meta["cpu"][:50],
        "gpu":                  meta["gpu"],
        "ram_gb":               meta["ram_gb"],
        # tutor session metrics
        "tutor_duration_min":   round(tutor["duration_s"]/60, 2),
        "num_exchanges":        tutor["num_exchanges"],
        "mean_latency_s":       tutor["mean_latency_s"],
        "mean_net_energy_j":    tutor["mean_net_energy_j"],
        "mean_qped_auto":       tutor["mean_qped_auto"],
        "mean_lpw":             tutor["mean_lpw"],
        "session_lpw":          tutor["session_lpw"],
        "power_barrier_hits":   tutor["power_barrier_hits"],
        "total_tokens":         tutor["total_tokens"],
        "lpw_ratio_vs_fp16":    round(tutor["session_lpw"] / PAPER_FP16_LPW, 4),
        # test metrics
        "test_topic":           test["topic_label"],
        "test_raw_score":       test["raw_score"],
        "test_total_marks":     test["total_marks"],
        "test_score_pct":       test["score_pct"],
        "test_duration_min":    round(test["duration_s"]/60, 2),
        "test_questions_attempted": test["questions_attempted"],
        "mcq_accuracy_pct":     test["mcq_accuracy_pct"],
        "short_score_pct":      test["short_score_pct"],
    }
    exists = csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists: w.writeheader()
        w.writerow(row)

    return log_path, csv_path

# ── tutor session ──────────────────────────────────────────────────────────────
def run_tutor_session(topic, idle_w, duration_secs):
    box(f"📚 TUTORING SESSION — {topic}", C.CYAN)

    print(c(f"""
  You have {duration_secs//60} minutes to learn about: {c(topic, C.WHITE, C.BOLD)}

  Ask the AI tutor anything about this topic.
  Tips for getting the most out of this session:
    • Ask for explanations of concepts you don't understand
    • Ask for examples and worked problems
    • Ask follow-up questions to go deeper
    • Ask "can you quiz me?" to test yourself mid-session

  Type {c("'done'", C.YELLOW)} to end the session early.
  Type {c("'time'", C.YELLOW)} to see how much time remains.
""", C.DIM))
    input(c("  Press Enter to start the 60-minute timer...\n", C.GREEN))

    messages = [{"role":"system","content":TUTOR_SYSTEM}]
    messages.append({"role":"user","content":f"I'm going to study: {topic}. Please give me a brief overview of the key concepts I should know."})

    t_start = time.time()
    deadline = t_start + duration_secs
    exchanges = []
    interaction_metrics = []

    # initial overview
    print(c(f"\n  🤖 Phi-3:", C.CYAN, C.BOLD))
    reply, metrics = infer(messages, idle_w)
    if reply:
        messages.append({"role":"assistant","content":reply})
        wrap_print(reply, color=C.WHITE)
        interaction_metrics.append(metrics)

        lat_color = C.GREEN if metrics["latency_s"] < 10 else C.YELLOW if metrics["latency_s"] < 30 else C.RED
        print(c(f"\n  ⚡ {metrics['latency_s']:.1f}s | {metrics['net_energy_j']:.0f}J | LpW {metrics['lpw']:.2e}", lat_color))
        exchanges.append({"role":"tutor","content":reply,"metrics":metrics})

    print()

    while time.time() < deadline:
        remaining = int(deadline - time.time())
        mins = remaining // 60; secs = remaining % 60

        # time warnings
        if remaining in range(295, 305):
            print(c("\n  ⏰ 5 minutes remaining in your study session!\n", C.YELLOW, C.BOLD))
        if remaining in range(55, 65):
            print(c("\n  ⏰ 1 minute remaining! Wrap up your questions.\n", C.RED, C.BOLD))

        user_in = input(c(f"  You [{mins}:{secs:02d}]: ", C.BLUE)).strip()
        if not user_in: continue
        if user_in.lower() == "done": break
        if user_in.lower() == "time":
            print(c(f"  ⏱ {mins}:{secs:02d} remaining\n", C.YELLOW)); continue

        exchanges.append({"role":"student","content":user_in})
        messages.append({"role":"user","content":user_in})

        print(c(f"\n  🤖 Phi-3:", C.CYAN, C.BOLD))
        reply, metrics = infer(messages, idle_w)

        if reply:
            messages.append({"role":"assistant","content":reply})
            wrap_print(reply, color=C.WHITE)
            interaction_metrics.append(metrics)

            lat_color = C.GREEN if metrics["latency_s"] < 10 else C.YELLOW if metrics["latency_s"] < 30 else C.RED
            pb_warn = c(" ⚠ POWER BARRIER", C.RED) if metrics["power_barrier"] else ""
            print(c(f"\n  ⚡ {metrics['latency_s']:.1f}s | {metrics['net_energy_j']:.0f}J | LpW {metrics['lpw']:.2e}", lat_color) + pb_warn)
            exchanges.append({"role":"tutor","content":reply,"metrics":metrics})
        print()

    actual_duration = time.time() - t_start

    # aggregate tutor metrics
    if interaction_metrics:
        lats   = [m["latency_s"]    for m in interaction_metrics]
        energies=[m["net_energy_j"] for m in interaction_metrics]
        qpeds  = [m["qped_auto"]    for m in interaction_metrics]
        lpws   = [m["lpw"]          for m in interaction_metrics]
        pb_hits= sum(m["power_barrier"] for m in interaction_metrics)
        toks   = sum(m["tokens"]    for m in interaction_metrics)
        n = len(interaction_metrics)
        mean_lat = sum(lats)/n; mean_e=sum(energies)/n
        mean_q  = sum(qpeds)/n; mean_lpw=sum(lpws)/n
        # session-level LpW: total quality / total (energy × latency)
        tot_e  = sum(energies); tot_lat = sum(lats)
        sess_lpw = (mean_q * n) / (tot_e * tot_lat) if (tot_e * tot_lat) > 0 else 0
    else:
        lats=energies=qpeds=lpws=[0]; n=0
        mean_lat=mean_e=mean_q=mean_lpw=sess_lpw=0
        pb_hits=toks=0

    print(c(f"\n  Session ended. Duration: {actual_duration/60:.1f} min | {n} exchanges\n", C.DIM))

    return exchanges, {
        "duration_s":       round(actual_duration, 1),
        "num_exchanges":    n,
        "mean_latency_s":   round(mean_lat, 3),
        "mean_net_energy_j":round(mean_e, 2),
        "mean_qped_auto":   round(mean_q, 3),
        "mean_lpw":         round(mean_lpw, 8),
        "session_lpw":      round(sess_lpw, 8),
        "power_barrier_hits":pb_hits,
        "total_tokens":     toks,
        "per_interaction":  interaction_metrics,
    }

# ── display final summary ─────────────────────────────────────────────────────
def show_summary(tutor_m, test_raw, test_pct, test_total, test_responses, topic_label):
    box("📊 SESSION COMPLETE — YOUR RESULTS", C.GREEN)
    print()

    grade_col = C.GREEN if test_pct >= 70 else C.YELLOW if test_pct >= 50 else C.RED
    print(c(f"  TEST SCORE:  {test_raw}/{test_total}  ({test_pct}%)", grade_col, C.BOLD))
    print()

    print(c("  Tutoring session:", C.WHITE, C.BOLD))
    print(f"    Exchanges:        {tutor_m['num_exchanges']}")
    print(f"    Mean latency:     {tutor_m['mean_latency_s']:.1f}s")
    print(f"    Mean energy/resp: {tutor_m['mean_net_energy_j']:.0f} J")
    print(f"    Session LpW:      {tutor_m['session_lpw']:.3e} (J·s)⁻¹")
    ratio = tutor_m['session_lpw'] / PAPER_FP16_LPW
    ratio_col = C.GREEN if ratio >= 0.5 else C.RED
    print(c(f"    LpW vs paper:     {ratio:.2f}× vs FP16 reference", ratio_col))
    print(f"    Power Barrier:    {tutor_m['power_barrier_hits']} hit(s)")
    print()

    print(c("  Question breakdown:", C.WHITE, C.BOLD))
    for r in test_responses:
        mark_col = C.GREEN if r["marks_awarded"] == r["marks_possible"] else C.YELLOW if r["marks_awarded"] > 0 else C.RED
        fb = f" — {r['ai_feedback'][:60]}..." if r.get("ai_feedback") else ""
        print(c(f"    {r['q_id']}: {r['marks_awarded']}/{r['marks_possible']}{fb}", mark_col))
    print()

# ── main ──────────────────────────────────────────────────────────────────────
def main():
    os.system("cls" if os.name=="nt" else "clear")
    box("⚡  LpW LEARNING STUDY TOOL", C.CYAN)
    print(c("""
  This tool runs a 60-minute AI tutoring session on a topic of your
  choice, followed by a 20-minute test. Your session data is saved
  anonymously for educational research on AI energy efficiency.

  Based on: Khemani (2025) — Learning-per-Watt in AI-Mediated Education
""", C.DIM))

    # ── student info ──────────────────────────────────────────────────────────
    print(c("  STEP 1 — Your Details", C.WHITE, C.BOLD)); hr()
    student_name  = input("  Your name (or initials for anonymity): ").strip() or "Student"
    student_grade = input("  Your grade / class: ").strip() or "Unknown"
    print()

    # ── topic ─────────────────────────────────────────────────────────────────
    print(c("  STEP 2 — Choose a Topic", C.WHITE, C.BOLD)); hr()
    tests = load_tests()
    if tests:
        print(c("  Pre-written tests available (researcher can grade accurately):", C.GREEN))
        keys = list(tests.keys())
        for i, k in enumerate(keys, 1):
            t = tests[k]
            print(f"     {i}. {t['topic_label']}  [{t['subject']} | Grade {t['grade_level']}]")
        print(c(f"     {len(keys)+1}. Other (free topic — AI tutors but no scored test)", C.DIM))
        print()
        while True:
            ch = input(f"  Choose [1–{len(keys)+1}]: ").strip()
            try:
                idx = int(ch) - 1
                if 0 <= idx < len(keys):
                    topic_key   = keys[idx]
                    topic_label = tests[topic_key]["topic_label"]
                    test_def    = tests[topic_key]
                    break
                elif idx == len(keys):
                    topic_label = input("  Type your topic: ").strip() or "General Science"
                    topic_key   = "free"
                    test_def    = None
                    break
            except ValueError: pass
            print(c("  Please enter a valid number.", C.RED))
    else:
        topic_label = input("  Type your topic (e.g. Photosynthesis): ").strip() or "General Science"
        topic_key   = "free"
        test_def    = None

    # ── system checks ─────────────────────────────────────────────────────────
    print()
    print(c("  STEP 3 — System Check", C.WHITE, C.BOLD)); hr()

    sysinfo = {
        "os":   platform.system()+" "+platform.release(),
        "cpu":  (platform.processor() or platform.machine())[:60],
        "ram_gb": round(psutil.virtual_memory().total/(1024**3),1),
        "gpu":  "None",
        "session_id": str(uuid.uuid4())[:12],
        "timestamp":  datetime.now().isoformat(),
        "student_name": student_name,
        "student_grade": student_grade,
        "topic":        topic_label,
        "topic_key":    topic_key,
    }
    if GPU_AVAILABLE:
        try:
            h=pynvml.nvmlDeviceGetHandleByIndex(0)
            g=pynvml.nvmlDeviceGetName(h)
            sysinfo["gpu"] = g.decode() if isinstance(g,bytes) else g
        except: pass

    print(f"  OS:  {sysinfo['os']}")
    print(f"  CPU: {sysinfo['cpu']}")
    print(f"  GPU: {sysinfo['gpu']}")
    print(f"  RAM: {sysinfo['ram_gb']} GB")
    print()

    if not ollama_ok():
        print(c("""
  ❌ Ollama is not running!
  1. Download from https://ollama.com
  2. Install it and let it run in the background
  3. Restart this script
""", C.RED))
        input("  Press Enter to exit..."); sys.exit(1)
    print(c("  ✅ Ollama running", C.GREEN))

    if not model_ready():
        pull_model()
    print(c(f"  ✅ {MODEL} ready", C.GREEN))

    idle_w = measure_idle(5)
    print()

    # ── confirm ───────────────────────────────────────────────────────────────
    print(c("  READY TO BEGIN", C.CYAN, C.BOLD)); hr()
    print(c(f"""
  Topic:        {topic_label}
  Study time:   60 minutes
  Test time:    20 minutes  {"(scored)" if test_def else "(no test — free topic)"}
  Total time:   ~80 minutes
""", C.WHITE))
    go = input(c("  Start now? (Y/n): ", C.GREEN)).strip().lower()
    if go == "n":
        print("  Cancelled."); sys.exit(0)

    # ── PHASE 1: tutor ────────────────────────────────────────────────────────
    exchanges, tutor_metrics = run_tutor_session(topic_label, idle_w, STUDY_DURATION_SECS)

    # ── PHASE 2: test ─────────────────────────────────────────────────────────
    test_raw = test_pct = 0
    test_responses = []
    test_meta = {}

    if test_def:
        box("⏸  STUDY SESSION COMPLETE — STARTING TEST IN 30 SECONDS", C.MAGENTA)
        print(c("  Put away any notes. The test begins shortly.\n", C.YELLOW))
        for i in range(30, 0, -1):
            print(f"  Starting in {i}s...   ", end="\r"); time.sleep(1)

        t_test_start = time.time()
        test_raw, test_pct, test_responses = run_test(test_def, idle_w, sysinfo)
        t_test_end   = time.time()

        mcq_r  = [r for r in test_responses if r["type"]=="mcq"]
        short_r= [r for r in test_responses if r["type"]=="short_answer"]
        mcq_pct  = round(100*sum(r["marks_awarded"] for r in mcq_r)/sum(r["marks_possible"] for r in mcq_r),1) if mcq_r else 0
        short_pct= round(100*sum(r["marks_awarded"] for r in short_r)/sum(r["marks_possible"] for r in short_r),1) if short_r else 0

        test_meta = {
            "topic_label":           test_def["topic_label"],
            "raw_score":             test_raw,
            "total_marks":           test_def["total_marks"],
            "score_pct":             test_pct,
            "duration_s":            round(t_test_end-t_test_start,1),
            "questions_attempted":   len(test_responses),
            "mcq_accuracy_pct":      mcq_pct,
            "short_score_pct":       short_pct,
            "responses":             test_responses,
        }
        show_summary(tutor_metrics, test_raw, test_pct, test_def["total_marks"], test_responses, topic_label)
    else:
        test_meta = {
            "topic_label": topic_label, "raw_score":0,"total_marks":0,
            "score_pct":0,"duration_s":0,"questions_attempted":0,
            "mcq_accuracy_pct":0,"short_score_pct":0,"responses":[],
        }
        box("SESSION COMPLETE", C.GREEN)
        print(c(f"\n  No pre-written test for '{topic_label}'.", C.DIM))
        print(c("  Tutoring data was saved for latency/energy analysis.\n", C.DIM))

    # ── save ──────────────────────────────────────────────────────────────────
    session = {
        "meta":          sysinfo,
        "tutor_log":     exchanges,
        "tutor_metrics": tutor_metrics,
        "test_metrics":  test_meta,
    }
    log_path, csv_path = save_session(session)

    print(c("  Data saved:", C.GREEN, C.BOLD))
    print(f"    Full log → {log_path}")
    print(f"    CSV row  → {csv_path}")
    print(c("\n  Please send the 'data' folder to your teacher.", C.YELLOW, C.BOLD))
    print()
    input(c("  Press Enter to exit.", C.DIM))

if __name__ == "__main__":
    main()
