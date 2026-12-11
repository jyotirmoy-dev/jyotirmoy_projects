"""Answers questions from a text file (RAG), with a Dark Neon UI and self-tests.

UI:    python docqa.py
Test:  python docqa.py --test
Needs: GEMINI_API_KEY set in the environment, customtkinter installed.
"""
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from tkinter import filedialog
import customtkinter as ctk

# --- Theme & Neon Palette ---
BG_DARK = "#0d1117"
PANEL_DARK = "#161b22"
CARD_DARK = "#1f2630"
TEXT_MAIN = "#e6edf3"
TEXT_MUTED = "#8b949e"

NEON_CYAN = "#00f5d4"
NEON_BLUE = "#38bdf8"
NEON_PURPLE = "#c084fc"

UNKNOWN = "I don't know"
_CACHED_MODEL = None

# (question, text the answer must contain)
TESTS = [
    ("When does the library close?", "8"),
    ("How many books can I borrow?", "4"),
    ("What is the late fine for a book?", "2"),
    ("How much attendance do I need for exams?", "75"),
    ("What time do hostel gates close?", "9"),
    ("What is the late fee for semester fees?", "500"),
    ("Can I eat in the laboratory?", "no"),
    ("What CGPA is needed for the merit scholarship?", "8.5"),
    ("Who is the principal?", UNKNOWN),
    ("Is there a swimming pool?", UNKNOWN),
]


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def load_chunks(path="handbook.txt"):
    with open(path, encoding="utf-8") as f:
        return [c.strip() for c in f.read().split("\n\n") if c.strip()]


def retrieve(question, chunks, k=3):
    """Rank paragraphs by shared words; rare words count for more (TF-IDF)."""
    counts = [Counter(words(c)) for c in chunks]

    def score(count):
        total = 0.0
        for w in set(words(question)):
            found = sum(w in c for c in counts)
            if found:
                total += count[w] * math.log(1 + len(chunks) / found)
        return total

    order = sorted(range(len(chunks)), key=lambda i: score(counts[i]), reverse=True)
    return [chunks[i] for i in order[:k]]


def _list_generate_models(api_key: str, timeout: int = 20) -> list[str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    names = []
    for m in data.get("models", []):
        methods = m.get("supportedGenerationMethods") or []
        if "generateContent" in methods:
            short_name = m.get("name", "").split("/")[-1]
            if short_name:
                names.append(short_name)

    names.sort(key=lambda s: (0 if "flash" in s else 1, "lite" not in s, s))
    return names


def _call_gemini_model(model: str, prompt: str, api_key: str, timeout: int = 45) -> str:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.load(response)

    candidates = data.get("candidates") or []
    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise RuntimeError(f"Empty response from {model}")
    return text


def ask_llm(prompt: str) -> str:
    global _CACHED_MODEL
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY first")

    if _CACHED_MODEL:
        try:
            return _call_gemini_model(_CACHED_MODEL, prompt, key)
        except Exception:
            _CACHED_MODEL = None

    models = _list_generate_models(key)
    if not models:
        raise RuntimeError("No generateContent models available for this API key")

    last_err = None
    for model_name in models:
        try:
            reply = _call_gemini_model(model_name, prompt, key)
            _CACHED_MODEL = model_name
            return reply
        except urllib.error.HTTPError as err:
            last_err = err
            if err.code in (404, 400):
                continue
            raise
        except Exception as err:
            last_err = err
            continue

    raise RuntimeError(f"All available models failed. Last error: {last_err}")


def answer_with_context(question: str, chunks: list[str], k: int = 3) -> tuple[str, list[str]]:
    top_chunks = retrieve(question, chunks, k=k)
    context = "\n\n".join(top_chunks)
    reply = ask_llm(
        "Answer using only the context. Be brief. If the context does not contain "
        f"the answer, reply exactly: {UNKNOWN}\n\nContext:\n{context}\n\nQuestion: {question}"
    )
    return reply, top_chunks


def answer(question, chunks):
    reply, _ = answer_with_context(question, chunks)
    return reply


def is_correct(reply, expected):
    return re.search(
        rf"(?<![\w.]){re.escape(expected.lower())}(?!\w|\.\d)",
        reply.lower(),
    ) is not None


def run_test(chunks):
    passed = done = 0
    for question, expected in TESTS:
        try:
            reply = answer(question, chunks)
        except Exception as error:
            print("ERROR:", question, error)
            continue
        done += 1
        ok = is_correct(reply, expected)
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'} | {question} -> {reply}")
        time.sleep(5)  # stay under free-tier per-minute limits
    print(f"\nPassed {passed} of {done} completed tests ({len(TESTS)} planned).")


class DocQADashboard(ctk.CTk):
    def __init__(self, default_path="handbook.txt"):
        super().__init__()
        self.title("Document Q&A (RAG) | Gemini + TF-IDF")
        self.geometry("1080x680")
        self.configure(fg_color=BG_DARK)

        self._after_id = None
        self._closing = False
        self._asking = False
        self._result = None
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.doc_path = default_path
        self.chunks = []
        self.setup_ui()
        self.load_document(default_path)

    def on_close(self):
        self._closing = True
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        self.destroy()

    def setup_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        # --- Top Bar: Document Controls & Question Input ---
        top_frame = ctk.CTkFrame(self, fg_color=PANEL_DARK, corner_radius=16)
        top_frame.grid(row=0, column=0, padx=16, pady=(16, 8), sticky="ew")
        top_frame.grid_columnconfigure(1, weight=1)

        self.file_label = ctk.CTkLabel(
            top_frame,
            text="File: handbook.txt",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=NEON_BLUE,
        )
        self.file_label.grid(row=0, column=0, columnspan=2, padx=16, pady=(12, 4), sticky="w")

        ctk.CTkButton(
            top_frame,
            text="Load File",
            width=110,
            height=36,
            corner_radius=10,
            fg_color=CARD_DARK,
            hover_color="#30363d",
            border_width=1,
            border_color="#30363d",
            command=self.browse_file,
        ).grid(row=0, column=2, padx=(8, 16), pady=(12, 4), sticky="e")

        self.question_entry = ctk.CTkEntry(
            top_frame,
            placeholder_text="Ask a question about the document...",
            height=40,
            corner_radius=10,
            fg_color=CARD_DARK,
            border_color="#30363d",
            text_color=TEXT_MAIN,
            font=ctk.CTkFont(family="Segoe UI", size=13),
        )
        self.question_entry.grid(row=1, column=0, columnspan=2, padx=(16, 8), pady=(6, 14), sticky="ew")
        self.question_entry.bind("<Return>", lambda _e: self.ask_question())

        self.ask_btn = ctk.CTkButton(
            top_frame,
            text="Ask (Gemini RAG)",
            width=160,
            height=40,
            corner_radius=10,
            fg_color="transparent",
            border_width=2,
            border_color=NEON_CYAN,
            text_color=NEON_CYAN,
            hover_color="#132f38",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self.ask_question,
        )
        self.ask_btn.grid(row=1, column=2, padx=(8, 16), pady=(6, 14))

        # --- Bottom Area: Answer (Left) | Retrieved Context (Right) ---
        content_frame = ctk.CTkFrame(self, fg_color="transparent")
        content_frame.grid(row=1, column=0, padx=16, pady=(8, 16), sticky="nsew")
        content_frame.grid_columnconfigure(0, weight=1)
        content_frame.grid_columnconfigure(1, weight=1)
        content_frame.grid_rowconfigure(0, weight=1)

        # Answer Card
        ans_panel = ctk.CTkFrame(content_frame, fg_color=PANEL_DARK, corner_radius=16)
        ans_panel.grid(row=0, column=0, padx=(0, 8), sticky="nsew")
        ans_panel.grid_rowconfigure(1, weight=1)
        ans_panel.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            ans_panel,
            text="GEMINI ANSWER",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=NEON_CYAN,
        ).grid(row=0, column=0, padx=16, pady=(14, 6), sticky="w")

        self.answer_box = ctk.CTkTextbox(
            ans_panel,
            fg_color=CARD_DARK,
            text_color=TEXT_MAIN,
            corner_radius=12,
            font=ctk.CTkFont(family="Segoe UI", size=13),
            wrap="word",
        )
        self.answer_box.grid(row=1, column=0, padx=14, pady=(0, 14), sticky="nsew")
        self.answer_box.insert("1.0", "Ask a question above to get a grounded answer.")
        self.answer_box.configure(state="disabled")

        # Retrieved Context Card
        ctx_panel = ctk.CTkFrame(content_frame, fg_color=PANEL_DARK, corner_radius=16)
        ctx_panel.grid(row=0, column=1, padx=(8, 0), sticky="nsew")
        ctx_panel.grid_rowconfigure(1, weight=1)
        ctx_panel.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            ctx_panel,
            text="RETRIEVED CONTEXT (TOP-3 TF-IDF CHUNKS)",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=NEON_PURPLE,
        ).grid(row=0, column=0, padx=16, pady=(14, 6), sticky="w")

        self.context_box = ctk.CTkTextbox(
            ctx_panel,
            fg_color=CARD_DARK,
            text_color=TEXT_MUTED,
            corner_radius=12,
            font=ctk.CTkFont(family="Segoe UI", size=12),
            wrap="word",
        )
        self.context_box.grid(row=1, column=0, padx=14, pady=(0, 14), sticky="nsew")
        self.context_box.insert("1.0", "Top matching paragraphs will appear here.")
        self.context_box.configure(state="disabled")

    def _set_textbox(self, box, text):
        box.configure(state="normal")
        box.delete("1.0", "end")
        box.insert("1.0", text)
        box.configure(state="disabled")

    def load_document(self, path):
        try:
            self.chunks = load_chunks(path)
            self.doc_path = path
            name = os.path.basename(path)
            self.file_label.configure(
                text=f"File: {name} ({len(self.chunks)} chunks)",
                text_color=NEON_BLUE,
            )
        except Exception as err:
            self.chunks = []
            self.file_label.configure(
                text=f"Could not load {path}: {err}",
                text_color="#ff4d6d",
            )

    def browse_file(self):
        path = filedialog.askopenfilename(
            title="Select a text document",
            filetypes=[("Text files", "*.txt *.md"), ("All files", "*.*")],
        )
        if path:
            self.load_document(path)

    def ask_question(self):
        if self._closing or self._asking:
            return
        question = self.question_entry.get().strip()
        if not question:
            return
        if not self.chunks:
            self._set_textbox(self.answer_box, "Load a valid text file first.")
            return

        self._asking = True
        self._result = None
        self.ask_btn.configure(state="disabled", text="Thinking...")
        self._set_textbox(self.answer_box, "Retrieving context and querying Gemini...")

        def work():
            try:
                reply, top_chunks = answer_with_context(question, self.chunks)
                res = (reply, top_chunks)
            except Exception as error:
                res = (f"Error: {error}", [])
            if not self._closing:
                self._result = res

        threading.Thread(target=work, daemon=True).start()
        self._poll_result()

    def _poll_result(self):
        if self._closing:
            return
        if self._result is None:
            self._after_id = self.after(150, self._poll_result)
        else:
            self._after_id = None
            self._asking = False
            reply, top_chunks = self._result
            try:
                self.ask_btn.configure(state="normal", text="Ask (Gemini RAG)")
                self._set_textbox(self.answer_box, reply)
                if top_chunks:
                    formatted = "\n\n---\n\n".join(
                        f"[Chunk {i + 1}]\n{c}" for i, c in enumerate(top_chunks)
                    )
                    self._set_textbox(self.context_box, formatted)
            except Exception:
                pass


if __name__ == "__main__":
    if "--test" in sys.argv:
        run_test(load_chunks())
    else:
        ctk.set_appearance_mode("dark")
        app = DocQADashboard()
        app.mainloop()