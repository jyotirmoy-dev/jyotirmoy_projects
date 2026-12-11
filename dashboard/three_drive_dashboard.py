import os
import json
import threading
import urllib.error
import urllib.request
import numpy as np
import customtkinter as ctk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# --- Theme & Neon Palette ---
BG_DARK = "#0d1117"
PANEL_DARK = "#161b22"
CARD_DARK = "#1f2630"
TEXT_MAIN = "#e6edf3"
TEXT_MUTED = "#8b949e"

NEON_CYAN = "#00f5d4"    # HOMEOSTATIC
NEON_AMBER = "#ffb703"   # UNDER-STIMULATED
NEON_RED = "#ff4d6d"     # OVERWHELMED
NEON_BLUE = "#38bdf8"    # Social Drive
NEON_PURPLE = "#c084fc"  # Stimulation Drive

_CACHED_MODEL = None


def _list_generate_models(api_key: str, timeout: int = 20) -> list[str]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    names = []
    for m in data.get("models", []):
        methods = m.get("supportedGenerationMethods") or []
        if "generateContent" in methods:
            raw_name = m.get("name", "")
            short_name = raw_name.split("/")[-1]
            if short_name:
                names.append(short_name)

    # Prefer flash / lighter models first when available
    names.sort(key=lambda s: (0 if "flash" in s else 1, "lite" not in s, s))
    return names


def _call_gemini_model(model: str, prompt: str, api_key: str, timeout: int = 45) -> str:
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}]
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    candidates = data.get("candidates") or []
    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise RuntimeError(f"Empty response from {model}")
    return text


def ask_llm(prompt: str) -> str:
    global _CACHED_MODEL
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set GEMINI_API_KEY first")

    if _CACHED_MODEL:
        try:
            return _call_gemini_model(_CACHED_MODEL, prompt, api_key)
        except Exception:
            _CACHED_MODEL = None

    models = _list_generate_models(api_key)
    if not models:
        raise RuntimeError("No generateContent models available for this API key")

    last_err = None
    for model_name in models:
        try:
            reply = _call_gemini_model(model_name, prompt, api_key)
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


class ThreeDriveDashboard(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Three-Drive Dashboard | Social Robotics")
        self.geometry("1150x720")
        self.configure(fg_color=BG_DARK)

        self._after_id = None
        self._closing = False
        self._speaking = False
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        # Simulation state
        self.max_steps = 100
        self.social = [50.0] * 25 + list(np.linspace(50, 2, 40)) + [2.0] * 35
        self.stimulation = [50.0] * 25 + list(np.linspace(50, 2, 40)) + [2.0] * 35
        self.fatigue = [20.0] * 25 + list(np.linspace(20, 68, 75))
        self.current_regime = "UNDER-STIMULATED"
        self.reply = None

        self.setup_ui()
        self.update_regime()
        self.update_plots()

    def on_close(self):
        self._closing = True
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        try:
            plt.close(self.fig)
        except Exception:
            pass
        self.destroy()

    def setup_ui(self):
        # Main grid: Left (Charts) | Right (Face + Controls)
        self.grid_columnconfigure(0, weight=3)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # --- Left Panel: Dark Matplotlib Charts ---
        chart_frame = ctk.CTkFrame(self, fg_color=PANEL_DARK, corner_radius=16)
        chart_frame.grid(row=0, column=0, padx=(16, 8), pady=16, sticky="nsew")

        plt.style.use("dark_background")
        self.fig, self.axes = plt.subplots(3, 1, figsize=(7, 6.5), dpi=100)
        self.fig.patch.set_facecolor(PANEL_DARK)
        self.fig.subplots_adjust(
            hspace=0.45, left=0.1, right=0.96, top=0.94, bottom=0.08
        )

        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=12, pady=12)

        # --- Right Panel: Robot Face & Controls ---
        right_frame = ctk.CTkFrame(self, fg_color=PANEL_DARK, corner_radius=16)
        right_frame.grid(row=0, column=1, padx=(8, 16), pady=16, sticky="nsew")

        # Robot Face Canvas
        self.face_canvas = ctk.CTkCanvas(
            right_frame, width=180, height=180, bg=PANEL_DARK, highlightthickness=0
        )
        self.face_canvas.pack(pady=(20, 8))

        # Status Badge
        self.status_label = ctk.CTkLabel(
            right_frame,
            text="STATUS: UNDER-STIMULATED",
            font=ctk.CTkFont(family="Segoe UI", size=13, weight="bold"),
            text_color=NEON_AMBER,
        )
        self.status_label.pack(pady=(0, 14))

        # Simulator Title
        ctk.CTkLabel(
            right_frame,
            text="STIMULUS SIMULATOR",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            text_color=TEXT_MUTED,
        ).pack(pady=(4, 8))

        # Action Buttons
        btn_style = {
            "height": 38,
            "corner_radius": 10,
            "font": ctk.CTkFont(size=13, weight="bold"),
        }

        ctk.CTkButton(
            right_frame,
            text="Interact (Talk)",
            fg_color="#1f6feb",
            hover_color="#388bfd",
            command=self.interact,
            **btn_style,
        ).pack(fill="x", padx=22, pady=5)

        ctk.CTkButton(
            right_frame,
            text="Play (Toy)",
            fg_color="#8957e5",
            hover_color="#a371f7",
            command=self.play,
            **btn_style,
        ).pack(fill="x", padx=22, pady=5)

        ctk.CTkButton(
            right_frame,
            text="Rest (Sleep)",
            fg_color="#238636",
            hover_color="#2ea043",
            command=self.rest,
            **btn_style,
        ).pack(fill="x", padx=22, pady=5)

        ctk.CTkButton(
            right_frame,
            text="Reset System",
            fg_color=CARD_DARK,
            hover_color="#30363d",
            border_width=1,
            border_color="#30363d",
            command=self.reset,
            **btn_style,
        ).pack(fill="x", padx=22, pady=(12, 5))

        # Speak Button (Neon Accent)
        self.speak_btn = ctk.CTkButton(
            right_frame,
            text="Speak (Gemini LLM)",
            fg_color="transparent",
            border_width=2,
            border_color=NEON_CYAN,
            text_color=NEON_CYAN,
            hover_color="#132f38",
            command=self.speak,
            **btn_style,
        )
        self.speak_btn.pack(fill="x", padx=22, pady=(14, 10))

        # Speech Bubble Card
        speech_card = ctk.CTkFrame(right_frame, fg_color=CARD_DARK, corner_radius=12)
        speech_card.pack(fill="both", expand=True, padx=20, pady=(4, 20))

        self.speech = ctk.CTkLabel(
            speech_card,
            text="Click 'Speak' to hear from the robot...",
            font=ctk.CTkFont(family="Segoe UI", size=12),
            text_color=TEXT_MAIN,
            wraplength=220,
            justify="left",
        )
        self.speech.pack(padx=14, pady=14, anchor="nw")

    def draw_face(self, color):
        c = self.face_canvas
        c.delete("all")
        c.create_oval(16, 16, 164, 164, outline=color, width=3, fill=CARD_DARK)

        if self.current_regime == "HOMEOSTATIC":
            c.create_oval(52, 62, 72, 82, fill=color, outline="")
            c.create_oval(108, 62, 128, 82, fill=color, outline="")
            c.create_arc(
                55, 85, 125, 130, start=195, extent=150, style="arc", outline=color, width=4
            )
        elif self.current_regime == "OVERWHELMED":
            c.create_line(52, 62, 74, 78, fill=color, width=4)
            c.create_line(128, 62, 106, 78, fill=color, width=4)
            c.create_oval(76, 106, 104, 128, outline=color, width=4)
        else:  # UNDER-STIMULATED
            c.create_line(50, 72, 74, 72, fill=color, width=4)
            c.create_line(106, 72, 130, 72, fill=color, width=4)
            c.create_arc(
                58, 102, 122, 136, start=15, extent=150, style="arc", outline=color, width=4
            )

    def update_regime(self):
        s, st, f = self.social[-1], self.stimulation[-1], self.fatigue[-1]
        if f > 75 or (s > 85 and st > 85):
            self.current_regime = "OVERWHELMED"
            color = NEON_RED
        elif s < 25 or st < 25:
            self.current_regime = "UNDER-STIMULATED"
            color = NEON_AMBER
        else:
            self.current_regime = "HOMEOSTATIC"
            color = NEON_CYAN

        self.status_label.configure(
            text=f"STATUS: {self.current_regime}", text_color=color
        )
        self.draw_face(color)

    def update_plots(self):
        configs = [
            ("Social Drive", self.social, NEON_BLUE),
            ("Stimulation Drive", self.stimulation, NEON_PURPLE),
            ("Fatigue Drive", self.fatigue, NEON_RED),
        ]
        x = np.arange(len(self.social))

        for ax, (title, data, color) in zip(self.axes, configs):
            ax.clear()
            ax.set_facecolor(PANEL_DARK)
            ax.plot(x, data, color=color, linewidth=2.2)
            ax.fill_between(x, data, 0, color=color, alpha=0.14)
            ax.set_title(title, color=TEXT_MAIN, fontsize=10, fontweight="bold", pad=6)
            ax.set_ylim(0, 105)
            ax.set_xlim(0, max(100, len(data)))
            ax.grid(True, linestyle="--", alpha=0.18, color="#8b949e")
            ax.tick_params(colors=TEXT_MUTED, labelsize=8)
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            for spine in ["bottom", "left"]:
                ax.spines[spine].set_color("#30363d")

        self.canvas.draw()

    def _step(self, ds, dst, df):
        self.social.append(float(np.clip(self.social[-1] + ds, 0, 100)))
        self.stimulation.append(float(np.clip(self.stimulation[-1] + dst, 0, 100)))
        self.fatigue.append(float(np.clip(self.fatigue[-1] + df, 0, 100)))
        self.update_regime()
        self.update_plots()

    def interact(self):
        self._step(+25, +10, +8)

    def play(self):
        self._step(+10, +28, +12)

    def rest(self):
        self._step(-5, -5, -30)

    def reset(self):
        self.social = [50.0] * 25 + list(np.linspace(50, 2, 40)) + [2.0] * 35
        self.stimulation = [50.0] * 25 + list(np.linspace(50, 2, 40)) + [2.0] * 35
        self.fatigue = [20.0] * 25 + list(np.linspace(20, 68, 75))
        self.update_regime()
        self.update_plots()

    def speak(self):
        if self._closing or self._speaking:
            return
        self._speaking = True
        self.reply = None
        self.speak_btn.configure(state="disabled", text="Thinking...")
        prompt = (
            f"You are a friendly robot. Your state is {self.current_regime}. "
            "Say one short sentence."
        )

        def work():
            try:
                res = ask_llm(prompt)
            except Exception as error:
                res = f"Error: {error}"
            if not self._closing:
                self.reply = res

        self.speech.configure(text="Thinking...", text_color=TEXT_MUTED)
        threading.Thread(target=work, daemon=True).start()
        self.show_reply()

    def show_reply(self):
        if self._closing:
            return
        if self.reply is None:
            self._after_id = self.after(200, self.show_reply)
        else:
            self._after_id = None
            self._speaking = False
            try:
                self.speak_btn.configure(state="normal", text="Speak (Gemini LLM)")
                self.speech.configure(text=self.reply, text_color=TEXT_MAIN)
            except Exception:
                pass


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    app = ThreeDriveDashboard()
    app.mainloop()