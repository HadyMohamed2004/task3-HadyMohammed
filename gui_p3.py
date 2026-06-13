# ============================================================
#  DecodeLabs — AI | Project 3: AI Recommendation Logic (GUI)
#  Requires: tkinter (stdlib), recommender.py in same folder
# ============================================================

import tkinter as tk
from tkinter import ttk
import threading
import math

from recommender import (
    rank_job_roles, build_vocabulary, compute_idf,
    sanitize_skills, JOB_ROLES
)

# ── Palette ───────────────────────────────────────────────────
BG       = "#0c0f18"
SURFACE  = "#141822"
SURFACE2 = "#1c2030"
SURFACE3 = "#252a3e"
CARD     = "#1a1f2e"
ACCENT   = "#7c6af7"       # violet
ACCENT2  = "#f9a03f"       # amber
GREEN    = "#3dd68c"
BLUE     = "#4f9cf9"
RED      = "#f96060"
TEXT     = "#e0e4f0"
MUTED    = "#4e546e"
BORDER   = "#272c40"

RANK_COLORS = ["#f9a03f", "#a0a8c0", "#c87533", "#7c6af7", "#3dd68c"]

FONT_TITLE  = ("Courier New", 15, "bold")
FONT_HEAD   = ("Courier New", 11, "bold")
FONT_BODY   = ("Courier New", 10)
FONT_SMALL  = ("Courier New", 9)
FONT_MICRO  = ("Courier New", 8)


# ══════════════════════════════════════════════════════════════
class RecommenderApp:

    def __init__(self, root: tk.Tk):
        self.root       = root
        self.vocabulary = build_vocabulary()
        self.idf_scores = compute_idf()
        self.user_skills = []
        self.results     = []
        self._setup_window()
        self._build_ui()

    # ── Window ─────────────────────────────────────────────────
    def _setup_window(self):
        self.root.title("Career Path Recommender")
        self.root.geometry("1200x800")
        self.root.minsize(900, 600)
        self.root.configure(bg=BG)

    # ── Full UI ────────────────────────────────────────────────
    def _build_ui(self):
        self._build_header()

        # Main horizontal split: left panel + right results
        self.main = tk.Frame(self.root, bg=BG)
        self.main.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 14))
        self.main.columnconfigure(0, weight=0)
        self.main.columnconfigure(1, weight=1)
        self.main.rowconfigure(0, weight=1)

        self._build_left_panel()
        self._build_right_panel()

    # ── Header ─────────────────────────────────────────────────
    def _build_header(self):
        hdr = tk.Frame(self.root, bg=SURFACE, pady=13,
                       highlightbackground=BORDER, highlightthickness=1)
        hdr.pack(fill=tk.X)
        tk.Label(hdr, text="Career Path Recommender",
                 font=FONT_TITLE, fg=ACCENT, bg=SURFACE).pack(side=tk.LEFT, padx=20)
        tk.Label(hdr, text="Content-Based Filtering  •  TF-IDF + Cosine Similarity",
                 font=FONT_SMALL, fg=MUTED, bg=SURFACE).pack(side=tk.RIGHT, padx=20)

    # ══════════════════════════════════════════════════════════
    #  LEFT PANEL — Skill input
    # ══════════════════════════════════════════════════════════
    def _build_left_panel(self):
        left = tk.Frame(self.main, bg=SURFACE, width=340,
                        highlightbackground=BORDER, highlightthickness=1)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10), pady=0)
        left.pack_propagate(False)

        # Section: skill entry
        tk.Label(left, text="YOUR SKILLS", font=FONT_HEAD,
                 fg=ACCENT, bg=SURFACE).pack(anchor="w", padx=16, pady=(16, 2))
        tk.Label(left, text="Add skills to get career recommendations.",
                 font=FONT_SMALL, fg=MUTED, bg=SURFACE).pack(anchor="w", padx=16, pady=(0, 10))

        # Entry + Add button row
        entry_row = tk.Frame(left, bg=SURFACE)
        entry_row.pack(fill=tk.X, padx=16)
        self.skill_var = tk.StringVar()
        self.entry = tk.Entry(
            entry_row, textvariable=self.skill_var,
            font=FONT_BODY, fg=TEXT, bg=SURFACE2,
            insertbackground=ACCENT, relief=tk.FLAT,
            highlightbackground=ACCENT, highlightthickness=1
        )
        self.entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=7, padx=(0, 6))
        self.entry.bind("<Return>", self._add_skill)

        tk.Button(entry_row, text="Add",
                  font=FONT_SMALL, fg=BG, bg=ACCENT,
                  activebackground=BLUE, activeforeground=BG,
                  relief=tk.FLAT, padx=12, pady=6, cursor="hand2", bd=0,
                  command=self._add_skill).pack(side=tk.LEFT)

        # Warning label
        self.warn_lbl = tk.Label(left, text="", font=FONT_MICRO,
                                 fg=ACCENT2, bg=SURFACE, anchor="w")
        self.warn_lbl.pack(fill=tk.X, padx=16, pady=(4, 0))

        # Skills tags area (scrollable)
        tk.Label(left, text="ADDED SKILLS", font=FONT_MICRO,
                 fg=MUTED, bg=SURFACE).pack(anchor="w", padx=16, pady=(12, 4))

        tags_outer = tk.Frame(left, bg=SURFACE2,
                              highlightbackground=BORDER, highlightthickness=1)
        tags_outer.pack(fill=tk.X, padx=16)
        self.tags_canvas = tk.Canvas(tags_outer, bg=SURFACE2, highlightthickness=0,
                                     height=130, bd=0)
        tags_sb = tk.Scrollbar(tags_outer, orient=tk.VERTICAL,
                               command=self.tags_canvas.yview)
        self.tags_canvas.configure(yscrollcommand=tags_sb.set)
        tags_sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.tags_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.tags_frame = tk.Frame(self.tags_canvas, bg=SURFACE2)
        self._tags_win  = self.tags_canvas.create_window((0, 0), window=self.tags_frame,
                                                          anchor="nw")
        self.tags_frame.bind("<Configure>", lambda e: self.tags_canvas.configure(
            scrollregion=self.tags_canvas.bbox("all")))
        self.tags_canvas.bind("<Configure>", lambda e: self.tags_canvas.itemconfig(
            self._tags_win, width=e.width))

        # Skill count + clear row
        ctrl_row = tk.Frame(left, bg=SURFACE)
        ctrl_row.pack(fill=tk.X, padx=16, pady=(6, 0))
        self.count_lbl = tk.Label(ctrl_row, text="0 skills added (min 3)",
                                  font=FONT_MICRO, fg=MUTED, bg=SURFACE)
        self.count_lbl.pack(side=tk.LEFT)
        tk.Button(ctrl_row, text="Clear all",
                  font=FONT_MICRO, fg=RED, bg=SURFACE,
                  relief=tk.FLAT, bd=0, cursor="hand2",
                  command=self._clear_skills).pack(side=tk.RIGHT)

        # Recommend button
        self.rec_btn = tk.Button(
            left, text="⚡  GET RECOMMENDATIONS",
            font=FONT_HEAD, fg=BG, bg=ACCENT,
            activebackground=BLUE, activeforeground=BG,
            relief=tk.FLAT, pady=11, cursor="hand2", bd=0,
            state=tk.DISABLED,
            command=self._run_recommendation
        )
        self.rec_btn.pack(fill=tk.X, padx=16, pady=(14, 0))

        # Separator
        tk.Frame(left, bg=BORDER, height=1).pack(fill=tk.X, padx=16, pady=14)

        # Quick-add suggestion chips
        tk.Label(left, text="QUICK ADD — COMMON SKILLS",
                 font=FONT_MICRO, fg=MUTED, bg=SURFACE).pack(anchor="w", padx=16, pady=(0, 6))

        chip_groups = [
            ("AI / ML",      ["python", "machine learning", "tensorflow", "pytorch", "deep learning"]),
            ("Web / Full Stack", ["javascript", "react", "nodejs", "html", "css"]),
            ("Cloud / DevOps",   ["docker", "kubernetes", "aws", "terraform", "linux"]),
            ("Data",             ["sql", "pandas", "data analysis", "spark", "etl"]),
            ("Security",         ["security", "networking", "penetration testing", "encryption"]),
        ]

        for group_name, chips in chip_groups:
            tk.Label(left, text=group_name, font=FONT_MICRO,
                     fg=ACCENT, bg=SURFACE).pack(anchor="w", padx=16, pady=(4, 2))
            row = tk.Frame(left, bg=SURFACE)
            row.pack(fill=tk.X, padx=16, pady=(0, 2))
            for chip in chips:
                tk.Button(row, text=chip, font=FONT_MICRO,
                          fg=TEXT, bg=SURFACE3,
                          activebackground=ACCENT, activeforeground=BG,
                          relief=tk.FLAT, padx=6, pady=3,
                          cursor="hand2", bd=0,
                          command=lambda s=chip: self._quick_add(s)).pack(
                    side=tk.LEFT, padx=2, pady=1)

    # ══════════════════════════════════════════════════════════
    #  RIGHT PANEL — Results
    # ══════════════════════════════════════════════════════════
    def _build_right_panel(self):
        right = tk.Frame(self.main, bg=BG)
        right.grid(row=0, column=1, sticky="nsew")

        # Notebook: Results + Full Ranking + How It Works
        style = ttk.Style()
        style.theme_use("default")
        style.configure("R.TNotebook",       background=BG,      borderwidth=0)
        style.configure("R.TNotebook.Tab",   background=SURFACE2, foreground=MUTED,
                        font=FONT_BODY, padding=(14, 6), borderwidth=0)
        style.map("R.TNotebook.Tab",
                  background=[("selected", SURFACE3)],
                  foreground=[("selected", ACCENT)])

        self.nb = ttk.Notebook(right, style="R.TNotebook")
        self.nb.pack(fill=tk.BOTH, expand=True)

        self.tab_results  = tk.Frame(self.nb, bg=BG)
        self.tab_ranking  = tk.Frame(self.nb, bg=BG)
        self.tab_explainer = tk.Frame(self.nb, bg=BG)

        self.nb.add(self.tab_results,   text="  🎯  Top Matches  ")
        self.nb.add(self.tab_ranking,   text="  📊  Full Ranking  ")
        self.nb.add(self.tab_explainer, text="  🧮  How It Works  ")

        self._build_results_tab()
        self._build_ranking_tab()
        self._build_explainer_tab()

    # ── Results Tab ────────────────────────────────────────────
    def _build_results_tab(self):
        self.results_canvas = tk.Canvas(self.tab_results, bg=BG,
                                        highlightthickness=0, bd=0)
        res_sb = tk.Scrollbar(self.tab_results, orient=tk.VERTICAL,
                              command=self.results_canvas.yview)
        self.results_canvas.configure(yscrollcommand=res_sb.set)
        res_sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.results_inner = tk.Frame(self.results_canvas, bg=BG)
        self._res_win = self.results_canvas.create_window(
            (0, 0), window=self.results_inner, anchor="nw")
        self.results_inner.bind("<Configure>", lambda e: self.results_canvas.configure(
            scrollregion=self.results_canvas.bbox("all")))
        self.results_canvas.bind("<Configure>", lambda e: self.results_canvas.itemconfig(
            self._res_win, width=e.width))
        self.results_canvas.bind_all("<MouseWheel>", self._on_scroll)

        self._show_placeholder()

    def _show_placeholder(self):
        for w in self.results_inner.winfo_children():
            w.destroy()
        tk.Label(self.results_inner,
                 text="Add skills on the left\nthen click\n⚡ GET RECOMMENDATIONS",
                 font=FONT_HEAD, fg=MUTED, bg=BG,
                 justify=tk.CENTER).pack(expand=True, pady=120)

    def _on_scroll(self, event):
        self.results_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    # ── Full Ranking Tab ───────────────────────────────────────
    def _build_ranking_tab(self):
        self.ranking_frame = tk.Frame(self.tab_ranking, bg=BG)
        self.ranking_frame.pack(fill=tk.BOTH, expand=True, padx=16, pady=16)
        tk.Label(self.ranking_frame,
                 text="Run a recommendation to see the full ranking.",
                 font=FONT_BODY, fg=MUTED, bg=BG).pack(pady=80)

    # ── Explainer Tab ──────────────────────────────────────────
    def _build_explainer_tab(self):
        frame = tk.Frame(self.tab_explainer, bg=BG)
        frame.pack(fill=tk.BOTH, expand=True, padx=24, pady=20)

        tk.Label(frame, text="🧮  How the Recommendation Engine Works",
                 font=FONT_HEAD, fg=ACCENT, bg=BG).pack(anchor="w", pady=(0, 14))

        sections = [
            ("STEP 1 — Build Vocabulary",
             "Every unique skill across all 10 job roles is collected into a\n"
             "shared vocabulary of 83 terms. This forms the vector space."),
            ("STEP 2 — TF-IDF Vectorization",
             "Each skill profile (user or role) is converted into a numerical vector.\n"
             "TF = skill count / total skills   |   IDF = log(N / (1 + df)) + 1\n"
             "IDF penalises common skills (like 'python') that appear everywhere,\n"
             "boosting rare, distinguishing skills in the similarity score."),
            ("STEP 3 — Cosine Similarity",
             "The angle between the user vector and each role vector is computed:\n\n"
             "  cos(θ) = (A · B) / (‖A‖ × ‖B‖)\n\n"
             "Score 1.0 → perfect alignment   |   Score 0.0 → no overlap\n"
             "Cosine is magnitude-invariant: a long and short profile with the\n"
             "same topics score equally — only orientation matters."),
            ("STEP 4 — Rank + Filter",
             "All 10 roles are scored, sorted descending, and the Top 3 are\n"
             "surfaced with matching skills and learning gap analysis."),
            ("Cold Start Handling",
             "If a skill is not in the vocabulary, it scores zero but is still\n"
             "accepted. The engine requires ≥ 3 skills to produce meaningful output."),
        ]

        for title, body in sections:
            card = tk.Frame(frame, bg=CARD,
                            highlightbackground=BORDER, highlightthickness=1)
            card.pack(fill=tk.X, pady=5)
            tk.Label(card, text=title, font=("Courier New", 10, "bold"),
                     fg=ACCENT2, bg=CARD, anchor="w").pack(fill=tk.X, padx=14, pady=(10, 3))
            tk.Label(card, text=body, font=FONT_SMALL, fg=TEXT,
                     bg=CARD, anchor="w", justify=tk.LEFT).pack(fill=tk.X, padx=14, pady=(0, 10))

    # ══════════════════════════════════════════════════════════
    #  Skill Management
    # ══════════════════════════════════════════════════════════
    def _add_skill(self, _event=None):
        raw   = self.skill_var.get().strip()
        skill = raw.lower().strip()
        if not skill:
            return
        if skill in self.user_skills:
            self.warn_lbl.config(text=f"'{skill}' already added.", fg=ACCENT2)
            return
        if skill not in self.vocabulary:
            self.warn_lbl.config(text=f"⚠ '{skill}' not in DB — won't score.", fg=ACCENT2)
        else:
            self.warn_lbl.config(text=f"✓ '{skill}' added.", fg=GREEN)
        self.user_skills.append(skill)
        self.skill_var.set("")
        self._refresh_tags()
        self.entry.focus()

    def _quick_add(self, skill):
        if skill in self.user_skills:
            self.warn_lbl.config(text=f"'{skill}' already added.", fg=ACCENT2)
            return
        self.user_skills.append(skill)
        self.warn_lbl.config(text=f"✓ '{skill}' added.", fg=GREEN)
        self._refresh_tags()

    def _remove_skill(self, skill):
        if skill in self.user_skills:
            self.user_skills.remove(skill)
        self._refresh_tags()

    def _clear_skills(self):
        self.user_skills.clear()
        self.warn_lbl.config(text="")
        self._refresh_tags()

    def _refresh_tags(self):
        for w in self.tags_frame.winfo_children():
            w.destroy()

        row_frame = None
        for i, skill in enumerate(self.user_skills):
            if i % 2 == 0:
                row_frame = tk.Frame(self.tags_frame, bg=SURFACE2)
                row_frame.pack(fill=tk.X, pady=1, padx=4)
            chip = tk.Frame(row_frame, bg=SURFACE3,
                            highlightbackground=BORDER, highlightthickness=1)
            chip.pack(side=tk.LEFT, padx=3, pady=2)
            tk.Label(chip, text=skill, font=FONT_MICRO,
                     fg=TEXT, bg=SURFACE3).pack(side=tk.LEFT, padx=6, pady=3)
            tk.Button(chip, text="✕", font=FONT_MICRO,
                      fg=RED, bg=SURFACE3, activebackground=SURFACE3,
                      relief=tk.FLAT, bd=0, cursor="hand2",
                      command=lambda s=skill: self._remove_skill(s)).pack(
                side=tk.LEFT, padx=(0, 4))

        n = len(self.user_skills)
        if n == 0:
            self.count_lbl.config(text="0 skills added (min 3)", fg=MUTED)
            self.rec_btn.config(state=tk.DISABLED, bg=MUTED)
        elif n < 3:
            self.count_lbl.config(text=f"{n} skills — need {3-n} more", fg=ACCENT2)
            self.rec_btn.config(state=tk.DISABLED, bg=MUTED)
        else:
            self.count_lbl.config(text=f"{n} skills ✓", fg=GREEN)
            self.rec_btn.config(state=tk.NORMAL, bg=ACCENT)

    # ══════════════════════════════════════════════════════════
    #  Recommendation
    # ══════════════════════════════════════════════════════════
    def _run_recommendation(self):
        if len(self.user_skills) < 3:
            return
        self.rec_btn.config(state=tk.DISABLED, text="Computing...", bg=MUTED)
        threading.Thread(target=self._compute, daemon=True).start()

    def _compute(self):
        results = rank_job_roles(
            self.user_skills, self.vocabulary, self.idf_scores
        )
        self.root.after(0, self._display_results, results)

    def _display_results(self, results):
        self.results = results
        self.rec_btn.config(state=tk.NORMAL, text="⚡  GET RECOMMENDATIONS", bg=ACCENT)

        # ── Results cards ──────────────────────────────────────
        for w in self.results_inner.winfo_children():
            w.destroy()

        tk.Label(self.results_inner,
                 text=f"Top 3 matches for {len(self.user_skills)} skills",
                 font=FONT_SMALL, fg=MUTED, bg=BG).pack(anchor="w", padx=12, pady=(12, 6))

        medals = ["🥇", "🥈", "🥉"]
        for rank, (role_name, score, role_data, matching, missing) in enumerate(results[:3], 1):
            self._build_result_card(rank, role_name, score, role_data,
                                    matching, missing, medals[rank-1])

        # ── Full ranking update ────────────────────────────────
        for w in self.ranking_frame.winfo_children():
            w.destroy()

        tk.Label(self.ranking_frame,
                 text="FULL RANKING — All 10 Roles",
                 font=FONT_HEAD, fg=ACCENT, bg=BG).pack(anchor="w", pady=(0, 10))

        for rank, (role_name, score, role_data, matching, _) in enumerate(results, 1):
            row = tk.Frame(self.ranking_frame, bg=CARD,
                           highlightbackground=BORDER, highlightthickness=1)
            row.pack(fill=tk.X, pady=3)

            rank_color = RANK_COLORS[rank-1] if rank <= len(RANK_COLORS) else MUTED
            tk.Label(row, text=f"  #{rank}", font=FONT_BODY,
                     fg=rank_color, bg=CARD, width=4).pack(side=tk.LEFT, pady=8)
            tk.Label(row, text=role_name, font=FONT_BODY,
                     fg=TEXT, bg=CARD, width=26, anchor="w").pack(side=tk.LEFT)

            # Score bar
            bar_bg = tk.Frame(row, bg=SURFACE3, height=10, width=220)
            bar_bg.pack(side=tk.LEFT, padx=8, pady=10)
            bar_bg.pack_propagate(False)
            bar_fill = tk.Frame(bar_bg, bg=rank_color, height=10,
                                width=int(score * 220))
            bar_fill.pack(side=tk.LEFT, fill=tk.Y)

            tk.Label(row, text=f"{score*100:.1f}%",
                     font=FONT_SMALL, fg=rank_color, bg=CARD, width=7).pack(side=tk.LEFT)
            if matching:
                tk.Label(row, text=f"✅ {len(matching)} skills",
                         font=FONT_MICRO, fg=GREEN, bg=CARD).pack(side=tk.LEFT, padx=6)

        # Switch to results tab
        self.nb.select(0)

    def _build_result_card(self, rank, role_name, score, role_data,
                           matching, missing, medal):
        pct       = score * 100
        bar_width = int(pct * 3.8)   # max ~380px for 100%
        color     = RANK_COLORS[rank - 1]

        card = tk.Frame(self.results_inner, bg=CARD,
                        highlightbackground=color if rank == 1 else BORDER,
                        highlightthickness=2 if rank == 1 else 1)
        card.pack(fill=tk.X, padx=12, pady=6)

        # Title row
        top = tk.Frame(card, bg=CARD)
        top.pack(fill=tk.X, padx=14, pady=(12, 6))
        tk.Label(top, text=f"{medal}  {role_name}",
                 font=FONT_HEAD, fg=color, bg=CARD).pack(side=tk.LEFT)
        tk.Label(top, text=f"{pct:.1f}% match",
                 font=FONT_HEAD, fg=color, bg=CARD).pack(side=tk.RIGHT)

        # Score bar
        bar_outer = tk.Frame(card, bg=SURFACE3, height=8)
        bar_outer.pack(fill=tk.X, padx=14)
        bar_outer.pack_propagate(False)
        tk.Frame(bar_outer, bg=color, height=8,
                 width=min(bar_width, 600)).pack(side=tk.LEFT, fill=tk.Y)

        # Details grid
        details = tk.Frame(card, bg=CARD)
        details.pack(fill=tk.X, padx=14, pady=(10, 4))

        items = [
            ("Description", role_data["description"]),
            ("Tools",        role_data["tools"]),
            ("Avg Salary",   role_data["avg_salary"]),
        ]
        for label, value in items:
            r = tk.Frame(details, bg=CARD)
            r.pack(fill=tk.X, pady=1)
            tk.Label(r, text=f"{label:<14}", font=FONT_SMALL,
                     fg=MUTED, bg=CARD).pack(side=tk.LEFT)
            tk.Label(r, text=value, font=FONT_SMALL,
                     fg=TEXT, bg=CARD, anchor="w").pack(side=tk.LEFT)

        # Matching skills
        if matching:
            mr = tk.Frame(card, bg=CARD)
            mr.pack(fill=tk.X, padx=14, pady=(4, 2))
            tk.Label(mr, text=f"✅ {len(matching)} matching  ",
                     font=FONT_SMALL, fg=GREEN, bg=CARD).pack(side=tk.LEFT)
            tk.Label(mr, text=", ".join(matching),
                     font=FONT_SMALL, fg=TEXT, bg=CARD,
                     wraplength=480, anchor="w", justify=tk.LEFT).pack(side=tk.LEFT)

        # Skills to learn
        if missing:
            lr = tk.Frame(card, bg=CARD)
            lr.pack(fill=tk.X, padx=14, pady=(2, 12))
            show_missing = missing[:5]
            tk.Label(lr, text="📚 Learn next  ",
                     font=FONT_SMALL, fg=ACCENT2, bg=CARD).pack(side=tk.LEFT)
            tk.Label(lr, text=", ".join(show_missing) + ("..." if len(missing) > 5 else ""),
                     font=FONT_SMALL, fg=MUTED, bg=CARD,
                     wraplength=480, anchor="w", justify=tk.LEFT).pack(side=tk.LEFT)
        else:
            tk.Frame(card, bg=CARD, height=8).pack()


def main():
    root = tk.Tk()
    RecommenderApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()