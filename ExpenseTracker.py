import sqlite3
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import date
from statistics import mean, stdev

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DB_FILE = "expenses.db"
CATEGORIES = ["Food", "Transport", "Shopping", "Bills", "Entertainment", "Health", "Other"]

MIN_SAMPLES_PER_CLASS = 2   # minimum notes per category before the classifier trains
MIN_SAMPLES_FOR_ANOMALY = 3  # minimum expenses in a category before anomaly checks apply
ANOMALY_Z_THRESHOLD = 2.0    # how many std-devs above the mean counts as "unusual"


# ---------------------------------------------------------------------------
# Database layer
# ---------------------------------------------------------------------------
class ExpenseDB:
    def __init__(self, db_file=DB_FILE):
        self.conn = sqlite3.connect(db_file)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT NOT NULL,
                category TEXT NOT NULL,
                amount REAL NOT NULL,
                note TEXT
            )
        """)
        self.conn.commit()

    def add(self, date_str, category, amount, note):
        self.conn.execute(
            "INSERT INTO expenses (date, category, amount, note) VALUES (?, ?, ?, ?)",
            (date_str, category, amount, note),
        )
        self.conn.commit()

    def delete(self, expense_id):
        self.conn.execute("DELETE FROM expenses WHERE id = ?", (expense_id,))
        self.conn.commit()

    def all(self, category_filter=None):
        if category_filter and category_filter != "All":
            cur = self.conn.execute(
                "SELECT id, date, category, amount, note FROM expenses "
                "WHERE category = ? ORDER BY date DESC, id DESC",
                (category_filter,),
            )
        else:
            cur = self.conn.execute(
                "SELECT id, date, category, amount, note FROM expenses "
                "ORDER BY date DESC, id DESC"
            )
        return cur.fetchall()

    def all_notes_and_categories(self):
        cur = self.conn.execute(
            "SELECT note, category FROM expenses WHERE note IS NOT NULL AND note != ''"
        )
        return cur.fetchall()

    def amounts_by_category(self):
        cur = self.conn.execute("SELECT category, amount FROM expenses")
        rows = cur.fetchall()
        by_cat = {}
        for cat, amt in rows:
            by_cat.setdefault(cat, []).append(amt)
        return by_cat

    def totals_by_category(self):
        cur = self.conn.execute(
            "SELECT category, SUM(amount) FROM expenses GROUP BY category ORDER BY category"
        )
        return cur.fetchall()

    def grand_total(self, category_filter=None):
        if category_filter and category_filter != "All":
            cur = self.conn.execute(
                "SELECT SUM(amount) FROM expenses WHERE category = ?", (category_filter,)
            )
        else:
            cur = self.conn.execute("SELECT SUM(amount) FROM expenses")
        result = cur.fetchone()[0]
        return result if result else 0.0


# ---------------------------------------------------------------------------
# ML layer
# ---------------------------------------------------------------------------
class CategoryClassifier:
    """TF-IDF + Naive Bayes text classifier that predicts an expense's
    category from its note, trained on the user's own past entries."""

    def __init__(self):
        self.pipeline = None
        self.is_trained = False
        self.classes_seen = 0

    def train(self, notes, categories):
        # Need at least 2 distinct categories, each with enough samples
        counts = {}
        for cat in categories:
            counts[cat] = counts.get(cat, 0) + 1
        eligible = {c for c, n in counts.items() if n >= MIN_SAMPLES_PER_CLASS}

        if len(eligible) < 2:
            self.is_trained = False
            return False

        filtered = [(n, c) for n, c in zip(notes, categories) if c in eligible]
        notes_f, cats_f = zip(*filtered)

        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(stop_words="english", min_df=1)),
            ("clf", MultinomialNB()),
        ])
        self.pipeline.fit(notes_f, cats_f)
        self.is_trained = True
        self.classes_seen = len(eligible)
        return True

    def predict(self, note):
        if not self.is_trained or not note.strip():
            return None
        try:
            return self.pipeline.predict([note])[0]
        except Exception:
            return None


class AnomalyDetector:
    """Flags expenses that are unusually large relative to their category's
    historical mean + k * std-dev."""

    def __init__(self, threshold=ANOMALY_Z_THRESHOLD):
        self.threshold = threshold
        self.stats = {}  # category -> (mean, stdev)

    def fit(self, amounts_by_category):
        self.stats = {}
        for cat, amounts in amounts_by_category.items():
            if len(amounts) >= MIN_SAMPLES_FOR_ANOMALY:
                m = mean(amounts)
                try:
                    s = stdev(amounts)
                except Exception:
                    s = 0.0
                if s > 0:
                    self.stats[cat] = (m, s)

    def is_anomalous(self, category, amount):
        if category not in self.stats:
            return False
        m, s = self.stats[category]
        return amount > m + self.threshold * s


# ---------------------------------------------------------------------------
# GUI layer
# ---------------------------------------------------------------------------
class ExpenseTrackerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Expense Tracker (AI-Powered)")
        self.root.geometry("920x660")
        self.root.minsize(820, 600)

        self.db = ExpenseDB()
        self.classifier = CategoryClassifier()
        self.anomaly_detector = AnomalyDetector()

        self._build_input_form()
        self._build_filter_bar()
        self._build_table()
        self._build_summary_panel()

        self.retrain_models()
        self.refresh()

    # ---- UI construction -------------------------------------------------
    def _build_input_form(self):
        frame = ttk.LabelFrame(self.root, text="Add Expense", padding=10)
        frame.pack(fill="x", padx=10, pady=(10, 5))

        ttk.Label(frame, text="Date (YYYY-MM-DD):").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.date_var = tk.StringVar(value=date.today().isoformat())
        ttk.Entry(frame, textvariable=self.date_var, width=14).grid(row=0, column=1, padx=4, pady=4)

        ttk.Label(frame, text="Category:").grid(row=0, column=2, sticky="w", padx=4, pady=4)
        self.category_var = tk.StringVar(value=CATEGORIES[0])
        ttk.Combobox(frame, textvariable=self.category_var, values=CATEGORIES,
                     width=14, state="readonly").grid(row=0, column=3, padx=4, pady=4)

        ttk.Label(frame, text="Amount:").grid(row=0, column=4, sticky="w", padx=4, pady=4)
        self.amount_var = tk.StringVar()
        ttk.Entry(frame, textvariable=self.amount_var, width=12).grid(row=0, column=5, padx=4, pady=4)

        ttk.Label(frame, text="Note:").grid(row=0, column=6, sticky="w", padx=4, pady=4)
        self.note_var = tk.StringVar()
        note_entry = ttk.Entry(frame, textvariable=self.note_var, width=22)
        note_entry.grid(row=0, column=7, padx=4, pady=4)
        note_entry.bind("<KeyRelease>", self._on_note_typed)

        ttk.Button(frame, text="Add", command=self.add_expense).grid(row=0, column=8, padx=8, pady=4)

        # ML status / suggestion row
        ml_row = ttk.Frame(frame)
        ml_row.grid(row=1, column=0, columnspan=9, sticky="w", pady=(6, 0))
        self.suggestion_label = ttk.Label(ml_row, text="", foreground="#2E7D32")
        self.suggestion_label.pack(side="left")
        self.ml_status_label = ttk.Label(ml_row, text="", foreground="#888888")
        self.ml_status_label.pack(side="right", padx=(20, 0))

    def _build_filter_bar(self):
        frame = ttk.Frame(self.root, padding=(10, 0))
        frame.pack(fill="x")

        ttk.Label(frame, text="Filter by category:").pack(side="left")
        self.filter_var = tk.StringVar(value="All")
        filter_combo = ttk.Combobox(
            frame, textvariable=self.filter_var, values=["All"] + CATEGORIES,
            width=14, state="readonly"
        )
        filter_combo.pack(side="left", padx=6)
        filter_combo.bind("<<ComboboxSelected>>", lambda e: self.refresh())

        ttk.Button(frame, text="Delete Selected", command=self.delete_selected).pack(side="left", padx=10)
        ttk.Button(frame, text="Retrain Models", command=self.retrain_models).pack(side="left", padx=4)

    def _build_table(self):
        frame = ttk.Frame(self.root, padding=10)
        frame.pack(fill="both", expand=True)

        columns = ("id", "date", "category", "amount", "note")
        self.tree = ttk.Treeview(frame, columns=columns, show="headings", height=10)
        for col, width in zip(columns, (40, 100, 110, 90, 260)):
            self.tree.heading(col, text=col.capitalize())
            self.tree.column(col, width=width, anchor="center" if col != "note" else "w")
        self.tree.column("id", width=40)
        self.tree.tag_configure("anomaly", background="#FFCDD2")
        self.tree.pack(side="left", fill="both", expand=True)

        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="left", fill="y")

    def _build_summary_panel(self):
        frame = ttk.Frame(self.root, padding=10)
        frame.pack(fill="both", expand=True)

        left = ttk.Frame(frame)
        left.pack(side="left", fill="y", padx=(0, 10))

        self.total_label = ttk.Label(left, text="Total: 0.00", font=("Segoe UI", 12, "bold"))
        self.total_label.pack(anchor="w", pady=(0, 6))

        self.breakdown_label = ttk.Label(left, text="", justify="left")
        self.breakdown_label.pack(anchor="w", pady=(0, 10))

        legend = ttk.Label(left, text="🔴 Highlighted rows = unusually\nlarge for that category",
                            foreground="#888888", justify="left")
        legend.pack(anchor="w")

        # Matplotlib chart
        self.fig = Figure(figsize=(4.5, 3), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=frame)
        self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True)

    # ---- ML actions --------------------------------------------------------
    def retrain_models(self):
        rows = self.db.all_notes_and_categories()
        notes = [r[0] for r in rows]
        cats = [r[1] for r in rows]
        trained = self.classifier.train(notes, cats)

        amounts_by_cat = self.db.amounts_by_category()
        self.anomaly_detector.fit(amounts_by_cat)

        if trained:
            self.ml_status_label.config(
                text=f"🤖 Classifier trained on {len(notes)} notes across "
                     f"{self.classifier.classes_seen} categories"
            )
        else:
            self.ml_status_label.config(
                text="🤖 Classifier needs more labeled notes to train "
                     f"(≥{MIN_SAMPLES_PER_CLASS} per category, 2+ categories)"
            )

    def _on_note_typed(self, event=None):
        note = self.note_var.get()
        prediction = self.classifier.predict(note)
        if prediction:
            self.suggestion_label.config(text=f"💡 Suggested category: {prediction}  (click to apply)")
            self.suggestion_label.bind("<Button-1>", lambda e: self.category_var.set(prediction))
        else:
            self.suggestion_label.config(text="")

    # ---- CRUD actions -------------------------------------------------------
    def add_expense(self):
        date_str = self.date_var.get().strip()
        category = self.category_var.get()
        amount_str = self.amount_var.get().strip()
        note = self.note_var.get().strip()

        if not date_str or not amount_str:
            messagebox.showerror("Missing info", "Date and amount are required.")
            return
        try:
            amount = float(amount_str)
            if amount <= 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Invalid amount", "Amount must be a positive number.")
            return

        # Warn if this expense looks anomalous before committing it
        if self.anomaly_detector.is_anomalous(category, amount):
            proceed = messagebox.askyesno(
                "Unusual expense detected",
                f"This {category} expense of {amount:.2f} is unusually high "
                f"compared to your past {category} spending.\n\nAdd it anyway?"
            )
            if not proceed:
                return

        self.db.add(date_str, category, amount, note)
        self.amount_var.set("")
        self.note_var.set("")
        self.suggestion_label.config(text="")
        self.retrain_models()
        self.refresh()

    def delete_selected(self):
        selected = self.tree.selection()
        if not selected:
            messagebox.showinfo("No selection", "Select a row to delete.")
            return
        item = self.tree.item(selected[0])
        expense_id = item["values"][0]
        self.db.delete(expense_id)
        self.retrain_models()
        self.refresh()

    def refresh(self):
        # Table
        for row in self.tree.get_children():
            self.tree.delete(row)
        rows = self.db.all(self.filter_var.get())
        for r in rows:
            _id, _date, cat, amt, note = r
            tags = ("anomaly",) if self.anomaly_detector.is_anomalous(cat, amt) else ()
            self.tree.insert("", "end", values=r, tags=tags)

        # Totals
        total = self.db.grand_total(self.filter_var.get())
        self.total_label.config(text=f"Total ({self.filter_var.get()}): {total:.2f}")

        breakdown = self.db.totals_by_category()
        text = "\n".join(f"{cat}: {amt:.2f}" for cat, amt in breakdown) or "No expenses yet."
        self.breakdown_label.config(text=text)

        # Chart
        self.ax.clear()
        if breakdown:
            cats = [c for c, _ in breakdown]
            amts = [a for _, a in breakdown]
            self.ax.bar(cats, amts, color="#4C72B0")
            self.ax.set_ylabel("Amount")
            self.ax.set_title("Spending by Category")
            self.ax.tick_params(axis="x", rotation=30)
            self.fig.tight_layout()
        self.canvas.draw()


if __name__ == "__main__":
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except tk.TclError:
        pass
    app = ExpenseTrackerApp(root)
    root.mainloop()
