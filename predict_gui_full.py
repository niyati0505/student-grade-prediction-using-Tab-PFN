import tkinter as tk
from tkinter import messagebox, ttk
import pandas as pd
import joblib

# ==========================
# Load saved model & scaler
# ==========================
try:
    model = joblib.load("tabpfn_model.pkl")
    scaler = joblib.load("scaler.pkl")
except:
    messagebox.showerror("Error", "Model or Scaler not found! Run final_project.py first.")
    exit()

# ==========================
# Tkinter setup
# ==========================
root = tk.Tk()
root.title("🎓 Student Final Score Predictor (Random Forest)")
root.geometry("560x900")
root.configure(bg="#f8f9fa")

title = tk.Label(root, text="Student Final Grade Prediction", font=("Arial", 18, "bold"), bg="#f8f9fa")
title.pack(pady=10)

# ==========================
# Scrollable Frame Setup
# ==========================
main_frame = tk.Frame(root, bg="#f8f9fa")
main_frame.pack(fill="both", expand=True, padx=10, pady=10)

canvas = tk.Canvas(main_frame, bg="#f8f9fa", highlightthickness=0)
scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
scrollable_frame = tk.Frame(canvas, bg="#f8f9fa")

scrollable_frame.bind(
    "<Configure>",
    lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
)

canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
canvas.configure(yscrollcommand=scrollbar.set)

canvas.pack(side="left", fill="both", expand=True)
scrollbar.pack(side="right", fill="y")

# ==========================
# Feature Fields (includes G1, G2)
# ==========================
features = [
    "sex (M/F)", "age", "address (U/R)", "famsize (LE3/GT3)", "Pstatus (T/A)",
    "Fjob", "Mjob", "Medu (0–4)", "Fedu (0–4)", "reason", "guardian",
    "studytime (1–4)", "failures (0–3)", "schoolsup (y/n)",
    "famsup (y/n)", "paid (y/n)", "activities (y/n)",
    "health (1–5)", "absences", "G1 (1–20)", "G2 (1–20)"
]

entries = {}
for feat in features:
    frame = tk.Frame(scrollable_frame, bg="#f8f9fa")
    frame.pack(pady=4)
    tk.Label(frame, text=feat, font=("Arial", 11), width=35, anchor="w", bg="#f8f9fa").pack(side="left")
    ent = tk.Entry(frame, width=15)
    ent.pack(side="left")
    entries[feat] = ent

# ==========================
# Manual Encoding Mapping
# ==========================
mapping = {
    'yes': 1, 'no': 0,
    'y': 1, 'n': 0,          # ✅ supports your CSV format
    'M': 1, 'F': 0,
    'U': 1, 'R': 0,
    'LE3': 0, 'GT3': 1,
    'T': 1, 'A': 0
}

# ==========================
# Prediction Function
# ==========================
def predict_score():
    try:
        # Collect input values
        vals = [entries[f].get() for f in features]
        df = pd.DataFrame([vals], columns=[
            'sex', 'age', 'address', 'famsize', 'Pstatus', 'Fjob', 'Mjob',
            'Medu', 'Fedu', 'reason', 'guardian', 'studytime', 'failures',
            'schoolsup', 'famsup', 'paid', 'activities', 'health',
            'absences', 'G1', 'G2'
        ])

        # Apply mapping for categorical values
        for col in df.columns:
            df[col] = df[col].map(lambda x: mapping[x] if x in mapping else x)

        # Convert all columns to numeric safely
        for c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

        # Replace missing or invalid entries with 0
        df = df.fillna(0)

        # Scale features
        X_scaled = scaler.transform(df)

        # Predict final grade
        pred = model.predict(X_scaled)
        final_score = float(pred[0])

        # Determine Grade Label
        if final_score >= 16:
            grade = "A (Excellent)"
        elif final_score >= 12:
            grade = "B (Good)"
        elif final_score >= 8:
            grade = "C (Average)"
        else:
            grade = "D (Poor)"

        # Display result
        messagebox.showinfo("Predicted Result",
                            f"🎯 Predicted Final Grade (G3): {final_score:.2f} / 20\n🏅 Grade: {grade}")

    except Exception as e:
        messagebox.showerror("Error", f"Something went wrong:\n{e}")

# ==========================
# Clear Function
# ==========================
def clear_fields():
    for e in entries.values():
        e.delete(0, tk.END)

# ==========================
# Buttons
# ==========================
btn1 = tk.Button(root, text="🔮 Predict Final Score", font=("Arial", 12, "bold"),
                 bg="#007BFF", fg="white", padx=10, pady=5, command=predict_score)
btn1.pack(pady=10)

btn2 = tk.Button(root, text="🧹 Clear All", font=("Arial", 11, "bold"),
                 bg="#dc3545", fg="white", padx=10, pady=3, command=clear_fields)
btn2.pack(pady=5)

root.mainloop()
