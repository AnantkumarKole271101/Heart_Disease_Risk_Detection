import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)
with open(Path(__file__).with_name("knn.pkl"), "rb") as file:
    model = pickle.load(file)


def num(name, label, default, low, high, step=1):
    return dict(name=name, label=label, default=default, low=low, high=high, step=step)


def pick(name, label, default, *options):
    return dict(name=name, label=label, default=default, options=options)


# The category codes assume scikit-learn's LabelEncoder (alphabetical order).
# Check them against your training notebook.
GROUPS = {
    "About the patient": [
        num("Age", "Age (years)", 54, 18, 100),
        pick("Sex", "Sex", 1, (0, "Female"), (1, "Male")),
    ],
    "Symptoms and blood tests": [
        pick("ChestPainType", "Chest pain type", 0, (0, "No symptoms"),
             (1, "Atypical angina"), (2, "Non-anginal pain"), (3, "Typical angina")),
        num("RestingBP", "Resting blood pressure (mm Hg)", 130, 80, 220),
        num("Cholesterol", "Cholesterol (mg/dL)", 220, 80, 610),
        pick("FastingBS", "Fasting blood sugar above 120 mg/dL", 0, (0, "No"), (1, "Yes")),
    ],
    "ECG and exercise test": [
        pick("RestingECG", "Resting ECG", 1, (1, "Normal"),
             (2, "ST-T abnormality"), (0, "Left ventricular hypertrophy")),
        num("MaxHR", "Maximum heart rate (bpm)", 140, 60, 220),
        pick("ExerciseAngina", "Chest pain during exercise", 0, (0, "No"), (1, "Yes")),
        num("Oldpeak", "ST depression (Oldpeak)", 1.0, -3, 7, 0.1),
        pick("ST_Slope", "ST slope at peak exercise", 1, (2, "Upward"), (1, "Flat"), (0, "Downward")),
    ],
}
FIELDS = [f for group in GROUPS.values() for f in group]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Heart disease risk check</title>
<link href="https://fonts.googleapis.com/css2?family=Figtree:wght@400;600;800&display=swap" rel="stylesheet">
<style>
:root{--ink:#10343c;--teal:#0f5e69;--coral:#d9404e;--mist:#eef5f5;--line:#c9dcde}
*{box-sizing:border-box}
body{margin:0;background:var(--mist);color:var(--ink);font:16px/1.5 Figtree,system-ui,sans-serif}
header{background:var(--ink);color:#fff;padding:36px 20px 0}
.wrap{max-width:1040px;margin:auto}
h1{margin:0;font-size:clamp(1.9rem,5vw,3rem);font-weight:800;line-height:1.1}
header p{color:#b9d3d6;max-width:58ch}
svg{display:block;width:100%;height:56px}
main{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:24px;padding:28px 20px;align-items:start}
form,aside{background:#fff;border:1px solid var(--line);border-radius:14px;padding:24px}
fieldset{border:0;padding:0;margin:0 0 24px;display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:16px}
legend{font-weight:800;font-size:1.15rem;color:var(--teal);margin-bottom:12px}
label{display:flex;flex-direction:column;justify-content:space-between;font-weight:600;font-size:.9rem;gap:6px}
input,select{width:100%;height:46px;padding:0 12px;border:1px solid var(--line);border-radius:8px;background:#fff;color:var(--ink);font:inherit}
input:focus,select:focus,button:focus-visible{outline:3px solid #6fb7bf;outline-offset:1px}
button{width:100%;height:52px;border:0;border-radius:8px;background:var(--coral);color:#fff;font:800 1.05rem Figtree,system-ui,sans-serif;cursor:pointer}
button:hover{background:#b92f3c}
aside{position:sticky;top:20px;border-top:8px solid var(--teal)}
aside.high{border-top-color:var(--coral);background:#fff3f3}
aside h2{margin:0 0 8px;font-size:1.5rem;line-height:1.2}
.votes{display:flex;gap:6px;margin:16px 0}
.votes i{flex:1;height:12px;border-radius:6px;background:var(--line)}
.votes i.on{background:var(--coral)}
small{color:#4d6c72}
@media(max-width:780px){main{grid-template-columns:1fr}aside{position:static}}
</style>
</head>
<body>
<header><div class="wrap">
<h1>Heart disease risk check</h1>
<p>Enter the clinical readings to compare this patient with similar past cases.</p>
<svg viewBox="0 0 1040 56" preserveAspectRatio="none" aria-hidden="true"><path d="M0 34H380l20-10 20 10h30l16 16 24-48 24 46 16-14h60l24-12 24 12H1040" fill="none" stroke="#ff6b77" stroke-width="3"/></svg>
</div></header>
<main class="wrap">
<form method="post" action="/#result">
{% for title, fields in groups.items() %}
<fieldset><legend>{{ title }}</legend>
{% for f in fields %}
<label>{{ f.label }}
{% if f.options %}<select name="{{ f.name }}">
{% for value, text in f.options %}<option value="{{ value }}" {% if values[f.name]|string == value|string %}selected{% endif %}>{{ text }}</option>{% endfor %}
</select>
{% else %}<input type="number" name="{{ f.name }}" value="{{ values[f.name] }}" min="{{ f.low }}" max="{{ f.high }}" step="{{ f.step }}" required>{% endif %}
</label>
{% endfor %}
</fieldset>
{% endfor %}
<button>Check risk</button>
</form>
<aside id="result" aria-live="polite" class="{{ 'high' if result and result.high }}">
{% if error %}<h2>Check your entries</h2><p>{{ error }}</p>
{% elif result %}
<h2>{{ 'Higher risk' if result.high else 'Lower risk' }}</h2>
<p>{{ result.votes }} of {{ result.k }} most similar cases had heart disease.</p>
<div class="votes">{% for i in range(result.k) %}<i class="{{ 'on' if i < result.votes }}"></i>{% endfor %}</div>
{% else %}<h2>Your result</h2><p>Fill in the form and select <b>Check risk</b>.</p>{% endif %}
<small>This is an educational model, not a medical diagnosis. Please consult a doctor about any health concern.</small>
</aside>
</main>
</body>
</html>"""


@app.route("/", methods=["GET", "POST"])
def home():
    values = {f["name"]: f["default"] for f in FIELDS}
    result = error = None
    if request.method == "POST":
        values.update(request.form.to_dict())
        try:
            row = {}
            for f in FIELDS:
                x = float(values[f["name"]])
                if "options" in f:
                    valid = x in [v for v, _ in f["options"]]
                else:
                    valid = f["low"] <= x <= f["high"]
                if not valid:
                    raise ValueError
                row[f["name"]] = x
            data = pd.DataFrame([row], columns=model.feature_names_in_)
            proba = model.predict_proba(data)[0]
            k = model.n_neighbors
            result = dict(high=model.predict(data)[0] == 1,
                          votes=round(proba[1] * k), k=k)
        except ValueError:
            error = "Enter a value within the allowed range in every field."
    return render_template_string(PAGE, groups=GROUPS, values=values,
                                  result=result, error=error)


if __name__ == "__main__":
    app.run(debug=False)
