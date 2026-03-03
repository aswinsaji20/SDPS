import csv
import io
import json
import logging
import os
import sqlite3
from functools import wraps
from logging.handlers import RotatingFileHandler
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import (
    Flask,
    Response,
    flash,
    g,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "defect_model.pkl"
METADATA_PATH = BASE_DIR / "model_metadata.json"
DATABASE_PATH = BASE_DIR / "app.db"
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

app = Flask(__name__, template_folder=str(BASE_DIR / "templates"), static_folder=str(BASE_DIR / "static"))
app.secret_key = os.getenv("FLASK_SECRET_KEY", "replace-this-in-production")

handler = RotatingFileHandler(LOG_DIR / "app.log", maxBytes=1_000_000, backupCount=3)
handler.setLevel(logging.INFO)
app.logger.addHandler(handler)
app.logger.setLevel(logging.INFO)

model = joblib.load(MODEL_PATH)

if METADATA_PATH.exists():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    FEATURE_COLUMNS = metadata.get("feature_columns", [])
    FEATURE_SCHEMA = metadata.get("feature_schema", [])
    MODEL_VERSION = metadata.get("model_version", "unknown")
else:
    FEATURE_COLUMNS = [f"feature{i}" for i in range(int(getattr(model, "n_features_in_", 21)))]
    FEATURE_SCHEMA = [{"name": name, "min": None, "max": None, "mean": 0.0} for name in FEATURE_COLUMNS]
    MODEL_VERSION = "unknown"


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = sqlite3.connect(DATABASE_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exception):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db() -> None:
    db = sqlite3.connect(DATABASE_PATH)
    cursor = db.cursor()

    # Migrate legacy schema (UNIQUE email) to role-aware uniqueness (email + role).
    users_schema = cursor.execute("PRAGMA table_info(users)").fetchall()
    if users_schema:
        create_sql_row = cursor.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='users'"
        ).fetchone()
        create_sql = (create_sql_row[0] if create_sql_row else "").upper()
        normalized_sql = "".join(create_sql.split())
        has_role_aware_unique = "UNIQUE(EMAIL,ROLE)" in normalized_sql
        has_email_unique = ("UNIQUE(EMAIL)" in normalized_sql) or (
            "EMAIL" in create_sql and "UNIQUE" in create_sql
        )
        if has_email_unique and not has_role_aware_unique:
            cursor.execute(
                """
                CREATE TABLE IF NOT EXISTS users_new (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'admin')),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(email, role)
                )
                """
            )
            cursor.execute(
                """
                INSERT OR IGNORE INTO users_new (id, full_name, email, password_hash, role, created_at)
                SELECT id, full_name, email, password_hash, role, created_at FROM users
                """
            )
            cursor.execute("DROP TABLE users")
            cursor.execute("ALTER TABLE users_new RENAME TO users")

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL CHECK(role IN ('user', 'admin')),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(email, role)
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            mode TEXT NOT NULL,
            result TEXT NOT NULL,
            defect_probability REAL NOT NULL,
            risk_level TEXT NOT NULL,
            input_payload TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
        """
    )

    db.commit()
    db.close()


@app.before_request
def load_current_user() -> None:
    user_id = session.get("user_id")
    g.user = None
    if user_id:
        g.user = get_db().execute(
            "SELECT id, full_name, email, role, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()


@app.context_processor
def inject_user_context():
    return {"current_user": g.get("user"), "model_version": MODEL_VERSION}


def login_required(role: str | None = None):
    def decorator(view):
        @wraps(view)
        def wrapped_view(*args, **kwargs):
            if g.user is None:
                flash("Please login to continue.", "warning")
                if role == "admin":
                    return redirect(url_for("admin_login"))
                return redirect(url_for("login"))
            if role and g.user["role"] != role:
                flash("You do not have permission to access that page.", "error")
                return redirect(url_for("dashboard"))
            return view(*args, **kwargs)

        return wrapped_view

    return decorator


def _schema_map() -> dict[str, dict]:
    return {item["name"]: item for item in FEATURE_SCHEMA}


def _build_features_from_form() -> pd.DataFrame:
    schema_by_name = _schema_map()
    values = []
    for col in FEATURE_COLUMNS:
        raw = request.form.get(col, "").strip()
        if raw == "":
            raise ValueError(f"'{col}' is required")

        val = float(raw)
        schema = schema_by_name.get(col, {})
        min_val = schema.get("min")
        max_val = schema.get("max")

        if min_val is not None and val < float(min_val):
            raise ValueError(f"'{col}' is below minimum ({min_val})")
        if max_val is not None and val > float(max_val):
            raise ValueError(f"'{col}' is above maximum ({max_val})")

        values.append(val)

    return pd.DataFrame([values], columns=FEATURE_COLUMNS)


def _risk_label(prob: float) -> str:
    if prob >= 0.75:
        return "High"
    if prob >= 0.45:
        return "Medium"
    return "Low"


def _top_contributors(row: np.ndarray, top_n: int = 5) -> list[tuple[str, float]]:
    estimator = model.named_steps.get("model") if hasattr(model, "named_steps") else model

    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_)
    elif hasattr(estimator, "coef_"):
        importances = np.abs(np.asarray(estimator.coef_).ravel())
    else:
        return []

    weighted = np.abs(row) * importances
    order = np.argsort(weighted)[::-1][:top_n]
    return [(FEATURE_COLUMNS[i], float(weighted[i])) for i in order]


def _save_prediction(user_id: int, mode: str, result: str, defect_probability: float, risk_level: str, payload: dict) -> None:
    get_db().execute(
        """
        INSERT INTO predictions (user_id, mode, result, defect_probability, risk_level, input_payload)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (user_id, mode, result, defect_probability, risk_level, json.dumps(payload)),
    )
    get_db().commit()


def _register_user(role: str) -> str:
    full_name = request.form.get("full_name", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")

    if not full_name or not email or not password:
        raise ValueError("All fields are required")
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters")

    password_hash = generate_password_hash(password)

    db = get_db()
    try:
        db.execute(
            "INSERT INTO users (full_name, email, password_hash, role) VALUES (?, ?, ?, ?)",
            (full_name, email, password_hash, role),
        )
        db.commit()
    except sqlite3.IntegrityError as exc:
        raise ValueError(f"Email already registered for role '{role}'") from exc

    return email


def _login_user(role: str) -> sqlite3.Row:
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")

    user = get_db().execute(
        "SELECT id, full_name, email, password_hash, role FROM users WHERE email = ? AND role = ?",
        (email, role),
    ).fetchone()

    if user is None or not check_password_hash(user["password_hash"], password):
        raise ValueError("Invalid email or password")

    return user


def _change_password_for_current_user() -> None:
    current_password = request.form.get("current_password", "")
    new_password = request.form.get("new_password", "")
    confirm_password = request.form.get("confirm_password", "")

    if not current_password or not new_password or not confirm_password:
        raise ValueError("All password fields are required")
    if len(new_password) < 8:
        raise ValueError("New password must be at least 8 characters")
    if new_password != confirm_password:
        raise ValueError("New password and confirmation do not match")

    db = get_db()
    user = db.execute(
        "SELECT id, password_hash FROM users WHERE id = ?",
        (g.user["id"],),
    ).fetchone()

    if user is None or not check_password_hash(user["password_hash"], current_password):
        raise ValueError("Current password is incorrect")

    db.execute(
        "UPDATE users SET password_hash = ? WHERE id = ?",
        (generate_password_hash(new_password), g.user["id"]),
    )
    db.commit()


def _render_predict_page(**kwargs):
    context = {
        "feature_schema": FEATURE_SCHEMA,
        "prediction_text": None,
        "probability_text": None,
        "risk_text": None,
        "top_features": [],
        "batch_results": None,
        "error_text": None,
    }
    context.update(kwargs)
    return render_template("predict.html", **context)


@app.route("/")
def home():
    if g.user:
        if g.user["role"] == "admin":
            return redirect(url_for("admin_dashboard"))
        return redirect(url_for("dashboard"))
    return render_template("landing.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        try:
            email = _register_user("user")
            flash(f"Registration successful for {email}. Please login.", "success")
            return redirect(url_for("login"))
        except Exception as exc:
            flash(str(exc), "error")

    return render_template("auth.html", page_title="User Registration", submit_label="Create User Account", role="user")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        try:
            user = _login_user("user")
            session.clear()
            session["user_id"] = user["id"]
            flash(f"Welcome back, {user['full_name']}", "success")
            return redirect(url_for("dashboard"))
        except Exception as exc:
            flash(str(exc), "error")

    return render_template("auth.html", page_title="User Login", submit_label="Login as User", role="user")


@app.route("/admin/register", methods=["GET", "POST"])
def admin_register():
    if request.method == "POST":
        try:
            email = _register_user("admin")
            flash(f"Admin account created for {email}. Please login.", "success")
            return redirect(url_for("admin_login"))
        except Exception as exc:
            flash(str(exc), "error")

    return render_template("auth.html", page_title="Admin Registration", submit_label="Create Admin Account", role="admin")


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        try:
            user = _login_user("admin")
            session.clear()
            session["user_id"] = user["id"]
            flash(f"Welcome, Admin {user['full_name']}", "success")
            return redirect(url_for("admin_dashboard"))
        except Exception as exc:
            flash(str(exc), "error")

    return render_template("auth.html", page_title="Admin Login", submit_label="Login as Admin", role="admin")


@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully.", "success")
    return redirect(url_for("home"))


@app.route("/dashboard")
@login_required()
def dashboard():
    return _render_predict_page()


@app.route("/change-password", methods=["GET", "POST"])
@login_required(role="user")
def change_password():
    if request.method == "POST":
        try:
            _change_password_for_current_user()
            flash("Password updated successfully. Please login again.", "success")
            session.clear()
            return redirect(url_for("login"))
        except Exception as exc:
            flash(str(exc), "error")

    return render_template(
        "change_password.html",
        page_title="Change User Password",
        action_url=url_for("change_password"),
    )


@app.route("/admin/dashboard")
@login_required(role="admin")
def admin_dashboard():
    db = get_db()
    total_users = db.execute("SELECT COUNT(*) AS c FROM users WHERE role = 'user'").fetchone()["c"]
    total_admins = db.execute("SELECT COUNT(*) AS c FROM users WHERE role = 'admin'").fetchone()["c"]
    total_predictions = db.execute("SELECT COUNT(*) AS c FROM predictions").fetchone()["c"]

    recent_predictions = db.execute(
        """
        SELECT p.created_at, p.mode, p.result, p.defect_probability, p.risk_level, u.full_name
        FROM predictions p
        JOIN users u ON p.user_id = u.id
        ORDER BY p.created_at DESC
        LIMIT 10
        """
    ).fetchall()

    return render_template(
        "admin_dashboard.html",
        total_users=total_users,
        total_admins=total_admins,
        total_predictions=total_predictions,
        recent_predictions=recent_predictions,
    )


@app.route("/admin/change-password", methods=["GET", "POST"])
@login_required(role="admin")
def admin_change_password():
    if request.method == "POST":
        try:
            _change_password_for_current_user()
            flash("Admin password updated successfully. Please login again.", "success")
            session.clear()
            return redirect(url_for("admin_login"))
        except Exception as exc:
            flash(str(exc), "error")

    return render_template(
        "change_password.html",
        page_title="Change Admin Password",
        action_url=url_for("admin_change_password"),
    )


@app.route("/predict", methods=["POST"])
@login_required()
def predict():
    try:
        final_input = _build_features_from_form()

        pred = model.predict(final_input)[0]
        proba = float(model.predict_proba(final_input)[0][1])

        result = "Defect Prone" if int(pred) == 1 else "Not Defect Prone"
        confidence = max(proba, 1 - proba) * 100
        risk = _risk_label(proba)
        contributors = _top_contributors(final_input.iloc[0].to_numpy(dtype=float))

        _save_prediction(
            user_id=g.user["id"],
            mode="single",
            result=result,
            defect_probability=proba,
            risk_level=risk,
            payload=final_input.iloc[0].to_dict(),
        )

        app.logger.info(
            "single_prediction model_version=%s user=%s proba=%.4f result=%s",
            MODEL_VERSION,
            g.user["email"],
            proba,
            result,
        )

        return _render_predict_page(
            prediction_text=f"{result} (confidence: {confidence:.2f}%)",
            probability_text=f"Defect probability: {proba * 100:.2f}%",
            risk_text=f"Risk level: {risk}",
            top_features=contributors,
        )
    except Exception as exc:
        app.logger.exception("single_prediction_failed")
        return _render_predict_page(error_text=f"Error: {exc}")


@app.route("/predict-batch", methods=["POST"])
@login_required()
def predict_batch():
    upload = request.files.get("csv_file")
    if not upload or upload.filename == "":
        flash("Please upload a CSV file.", "warning")
        return redirect(url_for("dashboard"))

    try:
        df = pd.read_csv(upload)
        missing_cols = [col for col in FEATURE_COLUMNS if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns: {', '.join(missing_cols)}")

        X = df[FEATURE_COLUMNS].astype(float)
        preds = model.predict(X)
        probas = model.predict_proba(X)[:, 1]

        result_df = df.copy()
        result_df["prediction"] = np.where(preds == 1, "Defect Prone", "Not Defect Prone")
        result_df["defect_probability"] = np.round(probas, 4)
        result_df["risk_level"] = [_risk_label(float(p)) for p in probas]

        defect_rate = float((preds == 1).mean()) if len(result_df) else 0.0
        _save_prediction(
            user_id=g.user["id"],
            mode="batch",
            result="Batch Prediction",
            defect_probability=defect_rate,
            risk_level=_risk_label(defect_rate),
            payload={"rows": len(result_df), "defect_rate": defect_rate},
        )

        app.logger.info(
            "batch_prediction model_version=%s user=%s rows=%d defect_rate=%.4f",
            MODEL_VERSION,
            g.user["email"],
            len(result_df),
            defect_rate,
        )

        preview_rows = result_df.head(10).to_dict(orient="records")
        return _render_predict_page(
            prediction_text="Batch prediction completed",
            probability_text=f"Rows processed: {len(result_df)}",
            risk_text=f"Defect-prone rows: {int((preds == 1).sum())}",
            batch_results=preview_rows,
        )
    except Exception as exc:
        app.logger.exception("batch_prediction_failed")
        return _render_predict_page(error_text=f"Batch error: {exc}")


@app.route("/download-template")
@login_required()
def download_template():
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(FEATURE_COLUMNS)

    schema_by_name = _schema_map()
    defaults = [schema_by_name.get(col, {}).get("mean", 0) for col in FEATURE_COLUMNS]
    writer.writerow(defaults)

    return Response(
        buffer.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=prediction_template.csv"},
    )


init_db()

if __name__ == "__main__":
    app.run(debug=True)
