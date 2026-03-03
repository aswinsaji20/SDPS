import io
import uuid

from app import FEATURE_COLUMNS, app


def _register_and_login(client):
    email = f"user_{uuid.uuid4().hex[:8]}@example.com"
    client.post(
        "/register",
        data={"full_name": "Test User", "email": email, "password": "password123"},
        follow_redirects=True,
    )
    return client.post(
        "/login",
        data={"email": email, "password": "password123"},
        follow_redirects=True,
    )


def test_home_page_loads():
    with app.test_client() as client:
        resp = client.get("/")
    assert resp.status_code == 200
    assert "Defect Predictor" in resp.get_data(as_text=True)


def test_single_prediction_requires_login_and_works_after_login():
    with app.test_client() as client:
        redirect_resp = client.post("/predict", data={name: "1.0" for name in FEATURE_COLUMNS})
        assert redirect_resp.status_code in (301, 302)

        login_resp = _register_and_login(client)
        assert login_resp.status_code == 200

        pred_resp = client.post(
            "/predict",
            data={name: "1.0" for name in FEATURE_COLUMNS},
            follow_redirects=True,
        )

    body = pred_resp.get_data(as_text=True)
    assert pred_resp.status_code == 200
    assert "confidence:" in body
    assert "Risk level:" in body


def test_batch_prediction_works_after_login():
    cols = ",".join(FEATURE_COLUMNS)
    vals = ",".join(["1.0"] * len(FEATURE_COLUMNS))
    csv_data = f"{cols}\n{vals}\n"

    with app.test_client() as client:
        _register_and_login(client)
        resp = client.post(
            "/predict-batch",
            data={"csv_file": (io.BytesIO(csv_data.encode("utf-8")), "batch.csv")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )

    assert resp.status_code == 200
    assert "Batch prediction completed" in resp.get_data(as_text=True)
