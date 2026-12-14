import io
import unittest

import app as churn_app


class ChurnGuardTestCase(unittest.TestCase):
    """End-to-end tests for ChurnGuard AI routes, ML inference, and SQLite persistence."""

    def setUp(self):
        self.client = churn_app.app.test_client()
        self.sample_payload = {
            "gender": "Female",
            "seniorCitizen": "No",
            "partner": "No",
            "dependents": "No",
            "tenure": "4",
            "phoneService": "Yes",
            "multipleLines": "No",
            "internetService": "Fiber optic",
            "onlineSecurity": "No",
            "onlineBackup": "No",
            "deviceProtection": "No",
            "techSupport": "No",
            "streamingTV": "Yes",
            "streamingMovies": "Yes",
            "contract": "Month-to-month",
            "paperlessBilling": "Yes",
            "paymentMethod": "Electronic check",
            "monthlyCharges": "89.50",
            "totalCharges": "358.00",
        }
        self.test_customer_id = "CUST-UNITTEST-01"

    def tearDown(self):
        with churn_app.get_db_connection() as conn:
            conn.execute(
                "DELETE FROM prediction_history WHERE customer_id = ?",
                (self.test_customer_id,),
            )
            conn.commit()
        # Ensure settings return to model default after each test
        self.client.post("/settings", data={"action": "reset"})

    def test_all_pages_return_200(self):
        for route in ("/", "/predict", "/analytics", "/history", "/model", "/settings"):
            res = self.client.get(route)
            self.assertEqual(res.status_code, 200, f"{route} failed with {res.status_code}")

    def test_predict_validation_errors(self):
        res_missing = self.client.post("/api/predict", json={"gender": "Female"})
        self.assertEqual(res_missing.status_code, 400)

        bad_tenure = dict(self.sample_payload, tenure="100")
        res_range = self.client.post("/api/predict", json=bad_tenure)
        self.assertEqual(res_range.status_code, 400)

    def test_predict_and_explainability(self):
        res = self.client.post("/api/predict", json=self.sample_payload)
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("probability", data)
        self.assertIn("label", data)
        self.assertIn("drivers", data)
        self.assertTrue(len(data["drivers"]["risk"]) > 0)
        self.assertTrue(len(data["recommendations"]) > 0)

    def test_manual_save_export_and_delete(self):
        pred_res = self.client.post("/api/predict", json=self.sample_payload).get_json()

        save_res = self.client.post(
            "/api/save_prediction",
            json={
                "customer_data": pred_res["customer_data"],
                "probability": pred_res["probability"],
                "prediction": pred_res["prediction"],
                "threshold": pred_res["threshold"],
                "customer_id": self.test_customer_id,
            },
        )
        self.assertEqual(save_res.status_code, 201)

        # Duplicate custom ID should return 409
        dup_res = self.client.post(
            "/api/save_prediction",
            json={
                "customer_data": pred_res["customer_data"],
                "probability": pred_res["probability"],
                "prediction": pred_res["prediction"],
                "threshold": pred_res["threshold"],
                "customer_id": self.test_customer_id,
            },
        )
        self.assertEqual(dup_res.status_code, 409)

        # Export CSV includes saved record
        csv_res = self.client.get("/api/export_history")
        self.assertEqual(csv_res.status_code, 200)
        self.assertIn(self.test_customer_id, csv_res.get_data(as_text=True))

        # Delete removes record
        del_res = self.client.delete(f"/api/history/{self.test_customer_id}")
        self.assertEqual(del_res.status_code, 200)
        self.assertEqual(
            self.client.delete(f"/api/history/{self.test_customer_id}").status_code,
            404,
        )

    def test_batch_template_and_scoring(self):
        tmpl_res = self.client.get("/api/batch_template")
        self.assertEqual(tmpl_res.status_code, 200)

        batch_res = self.client.post(
            "/api/predict_batch",
            data={
                "file": (io.BytesIO(tmpl_res.data), "template.csv"),
                "save_batch": "no",
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(batch_res.status_code, 200)
        data = batch_res.get_json()
        self.assertEqual(data["total"], 2)
        self.assertEqual(data["churn_count"] + data["stay_count"], 2)

    def test_settings_threshold_updates_model_and_predict(self):
        res = self.client.post(
            "/settings",
            data={"api_endpoint": "/api/predict", "threshold": "0.40", "action": "save"},
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn("Decision Threshold: 0.40", self.client.get("/predict").get_data(as_text=True))
        self.assertIn("evaluated at decision threshold 0.40", self.client.get("/model").get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
