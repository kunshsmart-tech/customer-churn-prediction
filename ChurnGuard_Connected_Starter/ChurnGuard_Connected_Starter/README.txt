CHURNGUARD CONNECTED STARTER

1. Copy the entire templates folder and app.py into your customer-churn-prediction project folder.
2. Copy your existing customer_churn_model.pkl into the same folder as app.py.
3. In PowerShell, activate your existing .venv, then run: pip install Flask
4. Start the app: python app.py
5. Open http://127.0.0.1:5000 in your browser.

Important: The prediction form sends all 19 customer fields to the Flask backend. The backend maps the HTML field names to the original Telco dataset column names and uses the saved model threshold.

If your saved model is a dictionary, app.py looks for one of these keys: pipeline, model, best_model, best_pipeline. If it is a plain fitted sklearn pipeline, it is loaded directly.
