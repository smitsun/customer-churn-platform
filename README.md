# Customer Churn Prediction

A local machine learning demo using **1,500 synthetic customers**. It joins customer demographics from CSV with service records from SQLite and compares Logistic Regression, Random Forest, and XGBoost using ROC-AUC. FastAPI serves churn predictions, and Streamlit displays customer risk and model diagnostics.

## Run locally

From the repository root, use a Python 3.10–3.12 environment.

~~~sh
python -m pip install -r requirements.txt
python scripts/generate_data.py
python src/train.py
python src/evaluate.py
~~~

Start the API and dashboard in separate terminals.

~~~sh
uvicorn src.api:app --reload
~~~

~~~sh
streamlit run src/dashboard.py
~~~

Open the [API docs](http://localhost:8000/docs) or the [dashboard](http://localhost:8501). The prediction endpoint accepts a batch of customer profiles and returns churn probabilities and labels. With the trained artifacts in place, run `python -m pytest tests/` for the endpoint smoke tests.

After generating the data and model files, you can also start both services with `docker compose up --build`. The container dashboard uses [localhost:8505](http://localhost:8505).

The current evaluation fits preprocessing before the train/test split and uses that test split to select a model. Treat the reported scores as demo results. For the file-by-file walkthrough, see the [learning guide](Learning_Guide.md) or its [PDF](Learning_Guide.pdf).
