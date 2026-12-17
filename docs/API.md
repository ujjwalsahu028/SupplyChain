# FastAPI and deployment

Use Python 3.12 and the repository root. Run the README build first. The dashboard uses demo/ while the API expects artifacts/models.joblib and artifacts/report.json. Restart both processes after replacing artifacts. Never deserialize untrusted joblib files.

```sh
python -m uvicorn api:app --port 8000
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/model-info
curl -H "Content-Type: application/json" --data-binary @demo/request.json http://127.0.0.1:8000/predict-duration
curl -H "Content-Type: application/json" --data-binary @demo/request.json http://127.0.0.1:8000/predict-late-risk
```

On Windows use curl.exe. Interactive schema and examples are available at /docs and /openapi.json. Health loads the cached pair. Model info lists feature names, model classes and the decision threshold. Duration returns hours from dispatch. Risk returns probability and a Boolean flag. Validation rejects extra fields, impossible hub and route combinations and out-of-range values with HTTP 422. Missing model files yield 503.

The example request is a complete, synthetic dispatch snapshot. Use the [dictionary](Architecture.md) for units. Clients must supply point-in-time historical features. The schema cannot verify their provenance or cross-check every physical condition. Keep inference behind a trusted feature service.

## Hosting checklist

- Include demo/ in the repository for Streamlit Community Cloud. Choose dashboard.py and Python 3.12. The cached dashboard runs without an HTTP dependency. Regenerate offline when models change.
- For an independent API host, install requirements.txt, mount the two trusted artifacts and run uvicorn api:app --host 0.0.0.0 --port 8000 behind TLS, authentication, request limits and logging. Configure the host port as required. No public access controls are bundled.
- Set OMP_NUM_THREADS=2 to limit CPU contention. Measure startup, memory and concurrency on the target host. Cloud limits have not been load-tested.
- CI rebuilds from seed and runs the test suite. Publish externally only after reviewing generated assets and obtaining authorization.
