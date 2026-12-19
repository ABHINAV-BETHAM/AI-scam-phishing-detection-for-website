# AI Scam & Phishing Detection Website

An offline-first Streamlit application for explainable URL, message, and HTML threat analysis.

## Architecture

- `src/url_analyzer.py`: static URL normalization, feature extraction, and ML scoring.
- `src/text_analyzer.py`: classical NLP cues and lightweight text classifier.
- `src/transformer_engine.py`: cached Hugging Face sentiment signal with offline fallback.
- `src/html_inspector.py`: safe DOM inspection and allowlisted live fetch.
- `src/risk_engine.py`: weighted 0-100 scoring and explanations.
- `src/train_models.py`: reproducible synthetic model training.
- `app.py`: Streamlit dashboard.

## Windows 11 setup

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python setup_models.py
python -m src.train_models
python -m streamlit run app.py
```

The one-click launcher is `run.bat` or `run.ps1`.

## Safety

Static URL analysis is the default. Live fetching is disabled unless explicitly enabled and only permits `example.com`/`www.example.com`, blocks private/reserved IP addresses, rejects redirects, and uses strict timeouts. Never point the analyzer at real harmful infrastructure.

## Tests

```powershell
python -m pytest tests/test_pipeline.py -v
```

## Safe demo inputs

URLs:

1. `https://example.com/`
2. `https://docs.python.org/3/`
3. `hxxp://paypa1[.]example[.]xyz/login`
4. `http://192.168.1.10/secure/login`
5. `http://arnazon-account.top/update`

Messages:

1. `Urgent: your account is suspended. Verify your OTP immediately.`
2. `You won a lottery prize! Send your bank details and PIN now.`
3. `Final notice: KYC update required. Click the link and enter password.`
4. `Your package arrives tomorrow.`
5. `Thanks for your payment. Your invoice is available.`
