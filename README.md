# How to run

1. Install: `pip install matplotlib numpy`
2. Set your key (free from aistudio.google.com).
   Windows PowerShell: `$env:GEMINI_API_KEY="your-key"`
   Mac/Linux: `export GEMINI_API_KEY="your-key"`
3. Dashboard: `cd dashboard`, then `python three_drive_dashboard.py` and click Speak.
4. Reply test: `python test_replies.py`
5. Document Q&A: `cd ../docqa`, then `python docqa.py --test`

Never upload your API key.
Speak button, reply test and Document Q&A were written with AI assistance.
