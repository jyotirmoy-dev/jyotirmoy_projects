"""Run: python test_replies.py  (needs GEMINI_API_KEY)"""
import time
from three_drive_dashboard import ask_llm

STATES = ["HOMEOSTATIC", "OVERWHELMED", "UNDER-STIMULATED"]
passed = done = 0
for state in STATES * 4:
    try:
        reply = ask_llm(f"You are a friendly robot. Your state is {state}. Say one short sentence.")
        time.sleep(5)
        guess = ask_llm(f"A robot said: {reply}\nWhich state is it in? Answer with exactly one of: {', '.join(STATES)}")
        time.sleep(5)
    except Exception as error:
        print("ERROR:", error)
        continue
    done += 1
    ok = guess.strip(" .*\"'\n").upper() == state
    passed += ok
    print("PASS" if ok else "FAIL", "|", state, "|", guess, "|", reply)
print(f"Passed {passed} of {done} completed tests (12 planned).")
