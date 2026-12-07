"""Run the evaluation with the existing local key, without printing it."""
import os
import sys
from pathlib import Path

for line in Path('.env.local').read_text(encoding='utf-8-sig').splitlines():
    name, sep, value = line.partition('=')
    if sep and name.strip() == 'OPENAI_API_KEY':
        os.environ[name.strip()] = value.strip().strip('"').strip("'")
        break
if not os.environ.get('OPENAI_API_KEY'):
    raise SystemExit('OPENAI_API_KEY is not configured')
os.environ['TRAINPILOT_LLM_PROVIDER'] = 'openai'
from eval.eval_harness import main
raise SystemExit(main(sys.argv[1:]))
