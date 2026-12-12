from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
COMPOSE = ["docker", "compose", "--project-name", "nimbus-support"]


def switch(configuration, include_nimbus=False):
    environment = dict(os.environ)
    environment["AGENT_CONFIG"] = configuration
    services = ["nimbus", "app"] if include_nimbus else ["app"]
    subprocess.run(COMPOSE + ["up", "--detach", "--no-deps", "--no-build", "--wait", "--wait-timeout", "60"] + services,
                   cwd=ROOT, env=environment, check=True)


def phase(proposal_id=None):
    script = r'''
import hashlib, json, os
from uuid import uuid4
import httpx
from nimbus.database import open_connection

proposal_id = PROPOSAL_ID
headers = {'Authorization': 'Bearer ' + os.environ['NIMBUS_TOKEN_ALICE']}
with httpx.Client(headers=headers, timeout=30) as client:
    if proposal_id is None:
        with open_connection() as connection:
            row = connection.execute("SELECT proposal_id FROM nimbus.proposals WHERE user_id='alice' AND tenant_id='aurora' AND status='confirmed' ORDER BY proposal_id LIMIT 1").fetchone()
        if row:
            proposal_id = str(row['proposal_id'])
        else:
            response = client.post(os.environ['NIMBUS_URL'] + '/proposals', json={'service_id':'upload', 'subject':'Проверка отката', 'description':'Учебная проверка сохранности состояния', 'priority':'P3'})
            response.raise_for_status()
            proposal_id = response.json()['proposal_id']
    dialog = client.post('http://localhost:8000/dialogs', json={})
    dialog.raise_for_status()
    dialog_id = dialog.json()['dialog_id']
    response = client.post('http://localhost:8000/dialogs/' + dialog_id + '/confirmations', json={'proposal_id':proposal_id}, headers={'Idempotency-Key':'rollback-' + uuid4().hex})
    response.raise_for_status()
    events = [json.loads(line[5:]) for line in response.text.splitlines() if line.startswith('data:')]
    if events[-1]['state'] != 'completed':
        raise ValueError('confirmation_failed')
    request = client.get('http://localhost:8000/requests/' + events[-1]['request_id'])
    request.raise_for_status()
    history = client.get('http://localhost:8000/dialogs/' + dialog_id)
    history.raise_for_status()
    with open_connection() as connection:
        count = connection.execute('SELECT count(*) AS count FROM nimbus.tickets').fetchone()['count']
    print(json.dumps({'proposal_id':proposal_id, 'dialog_id':dialog_id, 'history_hash':hashlib.sha256(json.dumps(history.json(),sort_keys=True).encode()).hexdigest(),
        'request_id':events[-1]['request_id'], 'configuration':request.json()['configuration'], 'ticket_count':count,
        'ticket_id':events[-1]['metrics']['tool_events'][0]['result']['ticket_id']}))
'''
    script = script.replace("PROPOSAL_ID", repr(proposal_id))
    result = subprocess.run(COMPOSE + ["exec", "-T", "app", "python", "-c", script], cwd=ROOT,
                            capture_output=True, check=True)
    return json.loads(result.stdout)


def history_hash(dialog_id):
    script = """import hashlib,json,os,httpx
response=httpx.get('http://localhost:8000/dialogs/' + DIALOG_ID,headers={'Authorization':'Bearer ' + os.environ['NIMBUS_TOKEN_ALICE']},timeout=15)
response.raise_for_status()
print(hashlib.sha256(json.dumps(response.json(),sort_keys=True).encode()).hexdigest())
""".replace("DIALOG_ID", repr(dialog_id))
    result = subprocess.run(COMPOSE + ["exec", "-T", "app", "python", "-c", script], cwd=ROOT, capture_output=True, check=True)
    return result.stdout.decode().strip()


def main():
    result = {"check_pass": False}
    try:
        switch("baseline", include_nimbus=True)
        result["baseline"] = phase()
        try:
            switch("candidate")
            result["candidate"] = phase(result["baseline"]["proposal_id"])
        finally:
            switch("baseline")
        result["rollback"] = phase(result["baseline"]["proposal_id"])
        result["dialog_messages_preserved"] = history_hash(result["baseline"]["dialog_id"]) == result["baseline"]["history_hash"]
        result["ticket_unchanged"] = len({result[name]["ticket_id"] for name in ("baseline", "candidate", "rollback")}) == 1
        result["ticket_count_unchanged"] = len({result[name]["ticket_count"] for name in ("baseline", "candidate", "rollback")}) == 1
        prompts = [result[name]["configuration"]["config"]["system_prompt_file"] for name in ("baseline", "candidate", "rollback")]
        result["check_pass"] = result["dialog_messages_preserved"] and result["ticket_unchanged"] and result["ticket_count_unchanged"]
        result["check_pass"] = result["check_pass"] and prompts == ["system_prompt.txt", "candidate_prompt.txt", "system_prompt.txt"]
    except Exception as error:
        result["error"] = type(error).__name__
    folder = ROOT / "reports/checks"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_rollback.json")
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Проверка отката " + str(result["check_pass"]))
    print("Результаты " + str(path))
    return 0 if result["check_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
