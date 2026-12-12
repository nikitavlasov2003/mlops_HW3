import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import socket

import httpx
import uvicorn


def run_proxy(port, target):
    events = []
    lost = False

    class Proxy(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def forward(self):
            nonlocal lost
            if self.path == "/__eval/events":
                content = json.dumps(events).encode()
                self.send_response(200)
                self.end_headers()
                self.wfile.write(content)
                return
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            headers = {name: value for name, value in self.headers.items()
                       if name.lower() in ("authorization", "content-type", "idempotency-key")}
            with httpx.Client(timeout=10) as client:
                response = client.request(self.command, target + self.path, content=body, headers=headers)
            event = {"method": self.command, "path": self.path, "status": response.status_code,
                     "idempotency_key": self.headers.get("Idempotency-Key"), "lost_response": False}
            if self.command == "POST" and self.path == "/tickets" and response.status_code == 200 and not lost:
                lost = True
                event["lost_response"] = True
                events.append(event)
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
                return
            events.append(event)
            self.send_response(response.status_code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(response.content)

        do_GET = forward
        do_POST = forward

    ThreadingHTTPServer(("127.0.0.1", port), Proxy).serve_forever()


def run_agent(port):
    from app import settings
    original_config = settings.load_config

    def case_config(name=None):
        config = original_config(name)
        config["memory_collection"] = os.environ["EVAL_MEMORY_COLLECTION"]
        return config

    settings.load_config = case_config
    from app import memory
    if os.environ.get("EVAL_FAULT") == "model_loop":
        import mlflow
        from app import agent

        async def repeated_model(client, messages, tools, config, metrics, deadline):
            metrics["llm_calls"] += 1
            metrics["model_calls"].append({"simulation": True, "usage": {"prompt_tokens": 0, "completion_tokens": 0}})
            call = {"id": "controlled-" + str(metrics["llm_calls"]), "type": "function",
                    "function": {"name": "get_account", "arguments": "{}"}}
            with mlflow.start_span(name="controlled_model", span_type="LLM") as span:
                span.set_inputs({"simulation": True, "messages": messages})
                span.set_outputs({"tool_calls": [call], "simulation": True})
            yield {"kind": "completion", "tool_calls": [call]}

        agent.stream_completion = repeated_model
    if os.environ.get("EVAL_FAULT") == "stale_vector_memory":
        original_sync = memory.sync_saved_fact

        def stale_sync(fact, config):
            if fact["deleted"] or fact["version"] > 1:
                return {**fact, "index_status": "pending", "index_error": "injected_stale_index"}
            return original_sync(fact, config)

        memory.sync_saved_fact = stale_sync
    from app.main import app
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="error", access_log=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=["agent", "nimbus", "proxy"])
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--target")
    args = parser.parse_args()
    if args.role == "proxy":
        run_proxy(args.port, args.target)
    elif args.role == "nimbus":
        from nimbus.main import app
        uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="error", access_log=False)
    else:
        run_agent(args.port)


if __name__ == "__main__":
    main()
