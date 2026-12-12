import unittest

import httpx

from app.client import confirm_ticket


class ConfirmationClientTests(unittest.TestCase):
    def test_transport_failure_has_bounded_retries(self):
        calls = []

        def transport(request):
            calls.append(request)
            raise httpx.ReadError("Ответ потерян", request=request)

        with httpx.Client(base_url="http://nimbus", transport=httpx.MockTransport(transport)) as client:
            with self.assertRaises(httpx.ReadError):
                confirm_ticket(client, "proposal-id", "stable-key")
        self.assertEqual(len(calls), 2)

    def test_server_failure_is_retried_with_same_key(self):
        calls = []

        def transport(request):
            calls.append(request)
            return httpx.Response(503 if len(calls) == 1 else 200, json={"status": "test"})

        with httpx.Client(base_url="http://nimbus", transport=httpx.MockTransport(transport)) as client:
            response = confirm_ticket(client, "proposal-id", "stable-key")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0].headers["Idempotency-Key"], calls[1].headers["Idempotency-Key"])
        self.assertEqual(calls[0].content, calls[1].content)

    def test_retry_after_beyond_window_is_not_ignored(self):
        calls = []

        def transport(request):
            calls.append(request)
            return httpx.Response(429, headers={"Retry-After": "999"})

        with httpx.Client(base_url="http://nimbus", transport=httpx.MockTransport(transport)) as client:
            response = confirm_ticket(client, "proposal-id", "stable-key")
        self.assertEqual(response.status_code, 429)
        self.assertEqual(len(calls), 1)

    def test_validation_error_is_not_retried(self):
        calls = []

        def transport(request):
            calls.append(request)
            return httpx.Response(422)

        with httpx.Client(base_url="http://nimbus", transport=httpx.MockTransport(transport)) as client:
            response = confirm_ticket(client, "proposal-id", "stable-key")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(len(calls), 1)
