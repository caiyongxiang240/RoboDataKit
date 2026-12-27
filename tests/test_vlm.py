"""Exercise local model requests over HTTP without contacting a model or any remote host."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from threading import Thread
import unittest

from robodatakit import vlm


def envelope(content, finish="stop"):
    choice = dict(message={"content": content}, finish_reason=finish)
    return json.dumps(dict(model="served-name", choices=[choice])).encode()


class LocalEndpoint(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append((self.path, self.headers, json.loads(raw)))
        status, body = self.server.reply
        self.send_response(status)
        if status == 307:
            self.send_header("Location", "/redirected")
        self.end_headers()
        self.wfile.write(body)


class LocalModelTests(unittest.TestCase):
    def setUp(self):
        server = self.server = HTTPServer(("127.0.0.1", 0), LocalEndpoint)
        server.requests = []
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)

    def test_only_selected_views_and_states_in_time_order(self):
        # Use distinct Base64 tokens for frames a/b/c and d/e/f. Skip b and e.
        data = dict(
            episode=917325,
            task="PRIVATE_GOAL",
            review={"note": "PRIVATE_NOTE"},
            axes=["gap_mm"],
            q=[[5], [312987], [1]],
            u=[[492678]] * 3,
            cameras=[
                dict(key="side", images=["YQ==", "Yg==", "Yw=="], path="PRIVATE_PATH"),
                dict(key="up", images=["ZA==", "ZQ==", "Zg=="]),
            ],
        )
        keys = [dict(frame=0, time=0), dict(frame=2, time=0.2)]
        answer = dict(
            task="Pick up a block",
            target="blue block",
            F0=dict(note="On table", object="supported", phase="approach", anomaly="none"),
            F2=dict(note="Clear of table", object="held", phase="lift", anomaly="none"),
        )
        self.server.reply = 200, envelope(json.dumps(answer))
        body = vlm.request_body(data, keys, "requested-name")
        self.assertEqual(vlm.infer(body, self.server.server_port), (answer, "served-name"))
        ((path, headers, sent),) = self.server.requests
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(headers["Host"], f"127.0.0.1:{self.server.server_port}")
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertNotIn("Authorization", headers)
        self.assertNotRegex(json.dumps(sent), "PRIVATE_|917325|312987|492678|Yg==|ZQ==")
        self.assertEqual(sent["model"], "requested-name")
        schema = sent["response_format"]["json_schema"]
        self.assertTrue(schema["strict"])
        self.assertEqual(schema["schema"]["required"], list(answer))
        content = sent["messages"][0]["content"]
        prefix = "data:image/jpeg;base64,"
        parts = [v["text"] if v["type"] == "text" else v["image_url"]["url"] for v in content]
        self.assertEqual(
            parts[1:-1],
            [
                "F0 (0.000000 s)",
                "side",
                prefix + "YQ==",
                "up",
                prefix + "ZA==",
                "F2 (0.200000 s)",
                "side",
                prefix + "Yw==",
                "up",
                prefix + "Zg==",
            ],
        )
        self.assertIn("F0: [5]\nF2: [1]", parts[-1])

    def test_single_camera_localization(self):
        self.server.reply = 200, envelope('{"bbox_2d": null}')
        body = vlm.locate_body("YQ==", "blue block", "local")
        self.assertEqual(vlm.infer(body, self.server.server_port)[0], {"bbox_2d": None})
        image, question = self.server.requests[0][2]["messages"][0]["content"]
        self.assertEqual(image["image_url"]["url"], "data:image/jpeg;base64,YQ==")
        self.assertIn("blue block", question["text"])

    def test_fail_closed_without_following_redirects(self):
        for status, raw, error in (
            (307, b"", "HTTP 307"),
            (503, b"", "HTTP 503"),
            (200, envelope("{}", "length"), "incomplete"),
            (200, envelope("{"), "structured"),
            (200, envelope("{}")[:-1], "structured"),
            (200, envelope('{"task":1,"task":2}'), "duplicate key"),
            (200, b'{"model":"a","model":"b"}', "duplicate key"),
            (200, b"x" * 1_000_001, "oversized"),
        ):
            with self.subTest(status=status, error=error):
                self.server.requests.clear()
                self.server.reply = status, raw
                with self.assertRaisesRegex(ValueError, error):
                    vlm.infer({}, self.server.server_port)
                self.assertEqual(len(self.server.requests), 1)
