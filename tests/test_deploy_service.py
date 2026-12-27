"""Check the policy service at the HTTP boundary, including overlapping requests."""

from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
import os
from pathlib import Path
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np

from robodatakit import deploy_service as service

A, B, C = (letter * 64 for letter in "abc")
STATE = [[1, 2.5], [3, 4]]
OBSERVATION = {"state": STATE}
AUTH = {"Authorization": "Bearer test-token"}
ACTION = np.array([[[0.25], [-0.5]]], dtype=np.float32)


def _policy(version, model="mlp", cameras=None):
    schema = dict(history=2, state_dim=2, action_dim=1, horizon=2, cameras=cameras or [], rgb_shape=[])
    if cameras:
        schema["rgb_shape"] = [len(cameras), 3, 1, 2]
    manifest = dict(id=version, model=model, schema=schema, stream_id="d" * 64, weights_sha256="e" * 64)
    return Mock(manifest=manifest, predict=Mock(return_value=ACTION))


@unittest.skipUnless(
    (find_spec("httpx") or find_spec("httpx2")) and all(find_spec(p) for p in ("fastapi", "uvicorn")),
    "Requires the policy service dependencies",
)
class PolicyService(unittest.TestCase):
    def setUp(self):
        self.policies = {version: _policy(version) for version in (A, B, C)}
        loader = patch("robodatakit.deployment.load_release", side_effect=self.load)
        self.loader = loader.start()
        self.addCleanup(loader.stop)

    def load(self, store, version, backend):
        self.assertEqual((store, backend), (Path("releases"), "onnx"))
        return self.policies[version]

    def client(self, token="test-token"):
        from fastapi.testclient import TestClient

        return TestClient(service.create_app(Path("releases"), A, admin_token=token))

    def switch(self, client, target=B, current=A, headers=AUTH):
        return client.post(
            "/switch", headers=headers, json=dict(version=target, expected_version=current)
        )

    def test_startup_rejects_invalid_configuration_and_wrong_release(self):
        for version, kwargs in (
            ("../other", {}),
            (A, dict(backend="unknown")),
            (A, dict(admin_token=" ")),
        ):
            with self.assertRaises(ValueError):
                service.create_app(Path("releases"), version, **kwargs)
        self.loader.assert_not_called()
        self.policies[A] = _policy(B)
        with self.assertRaisesRegex(ValueError, "requested version"):
            service.create_app(Path("releases"), A)

    def test_backend_is_fixed_for_the_lifetime_of_the_service(self):
        from fastapi.testclient import TestClient

        self.loader.side_effect = [self.policies[A], self.policies[B]]
        store = Path("releases")
        app = service.create_app(store, A, backend="tensorrt", admin_token="test-token")
        with TestClient(app) as client:
            self.loader.assert_called_once_with(store, A, backend="tensorrt")
            self.assertEqual(self.switch(client).json()["backend"], "tensorrt")
            self.loader.assert_called_with(store, B, backend="tensorrt")
            self.assertEqual(client.get("/health").json()["backend"], "tensorrt")
            body = dict(OBSERVATION, expected_version=B)
            self.assertEqual(client.post("/predict", json=body).json()["backend"], "tensorrt")
            self.assertEqual(client.post("/predict", json=dict(body, backend="onnx")).status_code, 422)

    def test_visual_diffusion_in_training_order(self):
        self.policies[A] = policy = _policy(A, "diffusion", ["wrist", "front"])
        rgb = {"front": [[[0, 1, 2], [3, 4, 5]]], "wrist": [[[6, 7, 8], [9, 10, 255]]]}
        data = dict(state=STATE, rgb=rgb, noise=[[0], [-1.25]], expected_version=A)
        with self.client() as client:
            self.assertEqual(client.get("/openapi.json").status_code, 200)
            health = client.get("/health").json()
            self.assertEqual(health["schema"], policy.manifest["schema"])
            self.assertEqual(health["version"], A)
            response = client.post("/predict", json=data)
            self.assertEqual(response.json(), dict(version=A, backend="onnx", action=ACTION[0].tolist()))
            inputs = policy.predict.call_args.args[0]
            np.testing.assert_array_equal(inputs["state"], [STATE])
            np.testing.assert_array_equal(inputs["noise"], [data["noise"]])
            self.assertEqual(inputs["state"].dtype, np.float32)
            self.assertEqual(inputs["noise"].dtype, np.float32)
            self.assertEqual(inputs["rgb"].dtype, np.uint8)
            self.assertTrue(inputs["rgb"].flags.c_contiguous)
            expected = np.array([[rgb["wrist"], rgb["front"]]]).transpose(0, 1, 4, 2, 3)
            np.testing.assert_array_equal(inputs["rgb"], expected)
            invalid = [{k: v for k, v in data.items() if k != key} for key in ("rgb", "noise")]
            for value in (None, {}, {"front": rgb["front"]}, dict(rgb, side=[])):
                invalid.append(dict(data, rgb=value))
            for pixel in (256, -1, 1.0, True, "2"):
                invalid.append(dict(data, rgb=dict(rgb, front=[[[0, 1, pixel], [3, 4, 5]]])))
            invalid.extend([dict(data, rgb=dict.fromkeys(rgb, [[[1, 2, 3]]])), dict(data, noise=[[1]])])
            for body in invalid:
                with self.subTest(body=body):
                    self.assertEqual(client.post("/predict", json=body).status_code, 422)
            policy.predict.assert_called_once()

    def test_invalid_inputs_never_reach_policy(self):
        with self.client() as client:
            for fields in (
                dict(state=[[1, 2]]),
                dict(state=[[1, 2], [3]]),
                dict(state=[[1, 2], [3, 1e99]]),
                dict(state=[[1, 2], [3, "4"]]),
                dict(state=[[1, 2], [3, True]]),
                dict(unknown=1),
                dict(rgb=None),
                dict(noise=[[1], [2]]),
                dict(expected_version=None),
                dict(expected_version="../invalid"),
            ):
                with self.subTest(fields=fields):
                    self.assertEqual(
                        client.post("/predict", json=dict(OBSERVATION, **fields)).status_code, 422
                    )
            response = client.post(
                "/predict",
                content='{"state":[[1,2],[3,NaN]]}',
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(response.status_code, 422)
            self.assertNotIn("NaN", response.text)
            self.assertEqual(
                client.post("/predict", json=dict(OBSERVATION, expected_version=B)).status_code, 409
            )
            self.policies[A].predict.assert_not_called()

    def test_runtime_failures_return_no_actions_or_tracebacks(self):
        self.policies[A].predict.side_effect = [
            RuntimeError("/private/store"),
            np.zeros((1, 1), np.float32),
            ACTION.astype(np.float64),
            ACTION * np.nan,
        ]
        with self.client() as client:
            for _ in range(4):
                response = client.post("/predict", json=OBSERVATION)
                self.assertEqual(response.status_code, 503)
                self.assertNotIn("/private", response.text)
                self.assertNotIn("action", response.json())

    def test_switch_requires_authentication_and_full_ids(self):
        with self.client(token=None) as client:
            self.assertEqual(self.switch(client).status_code, 403)
        with self.client() as client:
            for headers in ({}, {"Authorization": "Bearer incorrect"}):
                self.assertEqual(self.switch(client, headers=headers).status_code, 401)
            for target in ("../other", B.upper(), B[:12], B + "\n"):
                self.assertEqual(self.switch(client, target).status_code, 422)
            self.assertEqual(self.switch(client, current=C).status_code, 409)
            self.assertEqual(self.loader.call_count, 2)

    def test_failed_verification_and_incompatible_policies_keep_previous_release(self):
        self.policies[B].manifest["schema"]["state_dim"] += 1
        self.policies[C] = _policy(C, "diffusion")
        with self.client() as client:
            self.assertEqual(self.switch(client).status_code, 409)
            self.assertEqual(self.switch(client, C).status_code, 409)
            self.policies[C] = _policy(C)
            self.policies[C].manifest.pop("weights_sha256")
            self.assertEqual(self.switch(client, C).status_code, 422)
            for error, status in ((FileNotFoundError, 404), (ValueError, 422)):
                self.loader.side_effect = error("/private/store")
                response = self.switch(client)
                self.assertEqual(response.status_code, status)
                self.assertNotIn("/private", response.text)
            self.assertEqual(client.post("/predict", json=OBSERVATION).json()["version"], A)

    def test_in_flight_prediction_retains_its_release(self):
        started, resume = Event(), Event()

        def blocked(inputs):
            started.set()
            self.assertTrue(resume.wait(10))
            return ACTION

        self.policies[A].predict.side_effect = blocked
        self.policies[B].predict.return_value = -ACTION
        with self.client() as client, ThreadPoolExecutor(1) as pool:
            prediction = pool.submit(client.post, "/predict", json=OBSERVATION)
            try:
                self.assertTrue(started.wait(10))
                self.assertEqual(
                    self.switch(client).json(), dict(version=B, backend="onnx", previous_version=A)
                )
                response = client.post("/predict", json=OBSERVATION)
                self.assertEqual(
                    response.json(), dict(version=B, backend="onnx", action=(-ACTION[0]).tolist())
                )
            finally:
                resume.set()
            self.assertEqual(
                prediction.result().json(), dict(version=A, backend="onnx", action=ACTION[0].tolist())
            )

    def test_concurrent_rollback_supersedes_slow_verification(self):
        started, resume = Event(), Event()

        def slow(store, version, backend):
            if version == C:
                started.set()
                self.assertTrue(resume.wait(10))
            return self.load(store, version, backend)

        self.loader.side_effect = slow
        with self.client() as client, ThreadPoolExecutor(1) as pool:
            pending = pool.submit(self.switch, client, C)
            try:
                self.assertTrue(started.wait(10))
                self.assertEqual(client.post("/predict", json=OBSERVATION).json()["version"], A)
                self.assertEqual(self.switch(client).status_code, 200)
                self.assertEqual(self.switch(client, A, B).status_code, 200)
            finally:
                resume.set()
            self.assertEqual(pending.result().status_code, 409)
            self.assertEqual(client.get("/health").json()["version"], A)

    def test_server_scopes_switches_to_one_process(self):
        with patch("uvicorn.run") as run, patch.dict(os.environ, ROBODATAKIT_ADMIN_TOKEN="test-token"):
            service.serve(Path("releases"), A)
            self.assertEqual(run.call_args.kwargs, dict(host="127.0.0.1", port=8000, workers=1))
            from fastapi.testclient import TestClient

            with TestClient(run.call_args.args[0]) as client:
                self.assertEqual(self.switch(client).status_code, 200)
